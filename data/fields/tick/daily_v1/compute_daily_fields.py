#!/usr/bin/env python3
"""Compute unadjusted daily tick fields: continuous book + close call.

Continuous-auction columns use a virtual 3-second grid on
09:30:00-11:30:00 and 13:00:00-14:57:00 (closed, including 14:57:00).
State is forward-filled for omitted snapshots; last_volume / last_amount
are zero-filled. Grids are never filled across lunch. Close-call columns
use published 14:57:00-15:00:00 ticks only (no grid). A 14:57:00 leftover
continuous print is never the call start; a 14:59 indicative print is
never the close. Only sz_daily_* panels. Record batches are processed
one stock at a time.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from field_defs import (  # noqa: E402
    AM_SESSION_END,
    AM_SESSION_START,
    AM_START_SECONDS,
    BATCH_NAME,
    BOOK_PRICE_COLUMNS,
    CALL_START_SECONDS,
    CLOSE12_RET_SLICE,
    CLOSE12_START_SECONDS,
    CLOSE30_CHURN_SLICE,
    CLOSE30_SLICE,
    CLOSE_SECONDS,
    CLOSE_TIME,
    DAILY_DIR,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    GRID_SECONDS,
    META_DIR,
    MIN_GRID_OBSERVATIONS,
    MIN_STABLE_PAIRS,
    N_AM_POINTS,
    N_PM_POINTS,
    PANEL_END,
    PANEL_START,
    PM_END_SECONDS,
    PM_SESSION_END,
    PM_SESSION_START,
    PM_START_SECONDS,
    PRICE_EPS,
    STATE_COLUMNS,
    TICK_COLUMNS,
    TICK_ROOT,
)


DATE_IN_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")


def parse_yyyymmdd(value: str) -> str:
    day = value.strip().replace("-", "")
    if len(day) != 8 or not day.isdigit():
        raise ValueError(f"invalid date: {value}")
    return day


def normalize_code(value: object) -> str:
    code = str(value).strip().lower()
    if code.startswith("sz."):
        return "szse." + code.split(".", 1)[1]
    return code


def _date_from_path(path: Path) -> str | None:
    match = DATE_IN_NAME.search(path.stem)
    return match.group(1) if match else None


def list_dated_files(root: Path, prefix: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(root.glob(f"{prefix}*.fea")):
        day = _date_from_path(path)
        if day is not None:
            result[day] = path
    return result


def resolve_tick_path(tick_root: Path, day: str) -> Path | None:
    """Daily fields require the completed day panel; morning panels are ignored."""
    daily = tick_root / f"sz_daily_{day}.fea"
    return daily if daily.is_file() else None


def _as_shanghai(values: pd.Series) -> pd.Series:
    stamps = pd.to_datetime(values, errors="coerce")
    if stamps.dt.tz is None:
        return stamps.dt.tz_localize("Asia/Shanghai")
    return stamps.dt.tz_convert("Asia/Shanghai")


def _clock_seconds(stamps: pd.Series) -> np.ndarray:
    return (
        stamps.dt.hour.to_numpy(dtype=float) * 3600
        + stamps.dt.minute.to_numpy(dtype=float) * 60
        + stamps.dt.second.to_numpy(dtype=float)
        + stamps.dt.microsecond.to_numpy(dtype=float) / 1_000_000
    )


def _in_panel(stamps: pd.Series) -> pd.Series:
    clock = stamps.dt.strftime("%H:%M:%S")
    return (clock >= PANEL_START) & (clock <= PANEL_END)


def _in_am(stamps: pd.Series) -> pd.Series:
    clock = stamps.dt.strftime("%H:%M:%S")
    return (clock >= AM_SESSION_START) & (clock <= AM_SESSION_END)


def _in_pm_continuous(stamps: pd.Series) -> pd.Series:
    clock = stamps.dt.strftime("%H:%M:%S")
    return (clock >= PM_SESSION_START) & (clock <= PM_SESSION_END)


def iter_symbol_ticks(path: Path) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield one in-window symbol frame at a time from an Arrow Feather file."""
    source = pa.memory_map(str(path), "r")
    reader = ipc.open_file(source)
    available = set(reader.schema.names)
    missing = set(TICK_COLUMNS) - available
    if missing:
        raise ValueError(f"{path} missing tick columns: {sorted(missing)}")

    pending_code: str | None = None
    pending: pd.DataFrame | None = None
    try:
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index).select(list(TICK_COLUMNS))
            frame = batch.to_pandas()
            if frame.empty:
                continue
            frame["created_at"] = _as_shanghai(frame["created_at"])
            frame = frame.loc[_in_panel(frame["created_at"])].copy()
            if frame.empty:
                continue
            frame = frame.sort_values(["symbol", "created_at"], kind="stable")
            for symbol, part in frame.groupby("symbol", sort=False, observed=True):
                code = str(symbol)
                if pending is None:
                    pending_code, pending = code, part
                elif code == pending_code:
                    pending = pd.concat([pending, part], ignore_index=True)
                else:
                    yield pending_code, pending
                    pending_code, pending = code, part
        if pending is not None:
            yield pending_code, pending
    finally:
        source.close()


def _slot_indices(stamps: pd.Series, session_start_seconds: int, n_grid: int) -> np.ndarray:
    seconds = _clock_seconds(stamps)
    slots = np.ceil((seconds - session_start_seconds) / GRID_SECONDS - 1e-10).astype(int)
    return np.clip(slots, 0, n_grid - 1)


def _expand_state(events: pd.DataFrame, n_grid: int) -> dict[str, np.ndarray]:
    """Expand published state updates to a compact per-stock virtual grid.

    A raw NaN remains unknown until the next published snapshot.  Only absent
    grid slots are carried forward, so malformed source values are not hidden.
    """
    slots = events["grid_slot"].to_numpy(dtype=int)
    stops = np.append(slots[1:], n_grid)
    lengths = stops - slots
    result: dict[str, np.ndarray] = {}
    for column in STATE_COLUMNS:
        values = pd.to_numeric(events[column], errors="coerce").to_numpy(dtype=float)
        expanded = np.full(n_grid, np.nan, dtype=float)
        expanded[slots[0] :] = np.repeat(values, lengths)
        result[column] = expanded
    return result


def _mean(values: np.ndarray, minimum: int = MIN_GRID_OBSERVATIONS) -> float:
    valid = np.isfinite(values)
    return float(values[valid].mean()) if int(valid.sum()) >= minimum else np.nan


def _std(values: np.ndarray, minimum: int = MIN_GRID_OBSERVATIONS) -> float:
    valid = np.isfinite(values)
    return float(values[valid].std(ddof=1)) if int(valid.sum()) >= minimum else np.nan


def _empty_fields(code: str) -> dict[str, float | str]:
    return {"code": normalize_code(code), **{name: np.nan for name in FEATURE_NAMES}}


def _ratio(numer: float, denom: float) -> float:
    if not np.isfinite(numer) or not np.isfinite(denom) or abs(denom) <= EPS:
        return np.nan
    return float(numer / denom)


def _infer_trade_signs(
    raw: pd.DataFrame, raw_volume: np.ndarray, raw_amount: np.ndarray
) -> np.ndarray:
    """Infer only high-confidence trade directions without provider trade_type."""
    snapshot_price = pd.to_numeric(raw["price"], errors="coerce").to_numpy(float)
    transaction_price = snapshot_price.copy()
    has_amount_price = (raw_volume > EPS) & (raw_amount > EPS)
    transaction_price[has_amount_price] = (
        raw_amount[has_amount_price] / raw_volume[has_amount_price]
    )

    previous_ask = pd.to_numeric(raw["a1"], errors="coerce").shift(1).to_numpy(float)
    previous_bid = pd.to_numeric(raw["b1"], errors="coerce").shift(1).to_numpy(float)
    previous_mid = (previous_ask + previous_bid) / 2.0
    quote_valid = (
        np.isfinite(previous_ask)
        & np.isfinite(previous_bid)
        & (previous_ask > 0)
        & (previous_bid > 0)
        & (previous_ask >= previous_bid)
    )
    signs = np.zeros(len(raw), dtype=float)
    tradable = (raw_volume > EPS) & np.isfinite(transaction_price) & (transaction_price > 0)

    at_or_above_ask = tradable & quote_valid & (transaction_price >= previous_ask)
    at_or_below_bid = tradable & quote_valid & (transaction_price <= previous_bid)
    signs[at_or_above_ask] = 1.0
    signs[at_or_below_bid] = -1.0

    unresolved = tradable & (signs == 0) & quote_valid
    signs[unresolved & (transaction_price > previous_mid)] = 1.0
    signs[unresolved & (transaction_price < previous_mid)] = -1.0

    trade_prices = pd.Series(
        np.where(tradable, transaction_price, np.nan), index=raw.index, dtype=float
    )
    previous_trade_price = trade_prices.ffill().shift(1).to_numpy(float)
    unresolved = tradable & (signs == 0) & np.isfinite(previous_trade_price)
    signs[unresolved & (transaction_price > previous_trade_price)] = 1.0
    signs[unresolved & (transaction_price < previous_trade_price)] = -1.0
    return signs


def _prepare_session(
    ticks: pd.DataFrame, session_start_seconds: int, n_grid: int
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    empty_state = {column: np.full(n_grid, np.nan, dtype=float) for column in STATE_COLUMNS}
    if ticks.empty:
        return empty_state, np.zeros(n_grid, dtype=float), np.zeros(n_grid, dtype=float)

    raw = ticks.sort_values("created_at", kind="stable").drop_duplicates(
        "created_at", keep="last"
    ).reset_index(drop=True)
    raw["grid_slot"] = _slot_indices(raw["created_at"], session_start_seconds, n_grid)
    events = raw.drop_duplicates("grid_slot", keep="last").reset_index(drop=True)
    state = _expand_state(events, n_grid)

    raw_volume = pd.to_numeric(raw["last_volume"], errors="coerce").fillna(0.0).to_numpy(float)
    raw_amount = pd.to_numeric(raw["last_amount"], errors="coerce").fillna(0.0).to_numpy(float)
    raw_volume = np.maximum(raw_volume, 0.0)
    raw_amount = np.maximum(raw_amount, 0.0)
    signs = _infer_trade_signs(raw, raw_volume, raw_amount)
    slots = raw["grid_slot"].to_numpy(dtype=int)
    flow_buy = np.zeros(n_grid, dtype=float)
    flow_sell = np.zeros(n_grid, dtype=float)
    np.add.at(flow_buy, slots, np.where(signs > 0, raw_volume, 0.0))
    np.add.at(flow_sell, slots, np.where(signs < 0, raw_volume, 0.0))
    return state, flow_buy, flow_sell


def _book_metrics(state: dict[str, np.ndarray], n_grid: int) -> dict[str, np.ndarray]:
    a_price = np.column_stack([state[f"a{level}"] for level in range(1, 6)])
    b_price = np.column_stack([state[f"b{level}"] for level in range(1, 6)])
    a_volume = np.column_stack([state[f"a{level}_v"] for level in range(1, 6)])
    b_volume = np.column_stack([state[f"b{level}_v"] for level in range(1, 6)])
    a1, b1 = a_price[:, 0], b_price[:, 0]
    a1_volume, b1_volume = a_volume[:, 0], b_volume[:, 0]
    mid = (a1 + b1) / 2.0
    quote_valid = np.isfinite(mid) & (a1 > 0) & (b1 > 0) & (a1 >= b1)
    ask_depth = a_volume.sum(axis=1)
    bid_depth = b_volume.sum(axis=1)
    total_depth = ask_depth + bid_depth
    book_depth_valid = (
        np.isfinite(a_volume).all(axis=1)
        & np.isfinite(b_volume).all(axis=1)
        & (total_depth > EPS)
    )
    bbo_depth = a1_volume + b1_volume
    bbo_depth_valid = np.isfinite(a1_volume) & np.isfinite(b1_volume) & (bbo_depth > EPS)
    book_amount_valid = (
        book_depth_valid
        & np.isfinite(a_price).all(axis=1)
        & np.isfinite(b_price).all(axis=1)
    )

    bbo_imb = np.full(n_grid, np.nan)
    bbo_imb[bbo_depth_valid] = (
        (b1_volume[bbo_depth_valid] - a1_volume[bbo_depth_valid])
        / bbo_depth[bbo_depth_valid]
    )
    book5_imb = np.full(n_grid, np.nan)
    book5_imb[book_depth_valid] = (
        (bid_depth[book_depth_valid] - ask_depth[book_depth_valid])
        / total_depth[book_depth_valid]
    )
    ask_notional = (a_price * a_volume).sum(axis=1)
    bid_notional = (b_price * b_volume).sum(axis=1)
    total_notional = ask_notional + bid_notional
    amount_valid = book_amount_valid & (total_notional > EPS)
    book5_amt_imb = np.full(n_grid, np.nan)
    book5_amt_imb[amount_valid] = (
        (bid_notional[amount_valid] - ask_notional[amount_valid])
        / total_notional[amount_valid]
    )

    relative_spread = np.full(n_grid, np.nan)
    relative_spread[quote_valid] = (a1[quote_valid] - b1[quote_valid]) / mid[quote_valid]
    mid_ret = np.full(n_grid - 1, np.nan)
    paired_quote = quote_valid[1:] & quote_valid[:-1] & (mid[:-1] > EPS)
    np.divide(mid[1:], mid[:-1], out=mid_ret, where=paired_quote)
    mid_ret = np.where(paired_quote, mid_ret - 1.0, np.nan)

    churn = np.full(n_grid - 1, np.nan)
    paired_book = book_depth_valid[1:] & book_depth_valid[:-1]
    depth_average = (total_depth[1:] + total_depth[:-1]) / 2.0
    quantity_change = (
        np.abs(a_volume[1:] - a_volume[:-1]).sum(axis=1)
        + np.abs(b_volume[1:] - b_volume[:-1]).sum(axis=1)
    )
    churn[paired_book] = quantity_change[paired_book] / depth_average[paired_book]

    prices = np.column_stack([state[column] for column in BOOK_PRICE_COLUMNS])
    return {
        "bbo_imb": bbo_imb,
        "book5_imb": book5_imb,
        "book5_amt_imb": book5_amt_imb,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        "relative_spread": relative_spread,
        "mid": mid,
        "quote_valid": quote_valid,
        "mid_ret": mid_ret,
        "churn": churn,
        "prices": prices,
    }


def _limit_flow_sums(
    metrics: dict[str, np.ndarray],
    flow_buy: np.ndarray,
    flow_sell: np.ndarray,
) -> dict[str, float]:
    """Net add/cancel on adjacent slots whose displayed book prices are unchanged."""
    prices = metrics["prices"]
    bid_depth = metrics["bid_depth"]
    ask_depth = metrics["ask_depth"]
    prev_prices = prices[:-1]
    curr_prices = prices[1:]
    same_price = (
        np.isfinite(prev_prices).all(axis=1)
        & np.isfinite(curr_prices).all(axis=1)
        & (prev_prices > 0).all(axis=1)
        & np.all(prev_prices == curr_prices, axis=1)
    )
    bid_ok = (
        np.isfinite(bid_depth[:-1])
        & np.isfinite(bid_depth[1:])
        & (bid_depth[:-1] > EPS)
        & (bid_depth[1:] > EPS)
    )
    ask_ok = (
        np.isfinite(ask_depth[:-1])
        & np.isfinite(ask_depth[1:])
        & (ask_depth[:-1] > EPS)
        & (ask_depth[1:] > EPS)
    )
    stable = same_price & bid_ok & ask_ok
    n_stable = int(stable.sum())
    if n_stable == 0:
        return {
            "bid_add": 0.0,
            "ask_add": 0.0,
            "bid_cancel": 0.0,
            "ask_cancel": 0.0,
            "bid_prev": 0.0,
            "ask_prev": 0.0,
            "n_stable": 0.0,
        }

    bid_net = (bid_depth[1:] - bid_depth[:-1]) + flow_sell[1:]
    ask_net = (ask_depth[1:] - ask_depth[:-1]) + flow_buy[1:]
    return {
        "bid_add": float(np.maximum(bid_net[stable], 0.0).sum()),
        "ask_add": float(np.maximum(ask_net[stable], 0.0).sum()),
        "bid_cancel": float(np.maximum(-bid_net[stable], 0.0).sum()),
        "ask_cancel": float(np.maximum(-ask_net[stable], 0.0).sum()),
        "bid_prev": float(bid_depth[:-1][stable].sum()),
        "ask_prev": float(ask_depth[:-1][stable].sum()),
        "n_stable": float(n_stable),
    }


def _rate(numerator: float, denominator: float, n_stable: float) -> float:
    if n_stable < MIN_STABLE_PAIRS or denominator <= EPS:
        return np.nan
    return float(numerator / denominator)


def _last_price_at_or_before(raw: pd.DataFrame, threshold_seconds: float) -> float:
    if raw.empty:
        return np.nan
    seconds = _clock_seconds(raw["created_at"])
    price = pd.to_numeric(raw["price"], errors="coerce").to_numpy(dtype=float)
    mask = (seconds <= threshold_seconds) & np.isfinite(price) & (price > EPS)
    if not mask.any():
        return np.nan
    return float(price[np.flatnonzero(mask)[-1]])


def _last_cum(raw: pd.DataFrame, threshold_seconds: float, *, strict: bool) -> float:
    if raw.empty:
        return np.nan
    seconds = _clock_seconds(raw["created_at"])
    cum_volume = pd.to_numeric(raw["cum_volume"], errors="coerce").to_numpy(dtype=float)
    if strict:
        mask = (seconds < threshold_seconds) & np.isfinite(cum_volume)
    else:
        mask = (seconds <= threshold_seconds) & np.isfinite(cum_volume)
    if not mask.any():
        return 0.0 if strict else np.nan
    return float(cum_volume[np.flatnonzero(mask)[-1]])


def compute_close_auction_fields(raw: pd.DataFrame) -> dict[str, float]:
    """Close-call fields from published 14:57-15:00 ticks; V_day at 15:00."""
    out = {name: np.nan for name in FEATURE_NAMES if name.startswith("cac_")}
    if raw.empty:
        return out

    seconds = _clock_seconds(raw["created_at"])
    ask1 = pd.to_numeric(raw["a1"], errors="coerce").to_numpy(dtype=float)
    bid1 = pd.to_numeric(raw["b1"], errors="coerce").to_numpy(dtype=float)
    ask1_volume = pd.to_numeric(raw["a1_v"], errors="coerce").to_numpy(dtype=float)
    unmatch_ask = pd.to_numeric(raw["a2_v"], errors="coerce").to_numpy(dtype=float)
    unmatch_bid = pd.to_numeric(raw["b2_v"], errors="coerce").to_numpy(dtype=float)
    snapshot_price = pd.to_numeric(raw["price"], errors="coerce").to_numpy(dtype=float)
    last_volume = pd.to_numeric(raw["last_volume"], errors="coerce").to_numpy(dtype=float)
    cum_volume = pd.to_numeric(raw["cum_volume"], errors="coerce").to_numpy(dtype=float)

    no_trade = (~np.isfinite(last_volume)) | (last_volume <= EPS)
    indicative = (
        np.isfinite(ask1)
        & np.isfinite(bid1)
        & (ask1 > EPS)
        & (bid1 > EPS)
        & (np.abs(ask1 - bid1) <= PRICE_EPS)
        & np.isfinite(ask1_volume)
        & (ask1_volume > EPS)
        & no_trade
    )
    unmatch_bid = np.where(np.isfinite(unmatch_bid), np.maximum(unmatch_bid, 0.0), 0.0)
    unmatch_ask = np.where(np.isfinite(unmatch_ask), np.maximum(unmatch_ask, 0.0), 0.0)

    call_window = (seconds >= CALL_START_SECONDS) & (seconds < CLOSE_SECONDS)
    start_hits = np.flatnonzero(call_window & indicative)
    p_start = float(ask1[start_hits[0]]) if len(start_hits) else np.nan
    if len(start_hits):
        last_call = int(start_hits[-1])
        unmatch_imb = unmatch_bid[last_call] - unmatch_ask[last_call]
    else:
        unmatch_imb = np.nan

    close_hits = np.flatnonzero((seconds >= CLOSE_SECONDS) & (seconds < CLOSE_SECONDS + 60))
    p_close = np.nan
    m_close = np.nan
    if len(close_hits):
        close_idx = int(close_hits[0])
        open_price = snapshot_price[close_idx]
        open_match = last_volume[close_idx]
        trade_close = (
            np.isfinite(open_price)
            and open_price > EPS
            and np.isfinite(open_match)
            and open_match > EPS
        )
        if trade_close:
            p_close = float(open_price)
            m_close = float(open_match)
        elif bool(indicative[close_idx]):
            p_close = float(ask1[close_idx])
            m_close = float(ask1_volume[close_idx])

    v_day = np.nan
    if len(close_hits):
        close_idx = int(close_hits[0])
        if np.isfinite(cum_volume[close_idx]):
            v_day = float(cum_volume[close_idx])
    if not np.isfinite(v_day):
        valid_cum = np.flatnonzero(np.isfinite(cum_volume))
        if len(valid_cum):
            v_day = float(cum_volume[int(valid_cum[-1])])

    close_over_start = _ratio(p_close, p_start)
    out.update(
        {
            "cac_px_ret": (
                close_over_start - 1.0 if np.isfinite(close_over_start) else np.nan
            ),
            "cac_unmatch_imb": _ratio(unmatch_imb, m_close),
            "cac_vol_share": _ratio(m_close, v_day),
        }
    )
    return out


def compute_continuous_fields(raw: pd.DataFrame) -> dict[str, float]:
    out = {name: np.nan for name in FEATURE_NAMES if name.startswith("obd_")}
    if raw.empty:
        return out

    morning = raw.loc[_in_am(raw["created_at"])].copy()
    afternoon = raw.loc[_in_pm_continuous(raw["created_at"])].copy()
    am_state, am_buy, am_sell = _prepare_session(morning, AM_START_SECONDS, N_AM_POINTS)
    pm_state, pm_buy, pm_sell = _prepare_session(afternoon, PM_START_SECONDS, N_PM_POINTS)
    am_metrics = _book_metrics(am_state, N_AM_POINTS)
    pm_metrics = _book_metrics(pm_state, N_PM_POINTS)

    full_bbo = np.concatenate([am_metrics["bbo_imb"], pm_metrics["bbo_imb"]])
    full_imb = np.concatenate([am_metrics["book5_imb"], pm_metrics["book5_imb"]])
    full_amt = np.concatenate([am_metrics["book5_amt_imb"], pm_metrics["book5_amt_imb"]])

    am_flow = _limit_flow_sums(am_metrics, am_buy, am_sell)
    pm_flow = _limit_flow_sums(pm_metrics, pm_buy, pm_sell)
    n_stable = am_flow["n_stable"] + pm_flow["n_stable"]

    p_1445 = _last_price_at_or_before(raw, CLOSE12_START_SECONDS)
    p_1457 = _last_price_at_or_before(raw, PM_END_SECONDS)
    ret_1445 = _ratio(p_1457, p_1445)
    cum_end = _last_cum(raw, PM_END_SECONDS, strict=False)
    cum_before = _last_cum(raw, CLOSE12_START_SECONDS, strict=True)
    v_interval = (
        cum_end - cum_before
        if np.isfinite(cum_end) and np.isfinite(cum_before) and cum_end >= cum_before - EPS
        else np.nan
    )
    close_hits_cum = _last_cum(raw, CLOSE_SECONDS + 60 - 1e-9, strict=False)
    v_day = close_hits_cum
    if not np.isfinite(v_day):
        v_day = _last_cum(raw, CLOSE_SECONDS + 24 * 3600, strict=False)

    out.update(
        {
            "obd_bbo_imb_tw": _mean(full_bbo),
            "obd_book5_imb_tw": _mean(full_imb),
            "obd_book5_imb_std": _std(full_imb),
            "obd_book5_amt_imb_tw": _mean(full_amt),
            "obd_bid_add_rate": _rate(
                am_flow["bid_add"] + pm_flow["bid_add"],
                am_flow["bid_prev"] + pm_flow["bid_prev"],
                n_stable,
            ),
            "obd_ask_add_rate": _rate(
                am_flow["ask_add"] + pm_flow["ask_add"],
                am_flow["ask_prev"] + pm_flow["ask_prev"],
                n_stable,
            ),
            "obd_bid_cancel_rate": _rate(
                am_flow["bid_cancel"] + pm_flow["bid_cancel"],
                am_flow["bid_prev"] + pm_flow["bid_prev"],
                n_stable,
            ),
            "obd_ask_cancel_rate": _rate(
                am_flow["ask_cancel"] + pm_flow["ask_cancel"],
                am_flow["ask_prev"] + pm_flow["ask_prev"],
                n_stable,
            ),
            "obd_rel_spread_close30": _mean(pm_metrics["relative_spread"][CLOSE30_SLICE]),
            "obd_quote_churn_close30": _mean(pm_metrics["churn"][CLOSE30_CHURN_SLICE]),
            "obd_ret_1445_1457": (
                ret_1445 - 1.0 if np.isfinite(ret_1445) else np.nan
            ),
            "obd_rv_1445_1457": _std(pm_metrics["mid_ret"][CLOSE12_RET_SLICE]),
            "obd_vol_share_1445_1457": _ratio(v_interval, v_day),
        }
    )
    return out


def compute_stock_fields(symbol: str, ticks: pd.DataFrame) -> dict[str, float | str]:
    out = _empty_fields(symbol)
    if ticks.empty:
        return out
    raw = ticks.sort_values("created_at", kind="stable").drop_duplicates(
        "created_at", keep="last"
    ).reset_index(drop=True)
    seconds = _clock_seconds(raw["created_at"])
    keep = (seconds >= AM_START_SECONDS) & (seconds <= CLOSE_SECONDS)
    raw = raw.loc[keep].reset_index(drop=True)
    if raw.empty:
        return out
    out.update(compute_continuous_fields(raw))
    out.update(compute_close_auction_fields(raw))
    return out


def compute_day(path: Path) -> pd.DataFrame:
    rows = [compute_stock_fields(symbol, ticks) for symbol, ticks in iter_symbol_ticks(path)]
    return pd.DataFrame(rows, columns=["code"] + FEATURE_NAMES).sort_values("code").reset_index(drop=True)


def list_output_days(output_root: Path) -> list[str]:
    return sorted(
        day
        for path in output_root.glob("*.fea")
        if (day := _date_from_path(path)) is not None
    )


def update_feature_metadata(
    *,
    meta_dir: Path,
    start: str,
    end: str,
    n_stocks: int,
    n_days: int,
    tick_root: Path,
) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "feature_list.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    payload.update(
        {
            "batch": BATCH_NAME,
            "availability": "daily",
            "adjustment": "none",
            "source_tick": str(tick_root),
            "feature_names": FEATURE_NAMES,
            "start": start,
            "end": end,
            "n_stocks": n_stocks,
            "n_days": n_days,
            "lookback_days": {"maximum": 0},
            "tick_window": (
                f"{AM_SESSION_START}-{AM_SESSION_END}+"
                f"{PM_SESSION_START}-{PM_SESSION_END}"
            ),
            "close_auction_window": f"{PM_SESSION_END}-{CLOSE_TIME}",
            "grid_seconds": GRID_SECONDS,
            "state_fill": "forward",
            "flow_fill": "zero",
            "auction_state_fill": "none",
            "date_semantics": "source_day",
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute tick/daily_v1 fields")
    parser.add_argument("--tick-root", default=TICK_ROOT)
    parser.add_argument("--output-root", default=DAILY_DIR)
    dates = parser.add_mutually_exclusive_group(required=False)
    dates.add_argument("--date", help="single source day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    tick_root = Path(args.tick_root)
    output_root = Path(args.output_root)
    available_days = sorted(list_dated_files(tick_root, "sz_daily_"))
    if not available_days:
        raise FileNotFoundError(f"no sz_daily tick panels under {tick_root}")

    if args.date:
        start = end = parse_yyyymmdd(args.date)
    else:
        start = parse_yyyymmdd(args.start)
        end = parse_yyyymmdd(args.end) if args.end else available_days[-1]
    target_days = [day for day in available_days if start <= day <= end]
    if not target_days:
        raise FileNotFoundError(f"no tick days in [{start}, {end}]")

    output_root.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    stock_counts: list[int] = []
    for day in target_days:
        output_path = output_root / f"{day}.fea"
        if output_path.exists() and not args.overwrite:
            if args.skip_existing:
                skipped += 1
                continue
            raise FileExistsError(
                f"{output_path} already exists; use --overwrite or --skip-existing"
            )
        source_path = resolve_tick_path(tick_root, day)
        if source_path is None:
            print(f"[skip] {day} missing sz_daily tick panel", flush=True)
            continue
        fields = compute_day(source_path)
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        print(f"[write] {day} rows={len(fields)} -> {output_path}", flush=True)

    output_days = list_output_days(output_root)
    meta_start = (
        pd.Timestamp(output_days[0]).strftime("%Y-%m-%d")
        if output_days
        else pd.Timestamp(start).strftime("%Y-%m-%d")
    )
    meta_end = (
        pd.Timestamp(output_days[-1]).strftime("%Y-%m-%d")
        if output_days
        else pd.Timestamp(end).strftime("%Y-%m-%d")
    )
    update_feature_metadata(
        meta_dir=Path(META_DIR) if str(output_root) == DAILY_DIR else output_root.parent / "meta",
        start=meta_start,
        end=meta_end,
        n_stocks=max(stock_counts) if stock_counts else 0,
        n_days=len(output_days),
        tick_root=tick_root,
    )
    print(
        f"[done] batch={BATCH_NAME} written={written} skipped={skipped} "
        f"stocks={max(stock_counts) if stock_counts else 0} features={len(FEATURE_NAMES)} "
        f"output={output_root}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
