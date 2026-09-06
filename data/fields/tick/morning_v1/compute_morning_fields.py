#!/usr/bin/env python3
"""Compute unadjusted morning tick fields: 09:30-11:30 book + 09:15-09:25 open call.

Continuous-auction columns use a virtual 3-second grid (state forward-fill,
incremental trades zero-fill). Open-call columns use published snapshots only
(no grid). ChiNext 09:25 often stays indicative; a 09:30 continuous print is
never used as the call open. Record batches are processed one stock at a time.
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
    AUCTION_START,
    AUCTION_START_SECONDS,
    BATCH_NAME,
    CLOSE15_START_SLOT,
    CLOSE5_START_SLOT,
    CONTINUOUS_START_SECONDS,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    GRID_SECONDS,
    IMPACT_NOTIONAL_10W,
    IMPACT_NOTIONAL_50W,
    LOCK_SECONDS,
    META_DIR,
    MIN_GRID_OBSERVATIONS,
    MORNING_DIR,
    N_GRID_POINTS,
    OPEN30_END_SLOT,
    OPEN_SECONDS,
    OPEN_TIME,
    PRICE_EPS,
    SESSION_END,
    SESSION_END_SECONDS,
    SESSION_START,
    SESSION_START_SECONDS,
    SLIP_SAMPLE_SLOTS,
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
    """Prefer the live morning panel; use the completed daily panel for backfill."""
    morning = tick_root / f"sz_morning_{day}.fea"
    if morning.is_file():
        return morning
    daily = tick_root / f"sz_daily_{day}.fea"
    return daily if daily.is_file() else None


def _as_shanghai(values: pd.Series) -> pd.Series:
    stamps = pd.to_datetime(values, errors="coerce")
    if stamps.dt.tz is None:
        return stamps.dt.tz_localize("Asia/Shanghai")
    return stamps.dt.tz_convert("Asia/Shanghai")


def _in_morning_panel(stamps: pd.Series) -> pd.Series:
    clock = stamps.dt.strftime("%H:%M:%S")
    return (clock >= AUCTION_START) & (clock <= SESSION_END)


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
            frame = frame.loc[_in_morning_panel(frame["created_at"])].copy()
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


def _clock_seconds(stamps: pd.Series) -> np.ndarray:
    return (
        stamps.dt.hour.to_numpy(dtype=float) * 3600
        + stamps.dt.minute.to_numpy(dtype=float) * 60
        + stamps.dt.second.to_numpy(dtype=float)
        + stamps.dt.microsecond.to_numpy(dtype=float) / 1_000_000
    )


def _slot_indices(stamps: pd.Series) -> np.ndarray:
    seconds = _clock_seconds(stamps)
    slots = np.ceil((seconds - SESSION_START_SECONDS) / GRID_SECONDS - 1e-10).astype(int)
    return np.clip(slots, 0, N_GRID_POINTS - 1)


def _expand_state(events: pd.DataFrame) -> dict[str, np.ndarray]:
    slots = events["grid_slot"].to_numpy(dtype=int)
    stops = np.append(slots[1:], N_GRID_POINTS)
    lengths = stops - slots
    result: dict[str, np.ndarray] = {}
    for column in STATE_COLUMNS:
        values = pd.to_numeric(events[column], errors="coerce").to_numpy(dtype=float)
        expanded = np.full(N_GRID_POINTS, np.nan, dtype=float)
        expanded[slots[0] :] = np.repeat(values, lengths)
        result[column] = expanded
    return result


def _mean(values: np.ndarray, minimum: int = MIN_GRID_OBSERVATIONS) -> float:
    valid = np.isfinite(values)
    return float(values[valid].mean()) if int(valid.sum()) >= minimum else np.nan


def _std(values: np.ndarray, minimum: int = MIN_GRID_OBSERVATIONS) -> float:
    valid = np.isfinite(values)
    return float(values[valid].std(ddof=1)) if int(valid.sum()) >= minimum else np.nan


def _percentile(values: np.ndarray, q: float, minimum: int = MIN_GRID_OBSERVATIONS) -> float:
    valid = values[np.isfinite(values)]
    return float(np.percentile(valid, q)) if len(valid) >= minimum else np.nan


def _vwap_for_notional(
    prices: np.ndarray,
    sizes: np.ndarray,
    notional: float,
    last_price: np.ndarray,
) -> np.ndarray:
    """Walk displayed levels by yuan; leftover fills at the 5th-level price."""
    n = prices.shape[0]
    remaining = np.full(n, float(notional), dtype=float)
    spent = np.zeros(n, dtype=float)
    qty = np.zeros(n, dtype=float)
    for i in range(prices.shape[1]):
        p = prices[:, i]
        s = sizes[:, i]
        valid = np.isfinite(p) & np.isfinite(s) & (p > EPS) & (s > EPS) & (remaining > EPS)
        take = np.minimum(remaining[valid], p[valid] * s[valid])
        spent[valid] += take
        qty[valid] += take / p[valid]
        remaining[valid] -= take
    leftover = remaining > EPS
    last_ok = leftover & np.isfinite(last_price) & (last_price > EPS)
    extra = remaining[last_ok]
    spent[last_ok] += extra
    qty[last_ok] += extra / last_price[last_ok]
    vwap = np.full(n, np.nan)
    ok = (qty > EPS) & (~leftover | last_ok)
    vwap[ok] = spent[ok] / qty[ok]
    return vwap


def _slip_vs_best(vwap: np.ndarray, best: np.ndarray, *, buy: bool) -> np.ndarray:
    out = np.full(vwap.shape[0], np.nan)
    ok = np.isfinite(vwap) & np.isfinite(best) & (best > EPS)
    if buy:
        out[ok] = (vwap[ok] - best[ok]) / best[ok]
    else:
        out[ok] = (best[ok] - vwap[ok]) / best[ok]
    return out


def _empty_fields(code: str) -> dict[str, float | str]:
    return {"code": normalize_code(code), **{name: np.nan for name in FEATURE_NAMES}}


def _ratio(numer: float, denom: float) -> float:
    if not np.isfinite(numer) or not np.isfinite(denom) or denom <= EPS:
        return np.nan
    return float(numer / denom)


def _first_at_or_after(seconds: np.ndarray, threshold: float) -> int | None:
    hits = np.flatnonzero(seconds >= threshold)
    return int(hits[0]) if len(hits) else None


def _last_at_or_before(seconds: np.ndarray, threshold: float) -> int | None:
    hits = np.flatnonzero(seconds <= threshold)
    return int(hits[-1]) if len(hits) else None


def _infer_trade_signs(
    raw: pd.DataFrame, raw_volume: np.ndarray, raw_amount: np.ndarray
) -> np.ndarray:
    """High-confidence trade signs from the preceding published book, not trade_type."""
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


def compute_auction_fields(raw: pd.DataFrame) -> dict[str, float]:
    """Open-call fields from published 09:15-09:25 ticks; V_am through 11:30."""
    out = {name: np.nan for name in FEATURE_NAMES if name.startswith("auc_")}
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

    indicative = (
        np.isfinite(ask1)
        & np.isfinite(bid1)
        & (ask1 > EPS)
        & (bid1 > EPS)
        & (np.abs(ask1 - bid1) <= PRICE_EPS)
        & np.isfinite(ask1_volume)
        & (ask1_volume > EPS)
    )
    price = np.where(indicative, ask1, np.nan)
    match = np.where(indicative, ask1_volume, np.nan)
    unmatch_bid = np.where(np.isfinite(unmatch_bid), np.maximum(unmatch_bid, 0.0), 0.0)
    unmatch_ask = np.where(np.isfinite(unmatch_ask), np.maximum(unmatch_ask, 0.0), 0.0)

    lock_idx = _first_at_or_after(seconds, LOCK_SECONDS)
    open_idx = _first_at_or_after(seconds, OPEN_SECONDS)
    am_idx = _last_at_or_before(seconds, SESSION_END_SECONDS)
    if open_idx is not None and float(seconds[open_idx]) >= CONTINUOUS_START_SECONDS:
        open_idx = None

    lock_idx_valid = lock_idx
    if lock_idx is not None and not (
        np.isfinite(price[lock_idx]) and np.isfinite(match[lock_idx])
    ):
        lock_idx_valid = None

    if open_idx is not None:
        open_price = snapshot_price[open_idx]
        open_match = last_volume[open_idx]
        trade_open = (
            np.isfinite(open_price)
            and open_price > EPS
            and np.isfinite(open_match)
            and open_match > EPS
        )
        if trade_open:
            price[open_idx] = open_price
            match[open_idx] = open_match
            unmatch_bid[open_idx] = np.nan
            unmatch_ask[open_idx] = np.nan
        elif not (
            bool(indicative[open_idx])
            and np.isfinite(price[open_idx])
            and np.isfinite(match[open_idx])
        ):
            price[open_idx] = np.nan
            match[open_idx] = np.nan
            unmatch_bid[open_idx] = np.nan
            unmatch_ask[open_idx] = np.nan

    m_lock = float(match[lock_idx_valid]) if lock_idx_valid is not None else np.nan
    p_lock = float(price[lock_idx_valid]) if lock_idx_valid is not None else np.nan
    m_open = float(match[open_idx]) if open_idx is not None else np.nan
    p_open = float(price[open_idx]) if open_idx is not None else np.nan
    v_am = float(cum_volume[am_idx]) if am_idx is not None else np.nan

    pre_lock = (seconds >= AUCTION_START_SECONDS) & (seconds < LOCK_SECONDS)
    start_hits = np.flatnonzero(pre_lock & np.isfinite(price))
    p_start = float(price[start_hits[0]]) if len(start_hits) else np.nan
    pre_lock_prices = price[pre_lock & np.isfinite(price)]
    p_max_pre20 = float(pre_lock_prices.max()) if len(pre_lock_prices) else np.nan
    p_min_pre20 = float(pre_lock_prices.min()) if len(pre_lock_prices) else np.nan

    late = (seconds >= LOCK_SECONDS) & (seconds < OPEN_SECONDS)
    late_prices = price[late & np.isfinite(price)]
    p_max_2025 = float(late_prices.max()) if len(late_prices) else np.nan

    pre_open_hits = np.flatnonzero(
        (seconds < OPEN_SECONDS) & np.isfinite(price) & np.isfinite(match)
    )
    if len(pre_open_hits):
        last_call = int(pre_open_hits[-1])
        unmatch_imb = unmatch_bid[last_call] - unmatch_ask[last_call]
    else:
        unmatch_imb = np.nan

    lock_over_start = _ratio(p_lock, p_start)
    open_over_lock = _ratio(p_open, p_lock)
    out.update(
        {
            "auc_px_ret_pre20": (
                lock_over_start - 1.0 if np.isfinite(lock_over_start) else np.nan
            ),
            "auc_px_range_pre20": _ratio(p_max_pre20 - p_min_pre20, p_start),
            "auc_px_rev_up": (
                _ratio(max(p_max_pre20 - p_lock, 0.0), p_start)
                if np.isfinite(p_max_pre20) and np.isfinite(p_lock)
                else np.nan
            ),
            "auc_px_ret_2025": (
                open_over_lock - 1.0 if np.isfinite(open_over_lock) else np.nan
            ),
            "auc_px_rev_up_2025": (
                _ratio(max(p_max_2025 - p_open, 0.0), p_lock)
                if np.isfinite(p_max_2025) and np.isfinite(p_open)
                else np.nan
            ),
            "auc_unmatch_imb_2025": _ratio(unmatch_imb, m_open),
            "auc_open_vol_share_am": _ratio(m_open, v_am),
        }
    )
    return out


def compute_continuous_fields(raw: pd.DataFrame) -> dict[str, float]:
    """09:30-11:30 order-book fields on the virtual 3-second grid."""
    out = {name: np.nan for name in FEATURE_NAMES if name.startswith("ob_")}
    if raw.empty:
        return out

    seconds = _clock_seconds(raw["created_at"])
    keep = (seconds >= SESSION_START_SECONDS) & (seconds <= SESSION_END_SECONDS)
    cont = raw.loc[keep].copy()
    if cont.empty:
        return out

    cont = cont.sort_values("created_at", kind="stable").drop_duplicates(
        "created_at", keep="last"
    ).reset_index(drop=True)
    cont["grid_slot"] = _slot_indices(cont["created_at"])
    events = cont.drop_duplicates("grid_slot", keep="last").reset_index(drop=True)
    state = _expand_state(events)

    a_price = np.column_stack([state[f"a{level}"] for level in range(1, 6)])
    b_price = np.column_stack([state[f"b{level}"] for level in range(1, 6)])
    a_volume = np.column_stack([state[f"a{level}_v"] for level in range(1, 6)])
    b_volume = np.column_stack([state[f"b{level}_v"] for level in range(1, 6)])

    a1, b1 = a_price[:, 0], b_price[:, 0]
    a1_volume, b1_volume = a_volume[:, 0], b_volume[:, 0]
    mid = (a1 + b1) / 2.0
    quote_valid = np.isfinite(mid) & (a1 > 0) & (b1 > 0) & (a1 >= b1)
    bbo_depth = a1_volume + b1_volume
    bbo_depth_valid = np.isfinite(a1_volume) & np.isfinite(b1_volume) & (bbo_depth > EPS)
    ask_depth = a_volume.sum(axis=1)
    bid_depth = b_volume.sum(axis=1)
    total_depth = ask_depth + bid_depth
    book_depth_valid = (
        np.isfinite(a_volume).all(axis=1)
        & np.isfinite(b_volume).all(axis=1)
        & (total_depth > EPS)
    )
    book_amount_valid = (
        book_depth_valid
        & np.isfinite(a_price).all(axis=1)
        & np.isfinite(b_price).all(axis=1)
    )

    bbo_imb = np.full(N_GRID_POINTS, np.nan)
    bbo_imb[bbo_depth_valid] = (
        (b1_volume[bbo_depth_valid] - a1_volume[bbo_depth_valid])
        / bbo_depth[bbo_depth_valid]
    )
    book5_imb = np.full(N_GRID_POINTS, np.nan)
    book5_imb[book_depth_valid] = (
        (bid_depth[book_depth_valid] - ask_depth[book_depth_valid])
        / total_depth[book_depth_valid]
    )
    slope = np.full(N_GRID_POINTS, np.nan)
    both_imb = np.isfinite(book5_imb) & np.isfinite(bbo_imb)
    slope[both_imb] = book5_imb[both_imb] - bbo_imb[both_imb]

    ask_notional = (a_price * a_volume).sum(axis=1)
    bid_notional = (b_price * b_volume).sum(axis=1)
    total_notional = ask_notional + bid_notional
    amount_valid = book_amount_valid & (total_notional > EPS)
    book5_amt_imb = np.full(N_GRID_POINTS, np.nan)
    book5_amt_imb[amount_valid] = (
        (bid_notional[amount_valid] - ask_notional[amount_valid])
        / total_notional[amount_valid]
    )
    amt_log = np.full(N_GRID_POINTS, np.nan)
    amt_log[book_amount_valid] = np.log(np.maximum(total_notional[book_amount_valid], 0.0) + 1.0)
    amt_log_ratio = np.full(N_GRID_POINTS, np.nan)
    amt_log_ratio[book_amount_valid] = np.log(
        (np.maximum(bid_notional[book_amount_valid], 0.0) + 1.0)
        / (np.maximum(ask_notional[book_amount_valid], 0.0) + 1.0)
    )

    relative_spread = np.full(N_GRID_POINTS, np.nan)
    relative_spread[quote_valid] = (a1[quote_valid] - b1[quote_valid]) / mid[quote_valid]
    spread_x_depth = np.full(N_GRID_POINTS, np.nan)
    sx_valid = quote_valid & amount_valid
    spread_x_depth[sx_valid] = relative_spread[sx_valid] / np.log(
        total_notional[sx_valid] + 1.0
    )
    bid_avg_lvl = np.full(N_GRID_POINTS, np.nan)
    bid_lvl_valid = quote_valid & book_amount_valid & (bid_depth > EPS)
    bid_avg_lvl[bid_lvl_valid] = (
        mid[bid_lvl_valid] - bid_notional[bid_lvl_valid] / bid_depth[bid_lvl_valid]
    ) / mid[bid_lvl_valid]
    ask_avg_lvl = np.full(N_GRID_POINTS, np.nan)
    ask_lvl_valid = quote_valid & book_amount_valid & (ask_depth > EPS)
    ask_avg_lvl[ask_lvl_valid] = (
        ask_notional[ask_lvl_valid] / ask_depth[ask_lvl_valid] - mid[ask_lvl_valid]
    ) / mid[ask_lvl_valid]
    slip_slots = np.asarray(SLIP_SAMPLE_SLOTS, dtype=int)
    ask_px_m = a_price[slip_slots]
    ask_sz_m = a_volume[slip_slots]
    bid_px_m = b_price[slip_slots]
    bid_sz_m = b_volume[slip_slots]
    a1_m = a1[slip_slots]
    b1_m = b1[slip_slots]
    buy_slip_10w = _slip_vs_best(
        _vwap_for_notional(ask_px_m, ask_sz_m, IMPACT_NOTIONAL_10W, ask_px_m[:, 4]),
        a1_m,
        buy=True,
    )
    buy_slip_50w = _slip_vs_best(
        _vwap_for_notional(ask_px_m, ask_sz_m, IMPACT_NOTIONAL_50W, ask_px_m[:, 4]),
        a1_m,
        buy=True,
    )
    sell_slip_10w = _slip_vs_best(
        _vwap_for_notional(bid_px_m, bid_sz_m, IMPACT_NOTIONAL_10W, bid_px_m[:, 4]),
        b1_m,
        buy=False,
    )
    sell_slip_50w = _slip_vs_best(
        _vwap_for_notional(bid_px_m, bid_sz_m, IMPACT_NOTIONAL_50W, bid_px_m[:, 4]),
        b1_m,
        buy=False,
    )
    top1_depth_share = np.full(N_GRID_POINTS, np.nan)
    top1_depth_share[book_depth_valid] = (
        bbo_depth[book_depth_valid] / total_depth[book_depth_valid]
    )

    microprice = np.full(N_GRID_POINTS, np.nan)
    microprice_valid = quote_valid & bbo_depth_valid
    np.divide(
        a1 * b1_volume + b1 * a1_volume,
        bbo_depth,
        out=microprice,
        where=microprice_valid,
    )
    microprice_dev = np.full(N_GRID_POINTS, np.nan)
    microprice_dev[microprice_valid] = (
        (microprice[microprice_valid] - mid[microprice_valid]) / mid[microprice_valid]
    )

    wmid15 = np.full(N_GRID_POINTS, np.nan)
    wmid_valid = quote_valid & book_depth_valid
    np.divide(
        b1 * ask_depth + a1 * bid_depth,
        total_depth,
        out=wmid15,
        where=wmid_valid,
    )
    wmid15_dev = np.full(N_GRID_POINTS, np.nan)
    wmid15_dev[wmid_valid] = (wmid15[wmid_valid] - mid[wmid_valid]) / mid[wmid_valid]
    tilt = np.full(N_GRID_POINTS, np.nan)
    tilt_valid = microprice_valid & wmid_valid
    tilt[tilt_valid] = wmid15_dev[tilt_valid] - microprice_dev[tilt_valid]

    churn = np.full(N_GRID_POINTS - 1, np.nan)
    paired_book = book_depth_valid[1:] & book_depth_valid[:-1]
    depth_average = (total_depth[1:] + total_depth[:-1]) / 2.0
    quantity_change = (
        np.abs(a_volume[1:] - a_volume[:-1]).sum(axis=1)
        + np.abs(b_volume[1:] - b_volume[:-1]).sum(axis=1)
    )
    churn[paired_book] = quantity_change[paired_book] / depth_average[paired_book]

    raw_volume = pd.to_numeric(cont["last_volume"], errors="coerce").fillna(0.0).to_numpy(float)
    raw_amount = pd.to_numeric(cont["last_amount"], errors="coerce").fillna(0.0).to_numpy(float)
    raw_volume = np.maximum(raw_volume, 0.0)
    raw_amount = np.maximum(raw_amount, 0.0)
    signs = _infer_trade_signs(cont, raw_volume, raw_amount)
    signed_volume = raw_volume * signs
    signed_amount = raw_amount * signs
    total_trade_volume = float(raw_volume.sum())
    classified_volume = float(np.abs(signed_volume).sum())
    classified_amount = float(np.abs(signed_amount).sum())

    close5 = book5_imb[CLOSE5_START_SLOT:]
    close15 = book5_imb[CLOSE15_START_SLOT:]
    open30 = book5_imb[: OPEN30_END_SLOT + 1]
    close15_mean = _mean(close15)
    open30_mean = _mean(open30)
    imb_chg = (
        close15_mean - open30_mean
        if np.isfinite(close15_mean) and np.isfinite(open30_mean)
        else np.nan
    )

    out.update(
        {
            "ob_bbo_imb_tw": _mean(bbo_imb),
            "ob_book5_imb_tw": _mean(book5_imb),
            "ob_book5_imb_last": _mean(close5),
            "ob_book5_imb_chg": imb_chg,
            "ob_book5_imb_std": _std(book5_imb),
            "ob_book5_amt_imb_tw": _mean(book5_amt_imb),
            "ob_book5_imb_slope_tw": _mean(slope),
            "ob_book5_amt_log_tw": _mean(amt_log),
            "ob_book5_amt_log_ratio_tw": _mean(amt_log_ratio),
            "ob_spread_x_depth_tw": _mean(spread_x_depth),
            "ob_rel_spread_tw": _mean(relative_spread),
            "ob_rel_spread_p90": _percentile(relative_spread, 90.0),
            "ob_top1_depth_share_tw": _mean(top1_depth_share),
            "ob_bid_avg_price_lvl_tw": _mean(bid_avg_lvl),
            "ob_ask_avg_price_lvl_tw": _mean(ask_avg_lvl),
            "ob_buy_slip_10w_tw": _mean(buy_slip_10w),
            "ob_buy_slip_50w_tw": _mean(buy_slip_50w),
            "ob_sell_slip_10w_tw": _mean(sell_slip_10w),
            "ob_sell_slip_50w_tw": _mean(sell_slip_50w),
            "ob_microprice_dev_tw": _mean(microprice_dev),
            "ob_wmid15_dev_tw": _mean(wmid15_dev),
            "ob_microprice_tilt_tw": _mean(tilt),
            "ob_quote_churn": _mean(churn),
            "ob_trade_imb_vol": (
                float(signed_volume.sum() / classified_volume)
                if classified_volume > EPS
                else np.nan
            ),
            "ob_trade_imb_amount": (
                float(signed_amount.sum() / classified_amount)
                if classified_amount > EPS
                else np.nan
            ),
            "ob_trade_dir_vol_share": (
                float(classified_volume / total_trade_volume)
                if total_trade_volume > EPS
                else np.nan
            ),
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
    raw["created_at"] = _as_shanghai(raw["created_at"])
    seconds = _clock_seconds(raw["created_at"])
    keep = (seconds >= AUCTION_START_SECONDS) & (seconds <= SESSION_END_SECONDS)
    raw = raw.loc[keep].reset_index(drop=True)
    if raw.empty:
        return out
    out.update(compute_auction_fields(raw))
    out.update(compute_continuous_fields(raw))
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
            "availability": "morning",
            "adjustment": "none",
            "source_tick": str(tick_root),
            "feature_names": FEATURE_NAMES,
            "start": start,
            "end": end,
            "n_stocks": n_stocks,
            "n_days": n_days,
            "lookback_days": {"maximum": 0},
            "tick_window": f"{AUCTION_START}-{SESSION_END}",
            "auction_window": f"{AUCTION_START}-{OPEN_TIME}",
            "continuous_window": f"{SESSION_START}-{SESSION_END}",
            "grid_seconds": GRID_SECONDS,
            "state_fill": "forward",
            "flow_fill": "zero",
            "auction_state_fill": "none",
            "date_semantics": "source_day",
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute tick/morning_v1 fields")
    parser.add_argument("--tick-root", default=TICK_ROOT)
    parser.add_argument("--output-root", default=MORNING_DIR)
    dates = parser.add_mutually_exclusive_group(required=False)
    dates.add_argument("--date", help="single source day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    tick_root = Path(args.tick_root)
    output_root = Path(args.output_root)
    daily_days = list_dated_files(tick_root, "sz_daily_")
    morning_days = list_dated_files(tick_root, "sz_morning_")
    available_days = sorted(set(daily_days) | set(morning_days))
    if not available_days:
        raise FileNotFoundError(f"no tick panels under {tick_root}")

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
            print(f"[skip] {day} missing tick panel")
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
        meta_dir=Path(META_DIR) if str(output_root) == MORNING_DIR else output_root.parent / "meta",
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
