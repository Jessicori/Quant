#!/usr/bin/env python3
"""Compute unadjusted SZSE open-call morning fields from tick panels.

Uses published snapshots only (no 3-second virtual grid).  The call-auction
window is 09:15:00-09:25:00; morning cumulative volume is taken from the last
tick at or before 11:30:00.  ChiNext 09:25 snapshots are often still
indicative (price=last_volume=0, a1=b1); those use a1/a1_v as the open.
Record batches are processed one at a time so a full daily panel is never
materialized in memory.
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
    CONTINUOUS_START_SECONDS,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    LOCK_SECONDS,
    META_DIR,
    MIN_FLOW_PAIRS,
    MIN_LOCK_TICKS,
    MORNING_DIR,
    OPEN_SECONDS,
    OPEN_TIME,
    PRICE_EPS,
    SESSION_END,
    SESSION_END_SECONDS,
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


def _first_at_or_after(seconds: np.ndarray, threshold: float) -> int | None:
    hits = np.flatnonzero(seconds >= threshold)
    return int(hits[0]) if len(hits) else None


def _last_at_or_before(seconds: np.ndarray, threshold: float) -> int | None:
    hits = np.flatnonzero(seconds <= threshold)
    return int(hits[-1]) if len(hits) else None


def _empty_fields(code: str) -> dict[str, float | str]:
    return {"code": normalize_code(code), **{name: np.nan for name in FEATURE_NAMES}}


def _ffill(values: list[float]) -> list[float]:
    filled: list[float] = []
    last = np.nan
    for value in values:
        if np.isfinite(value):
            last = float(value)
        filled.append(last)
    return filled


def _ratio(numer: float, denom: float) -> float:
    if not np.isfinite(numer) or not np.isfinite(denom) or denom <= EPS:
        return np.nan
    return float(numer / denom)


def _rate(numer: float, denom: float, n_pairs: int, minimum: int = MIN_FLOW_PAIRS) -> float:
    if n_pairs < minimum:
        return np.nan
    return _ratio(numer, denom)


def _attribute(
    delta_match: float,
    delta_price: float,
    delta_unmatch_bid: float,
    delta_unmatch_ask: float,
    *,
    allow_cancel: bool,
) -> tuple[float, float, float, float]:
    """Return bid_add, ask_add, bid_cnl, ask_cnl for one published step."""
    if not np.isfinite(delta_match) or abs(delta_match) <= EPS:
        return 0.0, 0.0, 0.0, 0.0

    if delta_match > EPS:
        qty = float(delta_match)
        if delta_price > PRICE_EPS:
            return qty, 0.0, 0.0, 0.0
        if delta_price < -PRICE_EPS:
            return 0.0, qty, 0.0, 0.0
        if delta_unmatch_ask < -EPS:
            return qty, 0.0, 0.0, 0.0
        if delta_unmatch_bid < -EPS:
            return 0.0, qty, 0.0, 0.0
        half = 0.5 * qty
        return half, half, 0.0, 0.0

    if not allow_cancel:
        return 0.0, 0.0, 0.0, 0.0
    qty = float(-delta_match)
    if delta_price < -PRICE_EPS:
        return 0.0, 0.0, qty, 0.0
    if delta_price > PRICE_EPS:
        return 0.0, 0.0, 0.0, qty
    if delta_unmatch_ask > EPS:
        return 0.0, 0.0, qty, 0.0
    if delta_unmatch_bid > EPS:
        return 0.0, 0.0, 0.0, qty
    half = 0.5 * qty
    return 0.0, 0.0, half, half


def _accumulate_flow(
    match: np.ndarray,
    price: np.ndarray,
    unmatch_bid: np.ndarray,
    unmatch_ask: np.ndarray,
    start: int | None,
    end: int | None,
    *,
    allow_cancel: bool,
    skip_unmatched_at: int | None = None,
) -> tuple[float, float, float, float, int]:
    bid_add = ask_add = bid_cnl = ask_cnl = 0.0
    n_pairs = 0
    if start is None or end is None or end <= start:
        return bid_add, ask_add, bid_cnl, ask_cnl, n_pairs
    for index in range(start + 1, end + 1):
        prev_match, curr_match = match[index - 1], match[index]
        prev_price, curr_price = price[index - 1], price[index]
        if not (
            np.isfinite(prev_match)
            and np.isfinite(curr_match)
            and np.isfinite(prev_price)
            and np.isfinite(curr_price)
            and prev_match > EPS
            and curr_match > EPS
            and prev_price > EPS
            and curr_price > EPS
        ):
            continue
        n_pairs += 1
        use_unmatched = index != skip_unmatched_at and np.isfinite(
            unmatch_bid[index - 1]
        ) and np.isfinite(unmatch_bid[index]) and np.isfinite(
            unmatch_ask[index - 1]
        ) and np.isfinite(unmatch_ask[index])
        delta_unmatch_bid = (
            float(unmatch_bid[index] - unmatch_bid[index - 1]) if use_unmatched else 0.0
        )
        delta_unmatch_ask = (
            float(unmatch_ask[index] - unmatch_ask[index - 1]) if use_unmatched else 0.0
        )
        step_bid_add, step_ask_add, step_bid_cnl, step_ask_cnl = _attribute(
            float(curr_match - prev_match),
            float(curr_price - prev_price),
            delta_unmatch_bid,
            delta_unmatch_ask,
            allow_cancel=allow_cancel,
        )
        bid_add += step_bid_add
        ask_add += step_ask_add
        bid_cnl += step_bid_cnl
        ask_cnl += step_ask_cnl
    return bid_add, ask_add, bid_cnl, ask_cnl, n_pairs


def _minute_last_price(
    seconds: np.ndarray, price: np.ndarray, minute: int
) -> float:
    low = 9 * 3600 + minute * 60
    high = low + 60
    hits = np.flatnonzero(
        (seconds >= low) & (seconds < high) & (seconds < OPEN_SECONDS) & np.isfinite(price)
    )
    return float(price[hits[-1]]) if len(hits) else np.nan


def compute_stock_fields(symbol: str, ticks: pd.DataFrame) -> dict[str, float | str]:
    """Compute all open-call fields for one stock from published ticks."""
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
        # Never treat a 09:30+ continuous print as the call open.
        open_idx = None

    lock_idx_valid = lock_idx
    if lock_idx is not None and not (
        np.isfinite(price[lock_idx]) and np.isfinite(match[lock_idx])
    ):
        lock_idx_valid = None

    # Main/SME: 09:25 is a real trade (price + last_volume). ChiNext often still
    # publishes an indicative a1=b1 snapshot with price=last_volume=0; keep a1/a1_v
    # and unmatched. Do not blank the tick into NaN.
    skip_unmatched_at: int | None = None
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
            skip_unmatched_at = open_idx
        elif not (
            bool(indicative[open_idx])
            and np.isfinite(price[open_idx])
            and np.isfinite(match[open_idx])
        ):
            price[open_idx] = np.nan
            match[open_idx] = np.nan
            unmatch_bid[open_idx] = np.nan
            unmatch_ask[open_idx] = np.nan
            skip_unmatched_at = open_idx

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
    p_min_2025 = float(late_prices.min()) if len(late_prices) else np.nan

    minute_pre20 = _ffill([_minute_last_price(seconds, price, minute) for minute in range(15, 20)])
    p_19 = minute_pre20[-1]
    p_20_series = _ffill(minute_pre20 + [p_lock])
    jump_pre20 = []
    for left, right in zip(p_20_series[:-1], p_20_series[1:]):
        if np.isfinite(left) and np.isfinite(right) and left > EPS:
            jump_pre20.append(right / left - 1.0)
        else:
            jump_pre20.append(np.nan)
    jump_pre20_valid = np.array(jump_pre20, dtype=float)
    px_jump_std = (
        float(np.nanstd(jump_pre20_valid, ddof=1))
        if int(np.isfinite(jump_pre20_valid).sum()) >= 2
        else np.nan
    )
    p_24 = _minute_last_price(seconds, price, 24)

    first_idx = 0
    bid_add_pre20, ask_add_pre20, bid_cnl_pre20, ask_cnl_pre20, n_pre20 = _accumulate_flow(
        match, price, unmatch_bid, unmatch_ask, first_idx, lock_idx_valid, allow_cancel=True
    )
    bid_add_2025 = ask_add_2025 = bid_cnl_2025 = ask_cnl_2025 = 0.0
    n_2025 = 0
    if lock_idx_valid is not None and open_idx is not None:
        bid_add_2025, ask_add_2025, _, _, n_2025 = _accumulate_flow(
            match,
            price,
            unmatch_bid,
            unmatch_ask,
            lock_idx_valid,
            open_idx,
            allow_cancel=False,
            skip_unmatched_at=skip_unmatched_at,
        )

    bid_cnl_lock = ask_cnl_lock = np.nan
    n_lock_pairs = 0
    if lock_idx_valid is not None and lock_idx_valid + 1 >= MIN_LOCK_TICKS:
        lock_start = lock_idx_valid - 2
        _, _, bid_cnl_lock, ask_cnl_lock, n_lock_pairs = _accumulate_flow(
            match, price, unmatch_bid, unmatch_ask, lock_start, lock_idx_valid, allow_cancel=True
        )
        if n_lock_pairs < 2:
            bid_cnl_lock = ask_cnl_lock = np.nan

    bid_add_open = ask_add_open = np.nan
    n_open_pairs = 0
    if open_idx is not None and open_idx + 1 >= MIN_LOCK_TICKS:
        open_start = open_idx - 2
        bid_add_open, ask_add_open, _, _, n_open_pairs = _accumulate_flow(
            match,
            price,
            unmatch_bid,
            unmatch_ask,
            open_start,
            open_idx,
            allow_cancel=False,
            skip_unmatched_at=skip_unmatched_at,
        )
        if n_open_pairs < 2:
            bid_add_open = ask_add_open = np.nan

    pre_open_hits = np.flatnonzero((seconds < OPEN_SECONDS) & np.isfinite(price) & np.isfinite(match))
    if len(pre_open_hits):
        last_call = int(pre_open_hits[-1])
        unmatch_imb = unmatch_bid[last_call] - unmatch_ask[last_call]
    else:
        unmatch_imb = np.nan

    out.update(
        {
            "auc_px_ret_pre20": _ratio(p_lock, p_start) - 1.0 if np.isfinite(_ratio(p_lock, p_start)) else np.nan,
            "auc_px_range_pre20": _ratio(p_max_pre20 - p_min_pre20, p_start),
            "auc_px_rev_up": _ratio(max(p_max_pre20 - p_lock, 0.0), p_start)
            if np.isfinite(p_max_pre20) and np.isfinite(p_lock)
            else np.nan,
            "auc_px_rev_dn": _ratio(max(p_lock - p_min_pre20, 0.0), p_start)
            if np.isfinite(p_min_pre20) and np.isfinite(p_lock)
            else np.nan,
            "auc_px_jump_std": px_jump_std,
            "auc_px_jump_lock": _ratio(p_lock, p_19) - 1.0 if np.isfinite(_ratio(p_lock, p_19)) else np.nan,
            "auc_bid_add_rate_pre20": _rate(bid_add_pre20, m_lock, n_pre20),
            "auc_bid_cnl_rate_pre20": _rate(bid_cnl_pre20, m_lock, n_pre20),
            "auc_bid_net_rate_pre20": _rate(bid_add_pre20 - bid_cnl_pre20, m_lock, n_pre20),
            "auc_ask_add_rate_pre20": _rate(ask_add_pre20, m_lock, n_pre20),
            "auc_ask_cnl_rate_pre20": _rate(ask_cnl_pre20, m_lock, n_pre20),
            "auc_ask_net_rate_pre20": _rate(ask_add_pre20 - ask_cnl_pre20, m_lock, n_pre20),
            "auc_bid_cnl_rate_lock": _ratio(bid_cnl_lock, m_lock) if n_lock_pairs >= 2 else np.nan,
            "auc_ask_cnl_rate_lock": _ratio(ask_cnl_lock, m_lock) if n_lock_pairs >= 2 else np.nan,
            "auc_px_ret_2025": _ratio(p_open, p_lock) - 1.0 if np.isfinite(_ratio(p_open, p_lock)) else np.nan,
            "auc_px_rev_up_2025": _ratio(max(p_max_2025 - p_open, 0.0), p_lock)
            if np.isfinite(p_max_2025) and np.isfinite(p_open)
            else np.nan,
            "auc_px_rev_dn_2025": _ratio(max(p_open - p_min_2025, 0.0), p_lock)
            if np.isfinite(p_min_2025) and np.isfinite(p_open)
            else np.nan,
            "auc_px_jump_open": _ratio(p_open, p_24) - 1.0 if np.isfinite(_ratio(p_open, p_24)) else np.nan,
            "auc_bid_add_rate_2025": _rate(bid_add_2025, m_open, n_2025),
            "auc_ask_add_rate_2025": _rate(ask_add_2025, m_open, n_2025),
            "auc_add_imb_2025": _rate(bid_add_2025 - ask_add_2025, m_open, n_2025),
            "auc_unmatch_imb_2025": _ratio(unmatch_imb, m_open),
            "auc_bid_add_rate_open": _ratio(bid_add_open, m_open) if n_open_pairs >= 2 else np.nan,
            "auc_ask_add_rate_open": _ratio(ask_add_open, m_open) if n_open_pairs >= 2 else np.nan,
            "auc_add_imb_open": (
                _ratio(bid_add_open - ask_add_open, m_open) if n_open_pairs >= 2 else np.nan
            ),
            "auc_open_vol_share_am": _ratio(m_open, v_am),
        }
    )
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
            "grid_seconds": None,
            "state_fill": "none",
            "flow_fill": "none",
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute morning open-call tick fields")
    parser.add_argument("--tick-root", default=TICK_ROOT)
    parser.add_argument("--output-root", default=MORNING_DIR)
    dates = parser.add_mutually_exclusive_group(required=False)
    dates.add_argument("--date", help="single day YYYYMMDD or YYYY-MM-DD")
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
            raise FileExistsError(f"{output_path} already exists; use --overwrite or --skip-existing")
        source_path = resolve_tick_path(tick_root, day)
        if source_path is None:
            print(f"[skip] {day} missing tick panel")
            continue
        fields = compute_day(source_path)
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        print(f"[write] {day} rows={len(fields)} -> {output_path}")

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
        f"output={output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
