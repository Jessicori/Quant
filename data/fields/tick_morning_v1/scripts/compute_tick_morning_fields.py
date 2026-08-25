#!/usr/bin/env python3
"""Compute unadjusted 09:30--11:30 order-book fields from tick panels.

Tick panels omit unchanged 3-second snapshots.  This module reconstructs those
points virtually: quote and cumulative fields carry forward, while incremental
trade fields are zero for omitted points.  Record batches are processed one at
a time so a full daily panel is never materialized in memory.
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
    BATCH_NAME,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    FIELD_ROOT,
    GRID_SECONDS,
    META_DIR,
    MIN_CORR_PAIRS,
    MIN_GRID_OBSERVATIONS,
    MORNING_DIR,
    N_GRID_POINTS,
    SESSION_END,
    SESSION_START,
    STATE_COLUMNS,
    TICK_COLUMNS,
    TICK_ROOT,
)


DATE_IN_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")
SESSION_START_SECONDS = 9 * 3600 + 30 * 60
SESSION_END_SECONDS = 11 * 3600 + 30 * 60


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


def _in_continuous_morning(stamps: pd.Series) -> pd.Series:
    clock = stamps.dt.strftime("%H:%M:%S")
    return (clock >= SESSION_START) & (clock <= SESSION_END)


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
            frame = frame.loc[_in_continuous_morning(frame["created_at"])].copy()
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


def _slot_indices(stamps: pd.Series) -> np.ndarray:
    seconds = (
        stamps.dt.hour.to_numpy(dtype=float) * 3600
        + stamps.dt.minute.to_numpy(dtype=float) * 60
        + stamps.dt.second.to_numpy(dtype=float)
        + stamps.dt.microsecond.to_numpy(dtype=float) / 1_000_000
    )
    # A state arriving between slots becomes observable at the next 3-second
    # endpoint. Exact endpoints stay on their own slot.
    slots = np.ceil((seconds - SESSION_START_SECONDS) / GRID_SECONDS - 1e-10).astype(int)
    return np.clip(slots, 0, N_GRID_POINTS - 1)


def _expand_state(events: pd.DataFrame) -> dict[str, np.ndarray]:
    """Expand published state updates to a compact per-stock virtual grid.

    A raw NaN remains unknown until the next published snapshot.  Only absent
    grid slots are carried forward, so malformed source values are not hidden.
    """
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


def _first_valid(values: np.ndarray) -> float:
    valid = np.flatnonzero(np.isfinite(values))
    return float(values[valid[0]]) if len(valid) else np.nan


def _last_valid(values: np.ndarray) -> float:
    valid = np.flatnonzero(np.isfinite(values))
    return float(values[valid[-1]]) if len(valid) else np.nan


def _safe_corr(left: np.ndarray, right: np.ndarray) -> float:
    valid = np.isfinite(left) & np.isfinite(right)
    if int(valid.sum()) < MIN_CORR_PAIRS:
        return np.nan
    left_valid = left[valid]
    right_valid = right[valid]
    if left_valid.std() <= EPS or right_valid.std() <= EPS:
        return np.nan
    return float(np.corrcoef(left_valid, right_valid)[0, 1])


def _empty_fields(code: str) -> dict[str, float | str]:
    return {"code": normalize_code(code), **{name: np.nan for name in FEATURE_NAMES}}


def _infer_trade_signs(
    raw: pd.DataFrame, raw_volume: np.ndarray, raw_amount: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Infer only high-confidence trade directions without provider trade_type.

    The quote rule compares a tick's transaction price to the *preceding*
    published best bid/ask.  Trades inside the prior spread use the prior
    midpoint; unresolved ties use a non-carrying tick rule.  Exact ties remain
    unknown rather than inheriting a potentially stale direction.
    """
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
    return signs, transaction_price


def compute_stock_fields(symbol: str, ticks: pd.DataFrame) -> dict[str, float | str]:
    """Compute all fields for one stock without retaining other stocks' grids."""
    if ticks.empty:
        return _empty_fields(symbol)

    raw = ticks.sort_values("created_at", kind="stable").drop_duplicates(
        "created_at", keep="last"
    ).reset_index(drop=True)
    raw["grid_slot"] = _slot_indices(raw["created_at"])

    # Last published state in a slot is the state observable at that endpoint.
    events = raw.drop_duplicates("grid_slot", keep="last").reset_index(drop=True)
    state = _expand_state(events)

    a_price = np.column_stack([state[f"a{level}"] for level in range(1, 6)])
    b_price = np.column_stack([state[f"b{level}"] for level in range(1, 6)])
    a_volume = np.column_stack([state[f"a{level}_v"] for level in range(1, 6)])
    b_volume = np.column_stack([state[f"b{level}_v"] for level in range(1, 6)])

    a1, b1 = a_price[:, 0], b_price[:, 0]
    a1_volume, b1_volume = a_volume[:, 0], b_volume[:, 0]
    mid = (a1 + b1) / 2.0
    quote_valid = (
        np.isfinite(mid)
        & (a1 > 0)
        & (b1 > 0)
        & (a1 >= b1)
    )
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
    book_shape_valid = (
        quote_valid
        & np.isfinite(a_price).all(axis=1)
        & np.isfinite(b_price).all(axis=1)
        & np.isfinite(a_volume).all(axis=1)
        & np.isfinite(b_volume).all(axis=1)
        & (a_price > 0).all(axis=1)
        & (b_price > 0).all(axis=1)
        & (ask_depth > EPS)
        & (bid_depth > EPS)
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
    relative_spread = np.full(N_GRID_POINTS, np.nan)
    relative_spread[quote_valid] = (a1[quote_valid] - b1[quote_valid]) / mid[quote_valid]
    top1_depth_share = np.full(N_GRID_POINTS, np.nan)
    top1_depth_share[book_depth_valid] = (
        bbo_depth[book_depth_valid] / total_depth[book_depth_valid]
    )

    bid_distance = np.full_like(b_price, np.nan)
    ask_distance = np.full_like(a_price, np.nan)
    np.divide(
        b_price[:, [0]] - b_price,
        mid[:, None],
        out=bid_distance,
        where=(mid > EPS)[:, None],
    )
    np.divide(
        a_price - a_price[:, [0]],
        mid[:, None],
        out=ask_distance,
        where=(mid > EPS)[:, None],
    )
    bid_slope = np.full(N_GRID_POINTS, np.nan)
    ask_slope = np.full(N_GRID_POINTS, np.nan)
    np.divide(
        (b_volume * bid_distance).sum(axis=1),
        bid_depth,
        out=bid_slope,
        where=bid_depth > EPS,
    )
    np.divide(
        (a_volume * ask_distance).sum(axis=1),
        ask_depth,
        out=ask_slope,
        where=ask_depth > EPS,
    )
    depth_slope_asym = np.where(book_shape_valid, bid_slope - ask_slope, np.nan)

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
        microprice[microprice_valid] / mid[microprice_valid] - 1.0
    )

    churn = np.full(N_GRID_POINTS - 1, np.nan)
    paired_book = book_depth_valid[1:] & book_depth_valid[:-1]
    current_depth = total_depth[1:]
    previous_depth = total_depth[:-1]
    depth_average = (current_depth + previous_depth) / 2.0
    quantity_change = (
        np.abs(a_volume[1:] - a_volume[:-1]).sum(axis=1)
        + np.abs(b_volume[1:] - b_volume[:-1]).sum(axis=1)
    )
    churn[paired_book] = quantity_change[paired_book] / depth_average[paired_book]

    # Raw flow is assigned once to its next observable grid endpoint. Missing
    # snapshots remain zeros rather than carrying the prior trade forward.
    raw_volume = pd.to_numeric(raw["last_volume"], errors="coerce").fillna(0.0).to_numpy(float)
    raw_amount = pd.to_numeric(raw["last_amount"], errors="coerce").fillna(0.0).to_numpy(float)
    raw_volume = np.maximum(raw_volume, 0.0)
    raw_amount = np.maximum(raw_amount, 0.0)
    signs, _ = _infer_trade_signs(raw, raw_volume, raw_amount)
    signed_volume = raw_volume * signs
    signed_amount = raw_amount * signs
    flow_volume = np.zeros(N_GRID_POINTS, dtype=float)
    np.add.at(flow_volume, raw["grid_slot"].to_numpy(dtype=int), signed_volume)

    total_trade_volume = float(raw_volume.sum())
    classified_volume = float(np.abs(signed_volume).sum())
    classified_amount = float(np.abs(signed_amount).sum())
    out = _empty_fields(symbol)
    out.update(
        {
            "ob_bbo_imb_tw": _mean(bbo_imb),
            "ob_book5_imb_tw": _mean(book5_imb),
            "ob_book5_imb_last": _last_valid(book5_imb),
            "ob_book5_imb_chg": _last_valid(book5_imb) - _first_valid(book5_imb),
            "ob_book5_imb_std": _std(book5_imb),
            "ob_rel_spread_tw": _mean(relative_spread),
            "ob_rel_spread_p90": _percentile(relative_spread, 90.0),
            "ob_top1_depth_share_tw": _mean(top1_depth_share),
            "ob_depth_slope_asym_tw": _mean(depth_slope_asym),
            "ob_microprice_dev_last": _last_valid(microprice_dev),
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
            "ob_flow_impact_corr": _safe_corr(
                flow_volume[1:],
                np.log(
                    np.divide(
                        mid[1:],
                        mid[:-1],
                        out=np.full(N_GRID_POINTS - 1, np.nan),
                        where=quote_valid[1:] & quote_valid[:-1],
                    )
                ),
            ),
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
            "tick_window": f"{SESSION_START}-{SESSION_END}",
            "grid_seconds": GRID_SECONDS,
            "state_fill": "forward",
            "flow_fill": "zero",
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute morning tick order-book fields")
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
