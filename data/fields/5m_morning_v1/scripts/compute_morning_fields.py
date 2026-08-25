#!/usr/bin/env python3
"""Compute unadjusted morning fields from 5-minute bars.

Input:
    data/raw_data/5m/fea/sz_morning_{YYYYMMDD}.fea  (preferred when present)
    data/raw_data/5m/fea/sz_daily_{YYYYMMDD}.fea    (slice 09:35-11:30)
    data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea    (previous close, unadjusted)

Output:
    data/fields/5m_morning_v1/morning/{YYYYMMDD}.fea
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from field_defs import (  # noqa: E402
    BAR_COLUMNS,
    BATCH_NAME,
    CLOCK_INDEX,
    CLOSE_10,
    CLOSE_11,
    CLOSE_1130,
    CORR_MIN_PAIRS,
    DAILY_1D_ROOT,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    FIELD_ROOT,
    FIVE_MIN_ROOT,
    GAP_FILL_MIN_REL,
    META_DIR,
    MORNING_CLOCKS,
    MORNING_DIR,
    OPEN30_CLOCKS,
    REALIZED_VOL_MIN,
)


DATE_IN_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")
N_BARS = len(MORNING_CLOCKS)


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


def _read_fea(path: Path) -> pd.DataFrame:
    frame = pd.read_feather(path)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "symbol" in frame.columns and "code" not in frame.columns:
        frame = frame.rename(columns={"symbol": "code"})
    return frame


def list_dated_files(root: Path, prefix: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(root.glob(f"{prefix}*.fea")):
        day = _date_from_path(path)
        if day is not None:
            result[day] = path
    return result


def previous_trading_day(day: str, calendar: list[str]) -> str | None:
    try:
        index = calendar.index(day)
    except ValueError:
        earlier = [item for item in calendar if item < day]
        return earlier[-1] if earlier else None
    return calendar[index - 1] if index > 0 else None


def load_prev_close(path: Path) -> pd.Series:
    frame = _read_fea(path)
    if "code" not in frame.columns or "close" not in frame.columns:
        raise ValueError(f"{path} missing code/close")
    out = frame[["code", "close"]].copy()
    out["code"] = out["code"].map(normalize_code)
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["code", "close"]).drop_duplicates("code", keep="last")
    return out.set_index("code")["close"]


def load_morning_bars(path: Path) -> pd.DataFrame:
    frame = _read_fea(path)
    missing = set(BAR_COLUMNS) - set(frame.columns)
    if missing or "created_at" not in frame.columns:
        raise ValueError(f"{path} missing columns: {sorted(missing | {'created_at'} - set(frame.columns))}")
    out = frame[list(BAR_COLUMNS) + ["created_at"]].copy()
    out["code"] = out["code"].map(normalize_code)
    for column in BAR_COLUMNS[1:]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    created = pd.to_datetime(out["created_at"], utc=True).dt.tz_convert("Asia/Shanghai")
    out["clock"] = created.dt.strftime("%H:%M")
    out = out[out["clock"].isin(CLOCK_INDEX)]
    out = out.dropna(subset=["code", "open", "high", "low", "close"])
    out["bar_index"] = out["clock"].map(CLOCK_INDEX).astype(int)
    return out.sort_values(["code", "bar_index"]).drop_duplicates(["code", "bar_index"], keep="last")


def _pivot(bars: pd.DataFrame, column: str) -> pd.DataFrame:
    table = bars.pivot(index="code", columns="bar_index", values=column)
    return table.reindex(columns=range(N_BARS))


def _safe_div(left: pd.Series, right: pd.Series) -> pd.Series:
    return left / right.replace(0, np.nan)


def _row_corr(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    mask = np.isfinite(left) & np.isfinite(right)
    counts = mask.sum(axis=1)
    left_z = np.where(mask, left, 0.0)
    right_z = np.where(mask, right, 0.0)
    mean_left = left_z.sum(axis=1) / np.maximum(counts, 1)
    mean_right = right_z.sum(axis=1) / np.maximum(counts, 1)
    left_c = np.where(mask, left - mean_left[:, None], 0.0)
    right_c = np.where(mask, right - mean_right[:, None], 0.0)
    denom = np.sqrt((left_c ** 2).sum(axis=1) * (right_c ** 2).sum(axis=1))
    result = (left_c * right_c).sum(axis=1) / np.where(denom <= EPS, np.nan, denom)
    result = np.where(counts >= CORR_MIN_PAIRS, result, np.nan)
    return result


def _row_std(values: np.ndarray) -> np.ndarray:
    mask = np.isfinite(values)
    counts = mask.sum(axis=1)
    filled = np.where(mask, values, 0.0)
    mean = filled.sum(axis=1) / np.maximum(counts, 1)
    var = np.where(mask, (values - mean[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(
        counts - 1, 1
    )
    result = np.sqrt(var)
    return np.where(counts >= REALIZED_VOL_MIN, result, np.nan)


def _first_argmax(values: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(values), values, -np.inf)
    index = filled.argmax(axis=1).astype(float)
    return np.where(np.isfinite(values).any(axis=1), index / float(N_BARS - 1), np.nan)


def compute_fields(bars: pd.DataFrame, prev_close: pd.Series) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=["code"] + FEATURE_NAMES)

    open_px = _pivot(bars, "open")
    high_px = _pivot(bars, "high")
    low_px = _pivot(bars, "low")
    close_px = _pivot(bars, "close")
    volume = _pivot(bars, "volume").fillna(0.0)
    amount = _pivot(bars, "amount").fillna(0.0)
    codes = open_px.index.to_numpy()

    first_open = open_px[0].copy()
    missing_open = first_open.isna()
    if missing_open.any():
        first_open.loc[missing_open] = open_px.loc[missing_open].apply(
            lambda row: row.dropna().iloc[0] if row.notna().any() else np.nan,
            axis=1,
        )
    close_1130 = close_px[CLOCK_INDEX[CLOSE_1130]]
    last_close = close_1130.copy()
    missing_close = last_close.isna()
    if missing_close.any():
        last_close.loc[missing_close] = close_px.loc[missing_close].apply(
            lambda row: row.dropna().iloc[-1] if row.notna().any() else np.nan,
            axis=1,
        )
    m_high = high_px.max(axis=1, skipna=True)
    m_low = low_px.min(axis=1, skipna=True)
    m_volume = volume.sum(axis=1)
    m_amount = amount.sum(axis=1)
    close_10 = close_px[CLOCK_INDEX[CLOSE_10]]
    close_11 = close_px[CLOCK_INDEX[CLOSE_11]]

    candle_range = m_high - m_low
    m_kmid = _safe_div(last_close - first_open, first_open)
    m_klen = _safe_div(candle_range, first_open)
    m_kup = _safe_div(m_high - np.maximum(first_open, last_close), first_open)
    m_klow = _safe_div(np.minimum(first_open, last_close) - m_low, first_open)
    m_ksft2 = _safe_div(2 * last_close - m_high - m_low, candle_range.replace(0, np.nan))

    prev = prev_close.reindex(open_px.index)
    m_gap_open = _safe_div(first_open, prev) - 1.0
    rel_gap = (first_open - prev).abs() / prev.abs().replace(0, np.nan)
    m_gap_fill = _safe_div(first_open - last_close, first_open - prev)
    m_gap_fill = m_gap_fill.where(rel_gap >= GAP_FILL_MIN_REL)
    m_overnight_vs_am = m_gap_open - m_kmid

    m_ret_open30 = _safe_div(close_10, first_open) - 1.0
    m_ret_close30 = _safe_div(last_close, close_11) - 1.0
    rest_ret = _safe_div(last_close, close_10) - 1.0
    m_open30_vs_rest = m_ret_open30 - rest_ret

    vwap = _safe_div(m_amount, m_volume)
    m_vwap_dev = _safe_div(last_close, vwap) - 1.0
    open30_index = [CLOCK_INDEX[clock] for clock in sorted(OPEN30_CLOCKS)]
    m_vol_open30_share = _safe_div(volume[open30_index].sum(axis=1), m_volume)

    close_arr = close_px.to_numpy(dtype=float)
    open_arr = open_px.to_numpy(dtype=float)
    volume_arr = volume.to_numpy(dtype=float)
    bar_ret = np.full_like(close_arr, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        bar_ret[:, 0] = close_arr[:, 0] / open_arr[:, 0] - 1.0
        bar_ret[:, 1:] = close_arr[:, 1:] / close_arr[:, :-1] - 1.0
    dvol = np.full_like(volume_arr, np.nan)
    dvol[:, 1:] = volume_arr[:, 1:] - volume_arr[:, :-1]

    m_realized_vol = pd.Series(_row_std(bar_ret) * np.sqrt(N_BARS), index=open_px.index)
    m_corr_pv = pd.Series(_row_corr(bar_ret[:, 1:], dvol[:, 1:]), index=open_px.index)
    m_high_time = pd.Series(_first_argmax(high_px.to_numpy(dtype=float)), index=open_px.index)

    out = pd.DataFrame({"code": codes})
    out["m_kmid"] = m_kmid.to_numpy()
    out["m_klen"] = m_klen.to_numpy()
    out["m_kup"] = m_kup.to_numpy()
    out["m_klow"] = m_klow.to_numpy()
    out["m_ksft2"] = m_ksft2.to_numpy()
    out["m_gap_open"] = m_gap_open.to_numpy()
    out["m_gap_fill"] = m_gap_fill.to_numpy()
    out["m_overnight_vs_am"] = m_overnight_vs_am.to_numpy()
    out["m_ret_open30"] = m_ret_open30.to_numpy()
    out["m_ret_close30"] = m_ret_close30.to_numpy()
    out["m_open30_vs_rest"] = m_open30_vs_rest.to_numpy()
    out["m_high_time"] = m_high_time.to_numpy()
    out["m_vwap_dev"] = m_vwap_dev.to_numpy()
    out["m_realized_vol"] = m_realized_vol.to_numpy()
    out["m_corr_pv"] = m_corr_pv.to_numpy()
    out["m_vol_open30_share"] = m_vol_open30_share.to_numpy()
    return out[["code"] + FEATURE_NAMES].sort_values("code").reset_index(drop=True)


def list_output_days(output_root: Path) -> list[str]:
    days: list[str] = []
    for path in sorted(output_root.glob("*.fea")):
        day = _date_from_path(path)
        if day is not None:
            days.append(day)
    return sorted(set(days))


def resolve_bar_path(five_min_root: Path, day: str) -> Path | None:
    daily = five_min_root / f"sz_daily_{day}.fea"
    if daily.is_file():
        return daily
    morning = five_min_root / f"sz_morning_{day}.fea"
    return morning if morning.is_file() else None


def update_feature_metadata(
    *,
    meta_dir: Path,
    start: str,
    end: str,
    n_stocks: int,
    n_days: int,
    five_min_root: Path,
    daily_1d_root: Path,
) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "feature_list.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    payload.update(
        {
            "batch": BATCH_NAME,
            "availability": "morning",
            "adjustment": "none",
            "source_5m": str(five_min_root),
            "source_1d": str(daily_1d_root),
            "feature_names": FEATURE_NAMES,
            "start": start,
            "end": end,
            "n_stocks": n_stocks,
            "n_days": n_days,
            "lookback_days": {"maximum": 1},
            "bar_window": "09:35-11:30",
            "n_bars": N_BARS,
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute unadjusted morning 5m fields")
    parser.add_argument("--five-min-root", default=FIVE_MIN_ROOT)
    parser.add_argument("--daily-1d-root", default=DAILY_1D_ROOT)
    parser.add_argument("--output-root", default=MORNING_DIR)
    dates = parser.add_mutually_exclusive_group(required=False)
    dates.add_argument("--date", help="single day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    five_min_root = Path(args.five_min_root)
    daily_1d_root = Path(args.daily_1d_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    bar_days = sorted(
        set(list_dated_files(five_min_root, "sz_daily_"))
        | set(list_dated_files(five_min_root, "sz_morning_"))
    )
    daily_days = sorted(list_dated_files(daily_1d_root, "sz_daily_"))
    if not bar_days:
        raise FileNotFoundError(f"no 5m panels under {five_min_root}")
    if not daily_days:
        raise FileNotFoundError(f"no 1d daily panels under {daily_1d_root}")

    if args.date:
        start = end = parse_yyyymmdd(args.date)
    else:
        start = parse_yyyymmdd(args.start)
        end = parse_yyyymmdd(args.end) if args.end else bar_days[-1]
    target_days = [day for day in bar_days if start <= day <= end]
    if not target_days:
        raise FileNotFoundError(f"no 5m days in [{start}, {end}]")

    written = 0
    stock_counts: list[int] = []
    skipped = 0
    for day in target_days:
        output_path = output_root / f"{day}.fea"
        if output_path.exists() and not args.overwrite:
            if args.skip_existing:
                skipped += 1
                continue
            raise FileExistsError(f"{output_path} already exists; use --overwrite or --skip-existing")

        bar_path = resolve_bar_path(five_min_root, day)
        if bar_path is None:
            print(f"[skip] {day} missing 5m panel")
            continue
        prev_day = previous_trading_day(day, daily_days)
        prev_close = (
            load_prev_close(daily_1d_root / f"sz_daily_{prev_day}.fea")
            if prev_day is not None
            else pd.Series(dtype=float)
        )
        bars = load_morning_bars(bar_path)
        fields = compute_fields(bars, prev_close)
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        if written == 1 or written % 50 == 0 or day == target_days[-1]:
            print(f"[write] {day} rows={len(fields)} -> {output_path}")

    n_stocks = max(stock_counts) if stock_counts else 0
    output_days = list_output_days(output_root)
    meta_start = pd.Timestamp(output_days[0]).strftime("%Y-%m-%d") if output_days else pd.Timestamp(start).strftime("%Y-%m-%d")
    meta_end = pd.Timestamp(output_days[-1]).strftime("%Y-%m-%d") if output_days else pd.Timestamp(end).strftime("%Y-%m-%d")
    update_feature_metadata(
        meta_dir=Path(META_DIR) if str(output_root) == MORNING_DIR else output_root.parent / "meta",
        start=meta_start,
        end=meta_end,
        n_stocks=n_stocks,
        n_days=len(output_days),
        five_min_root=five_min_root,
        daily_1d_root=daily_1d_root,
    )
    print(
        f"[done] batch={BATCH_NAME} written={written} skipped={skipped} "
        f"stocks={n_stocks} features={len(FEATURE_NAMES)} output={output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
