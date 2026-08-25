#!/usr/bin/env python3
"""Compute unadjusted 5m_daily_v2 fields from full-session 5-minute bars.

Input:
    data/raw_data/5m/fea/sz_daily_{YYYYMMDD}.fea

Output:
    data/fields/5m_daily_v2/daily/{YYYYMMDD}.fea

Date semantics: file date T is the source trading day (no execution-day shift).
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
    CORR_MIN_PAIRS,
    DAILY_DIR,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    FIVE_MIN_ROOT,
    META_DIR,
    MOMENT_MIN,
    SESSION_CLOCKS,
    TAIL_K,
)


DATE_IN_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")
N_BARS = len(SESSION_CLOCKS)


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


def load_session_bars(path: Path) -> pd.DataFrame:
    frame = _read_fea(path)
    missing = set(BAR_COLUMNS) - set(frame.columns)
    if missing or "created_at" not in frame.columns:
        raise ValueError(
            f"{path} missing columns: {sorted(missing | {'created_at'} - set(frame.columns))}"
        )
    out = frame[list(BAR_COLUMNS) + ["created_at"]].copy()
    out["code"] = out["code"].map(normalize_code)
    for column in BAR_COLUMNS[1:]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    created = pd.to_datetime(out["created_at"], utc=True).dt.tz_convert("Asia/Shanghai")
    out["clock"] = created.dt.strftime("%H:%M")
    out = out[out["clock"].isin(CLOCK_INDEX)]
    out = out.dropna(subset=["code", "open", "high", "low", "close"])
    out["bar_index"] = out["clock"].map(CLOCK_INDEX).astype(int)
    return out.sort_values(["code", "bar_index"]).drop_duplicates(
        ["code", "bar_index"], keep="last"
    )


def _pivot(bars: pd.DataFrame, column: str) -> pd.DataFrame:
    table = bars.pivot(index="code", columns="bar_index", values=column)
    return table.reindex(columns=range(N_BARS))


def _safe_div(left: np.ndarray | pd.Series, right: np.ndarray | pd.Series) -> np.ndarray:
    left_arr = np.asarray(left, dtype=float)
    right_arr = np.asarray(right, dtype=float)
    out = np.full(left_arr.shape, np.nan, dtype=float)
    mask = np.isfinite(left_arr) & np.isfinite(right_arr) & (np.abs(right_arr) > EPS)
    out[mask] = left_arr[mask] / right_arr[mask]
    return out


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
    return np.where(counts >= CORR_MIN_PAIRS, result, np.nan)


def _row_moment_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (skew, excess kurtosis) with NaN when sample is too small."""
    mask = np.isfinite(values)
    counts = mask.sum(axis=1).astype(float)
    filled = np.where(mask, values, 0.0)
    mean = filled.sum(axis=1) / np.maximum(counts, 1.0)
    centered = np.where(mask, values - mean[:, None], 0.0)
    m2 = (centered ** 2).sum(axis=1) / np.maximum(counts, 1.0)
    m3 = (centered ** 3).sum(axis=1) / np.maximum(counts, 1.0)
    m4 = (centered ** 4).sum(axis=1) / np.maximum(counts, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        skew = np.where(m2 > EPS, m3 / np.power(m2, 1.5), np.nan)
        kurt = np.where(m2 > EPS, m4 / np.power(m2, 2.0) - 3.0, np.nan)
    ok = counts >= MOMENT_MIN
    return np.where(ok, skew, np.nan), np.where(ok, kurt, np.nan)


def _row_quantile(values: np.ndarray, q: float) -> np.ndarray:
    out = np.full(values.shape[0], np.nan, dtype=float)
    for i in range(values.shape[0]):
        row = values[i]
        finite = row[np.isfinite(row)]
        if finite.size == 0:
            continue
        out[i] = float(np.quantile(finite, q))
    return out


def _row_median_abs(values: np.ndarray) -> np.ndarray:
    return _row_quantile(np.abs(values), 0.5)


def _row_tail_mean_abs(values: np.ndarray, k: int) -> np.ndarray:
    out = np.full(values.shape[0], np.nan, dtype=float)
    for i in range(values.shape[0]):
        finite = np.abs(values[i][np.isfinite(values[i])])
        if finite.size == 0:
            continue
        take = min(k, finite.size)
        out[i] = float(np.sort(finite)[-take:].mean())
    return out


def compute_fields(bars: pd.DataFrame) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=["code"] + FEATURE_NAMES)

    open_px = _pivot(bars, "open")
    close_px = _pivot(bars, "close")
    volume = _pivot(bars, "volume").fillna(0.0)
    amount = _pivot(bars, "amount").fillna(0.0)
    codes = open_px.index.to_numpy()

    close_arr = close_px.to_numpy(dtype=float)
    open_arr = open_px.to_numpy(dtype=float)
    volume_arr = volume.to_numpy(dtype=float)
    amount_arr = amount.to_numpy(dtype=float)

    bar_ret = np.full_like(close_arr, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        bar_ret[:, 0] = close_arr[:, 0] / open_arr[:, 0] - 1.0
        bar_ret[:, 1:] = close_arr[:, 1:] / close_arr[:, :-1] - 1.0

    ret_mask = np.isfinite(bar_ret)
    up = ret_mask & (bar_ret > 0.0)
    down = ret_mask & (bar_ret < 0.0)
    abs_ret = np.where(ret_mask, np.abs(bar_ret), np.nan)

    total_vol = volume_arr.sum(axis=1)
    total_amt = amount_arr.sum(axis=1)
    up_vol = np.where(up, volume_arr, 0.0).sum(axis=1)
    down_vol = np.where(down, volume_arr, 0.0).sum(axis=1)
    up_amt = np.where(up, amount_arr, 0.0).sum(axis=1)

    d2_vol_up_ratio = _safe_div(up_vol, total_vol)
    d2_amt_up_ratio = _safe_div(up_amt, total_amt)
    d2_vol_imbalance = _safe_div(up_vol - down_vol, total_vol)

    with np.errstate(all="ignore"):
        d2_max_abs_bar_ret = np.nanmax(abs_ret, axis=1)
        up_only = np.where(up, bar_ret, np.nan)
        d2_max_up_bar_ret = np.nanmax(up_only, axis=1)
        d2_max_up_bar_ret = np.where(up.any(axis=1), d2_max_up_bar_ret, np.nan)
        d2_min_bar_ret = np.nanmin(np.where(ret_mask, bar_ret, np.nan), axis=1)

    shock_idx = np.nanargmax(np.where(ret_mask, abs_ret, -np.inf), axis=1)
    row_ids = np.arange(bar_ret.shape[0])
    d2_signed_shock = bar_ret[row_ids, shock_idx]
    d2_signed_shock = np.where(ret_mask.any(axis=1), d2_signed_shock, np.nan)

    d2_median_abs_bar_ret = _row_median_abs(bar_ret)
    d2_tail_abs_bar_ret = _row_tail_mean_abs(bar_ret, TAIL_K)
    q75 = _row_quantile(bar_ret, 0.75)
    q25 = _row_quantile(bar_ret, 0.25)
    d2_bar_ret_iqr = q75 - q25

    skew, kurt = _row_moment_stats(bar_ret)
    n_valid = ret_mask.sum(axis=1).astype(float)
    n_up = up.sum(axis=1).astype(float)
    d2_bar_up_share = _safe_div(n_up, n_valid)

    pos = np.where(up, bar_ret, 0.0).sum(axis=1)
    abs_sum = np.where(ret_mask, np.abs(bar_ret), 0.0).sum(axis=1)
    d2_pos_ret_mass = _safe_div(pos, abs_sum)

    med_abs = d2_median_abs_bar_ret[:, None]
    large = ret_mask & np.isfinite(med_abs) & (np.abs(bar_ret) >= med_abs)
    large_vol = np.where(large, volume_arr, 0.0).sum(axis=1)
    d2_large_move_vol_share = _safe_div(large_vol, total_vol)

    d2_ret_autocorr1 = _row_corr(bar_ret[:, :-1], bar_ret[:, 1:])

    out = pd.DataFrame({"code": codes})
    out["d2_vol_up_ratio"] = d2_vol_up_ratio
    out["d2_amt_up_ratio"] = d2_amt_up_ratio
    out["d2_vol_imbalance"] = d2_vol_imbalance
    out["d2_max_abs_bar_ret"] = d2_max_abs_bar_ret
    out["d2_max_up_bar_ret"] = d2_max_up_bar_ret
    out["d2_min_bar_ret"] = d2_min_bar_ret
    out["d2_signed_shock"] = d2_signed_shock
    out["d2_median_abs_bar_ret"] = d2_median_abs_bar_ret
    out["d2_tail_abs_bar_ret"] = d2_tail_abs_bar_ret
    out["d2_bar_ret_iqr"] = d2_bar_ret_iqr
    out["d2_ret_skew_intra"] = skew
    out["d2_ret_kurt_intra"] = kurt
    out["d2_bar_up_share"] = d2_bar_up_share
    out["d2_pos_ret_mass"] = d2_pos_ret_mass
    out["d2_large_move_vol_share"] = d2_large_move_vol_share
    out["d2_ret_autocorr1"] = d2_ret_autocorr1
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
    return daily if daily.is_file() else None


def update_feature_metadata(
    *,
    meta_dir: Path,
    start: str,
    end: str,
    n_stocks: int,
    n_days: int,
    five_min_root: Path,
) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "feature_list.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    payload.update(
        {
            "batch": BATCH_NAME,
            "availability": "daily",
            "adjustment": "none",
            "source_5m": str(five_min_root),
            "feature_names": FEATURE_NAMES,
            "start": start,
            "end": end,
            "n_stocks": n_stocks,
            "n_days": n_days,
            "lookback_days": {"maximum": 0},
            "bar_window": "09:35-15:00",
            "n_bars": N_BARS,
            "date_semantics": "source_day",
            "inspired_by": "bs5m_v2",
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute unadjusted 5m_daily_v2 fields")
    parser.add_argument("--five-min-root", default=FIVE_MIN_ROOT)
    parser.add_argument("--output-root", default=DAILY_DIR)
    dates = parser.add_mutually_exclusive_group(required=False)
    dates.add_argument("--date", help="single day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    five_min_root = Path(args.five_min_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    bar_days = sorted(list_dated_files(five_min_root, "sz_daily_"))
    if not bar_days:
        raise FileNotFoundError(f"no 5m daily panels under {five_min_root}")

    if args.date:
        start = end = parse_yyyymmdd(args.date)
    else:
        start = parse_yyyymmdd(args.start)
        end = parse_yyyymmdd(args.end) if args.end else bar_days[-1]
    target_days = [day for day in bar_days if start <= day <= end]
    if not target_days:
        raise FileNotFoundError(f"no 5m daily days in [{start}, {end}]")

    written = 0
    stock_counts: list[int] = []
    skipped = 0
    for day in target_days:
        output_path = output_root / f"{day}.fea"
        if output_path.exists() and not args.overwrite:
            if args.skip_existing:
                skipped += 1
                continue
            raise FileExistsError(
                f"{output_path} already exists; use --overwrite or --skip-existing"
            )

        bar_path = resolve_bar_path(five_min_root, day)
        if bar_path is None:
            print(f"[skip] {day} missing 5m daily panel")
            continue
        fields = compute_fields(load_session_bars(bar_path))
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        if written == 1 or written % 50 == 0 or day == target_days[-1]:
            print(f"[write] {day} rows={len(fields)} -> {output_path}")

    n_stocks = max(stock_counts) if stock_counts else 0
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
        n_stocks=n_stocks,
        n_days=len(output_days),
        five_min_root=five_min_root,
    )
    print(
        f"[done] batch={BATCH_NAME} written={written} skipped={skipped} "
        f"stocks={n_stocks} features={len(FEATURE_NAMES)} output={output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
