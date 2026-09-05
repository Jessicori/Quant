#!/usr/bin/env python3
"""Compute unadjusted full-session daily fields from 5-minute bars.

Input:
    data/raw_data/5m/fea/sz_daily_{YYYYMMDD}.fea    (full session 09:35-15:00)

Output:
    data/fields/5m/daily_v1/daily/{YYYYMMDD}.fea

Date semantics: file date T is the source trading day. Fields for T are computed
from T-day raw 5m bars only. No T-1->execution-day shift happens here; that
alignment belongs to factor_library availability=daily.

26 columns on one 48-bar pass: 12 path fields plus 14 d2_* fields.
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
    AM_INDEX,
    BAR_COLUMNS,
    BATCH_NAME,
    CLOCK_INDEX,
    CLOSE30_INDEX,
    CLOSE_1130,
    CLOSE_1430,
    CLOSE_1500,
    CORR_MIN_PAIRS,
    DAILY_DIR,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    FIVE_MIN_ROOT,
    META_DIR,
    MOMENT_MIN,
    OPEN_1305,
    PM_INDEX,
    REALIZED_VOL_MIN,
    SESSION_CLOCKS,
    TAIL_K,
)


DATE_IN_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")
N_BARS = len(SESSION_CLOCKS)
N_AM = len(AM_INDEX)
N_PM = len(PM_INDEX)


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


def _safe_div(left: pd.Series, right: pd.Series) -> pd.Series:
    return left / right.replace(0, np.nan)


def _safe_div_arr(left: np.ndarray | pd.Series, right: np.ndarray | pd.Series) -> np.ndarray:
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


def _first_argmin(values: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(values), values, np.inf)
    index = filled.argmin(axis=1).astype(float)
    return np.where(np.isfinite(values).any(axis=1), index / float(N_BARS - 1), np.nan)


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
    open_1305 = open_px[CLOCK_INDEX[OPEN_1305]]
    close_1430 = close_px[CLOCK_INDEX[CLOSE_1430]]
    close_1500 = close_px[CLOCK_INDEX[CLOSE_1500]]
    last_close = close_1500.copy()
    missing_close = last_close.isna()
    if missing_close.any():
        last_close.loc[missing_close] = close_px.loc[missing_close].apply(
            lambda row: row.dropna().iloc[-1] if row.notna().any() else np.nan,
            axis=1,
        )

    d_volume = volume.sum(axis=1)
    am_volume = volume[AM_INDEX].sum(axis=1)
    close30_volume = volume[CLOSE30_INDEX].sum(axis=1)

    am_high = high_px[AM_INDEX].max(axis=1, skipna=True)
    am_low = low_px[AM_INDEX].min(axis=1, skipna=True)
    pm_high = high_px[PM_INDEX].max(axis=1, skipna=True)
    pm_low = low_px[PM_INDEX].min(axis=1, skipna=True)
    am_range = am_high - am_low
    pm_range = pm_high - pm_low

    am_ret = _safe_div(close_1130, first_open) - 1.0
    d_pm_ret = _safe_div(last_close, open_1305) - 1.0
    d_ret_close30 = _safe_div(last_close, close_1430) - 1.0
    d_am_pm_ret_diff = am_ret - d_pm_ret

    d_vol_close30_share = _safe_div(close30_volume, d_volume)
    d_vol_am_share = _safe_div(am_volume, d_volume)
    d_range_am_pm_ratio = _safe_div(am_range, pm_range.replace(0, np.nan))

    close_arr = close_px.to_numpy(dtype=float)
    open_arr = open_px.to_numpy(dtype=float)
    volume_arr = volume.to_numpy(dtype=float)
    amount_arr = amount.to_numpy(dtype=float)
    bar_ret = np.full_like(close_arr, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        bar_ret[:, 0] = close_arr[:, 0] / open_arr[:, 0] - 1.0
        bar_ret[:, 1:] = close_arr[:, 1:] / close_arr[:, :-1] - 1.0
    dvol = np.full_like(volume_arr, np.nan)
    dvol[:, 1:] = volume_arr[:, 1:] - volume_arr[:, :-1]

    am_ret_arr = bar_ret[:, AM_INDEX]
    pm_ret_arr = bar_ret[:, PM_INDEX]
    d_realized_vol = pd.Series(_row_std(bar_ret) * np.sqrt(N_BARS), index=open_px.index)
    rv_am = pd.Series(_row_std(am_ret_arr) * np.sqrt(N_AM), index=open_px.index)
    rv_pm = pd.Series(_row_std(pm_ret_arr) * np.sqrt(N_PM), index=open_px.index)
    d_rv_am_pm_ratio = _safe_div(rv_am, rv_pm)
    d_corr_pv = pd.Series(_row_corr(bar_ret[:, 1:], dvol[:, 1:]), index=open_px.index)

    high_arr = high_px.to_numpy(dtype=float)
    low_arr = low_px.to_numpy(dtype=float)
    d_high_time = pd.Series(_first_argmax(high_arr), index=open_px.index)
    d_low_time = pd.Series(_first_argmin(low_arr), index=open_px.index)
    d_vol_peak_time = pd.Series(_first_argmax(volume_arr), index=open_px.index)

    ret_mask = np.isfinite(bar_ret)
    up = ret_mask & (bar_ret > 0.0)
    down = ret_mask & (bar_ret < 0.0)

    total_vol = volume_arr.sum(axis=1)
    total_amt = amount_arr.sum(axis=1)
    up_vol = np.where(up, volume_arr, 0.0).sum(axis=1)
    down_vol = np.where(down, volume_arr, 0.0).sum(axis=1)
    up_amt = np.where(up, amount_arr, 0.0).sum(axis=1)

    d2_vol_up_ratio = _safe_div_arr(up_vol, total_vol)
    d2_amt_up_ratio = _safe_div_arr(up_amt, total_amt)
    d2_vol_imbalance = _safe_div_arr(up_vol - down_vol, total_vol)

    with np.errstate(all="ignore"):
        up_only = np.where(up, bar_ret, np.nan)
        has_up = up.any(axis=1)
        d2_max_up_bar_ret = np.full(bar_ret.shape[0], np.nan)
        if has_up.any():
            d2_max_up_bar_ret[has_up] = np.nanmax(up_only[has_up], axis=1)
        has_ret = ret_mask.any(axis=1)
        d2_min_bar_ret = np.full(bar_ret.shape[0], np.nan)
        if has_ret.any():
            d2_min_bar_ret[has_ret] = np.nanmin(
                np.where(ret_mask, bar_ret, np.nan)[has_ret], axis=1
            )

    d2_median_abs_bar_ret = _row_median_abs(bar_ret)
    d2_tail_abs_bar_ret = _row_tail_mean_abs(bar_ret, TAIL_K)
    q75 = _row_quantile(bar_ret, 0.75)
    q25 = _row_quantile(bar_ret, 0.25)
    d2_bar_ret_iqr = q75 - q25

    skew, kurt = _row_moment_stats(bar_ret)
    n_valid = ret_mask.sum(axis=1).astype(float)
    n_up = up.sum(axis=1).astype(float)
    d2_bar_up_share = _safe_div_arr(n_up, n_valid)

    pos = np.where(up, bar_ret, 0.0).sum(axis=1)
    abs_sum = np.where(ret_mask, np.abs(bar_ret), 0.0).sum(axis=1)
    d2_pos_ret_mass = _safe_div_arr(pos, abs_sum)

    med_abs = d2_median_abs_bar_ret[:, None]
    large = ret_mask & np.isfinite(med_abs) & (np.abs(bar_ret) >= med_abs)
    large_vol = np.where(large, volume_arr, 0.0).sum(axis=1)
    d2_large_move_vol_share = _safe_div_arr(large_vol, total_vol)

    d2_ret_autocorr1 = _row_corr(bar_ret[:, :-1], bar_ret[:, 1:])

    out = pd.DataFrame({"code": codes})
    out["d_high_time"] = d_high_time.to_numpy()
    out["d_low_time"] = d_low_time.to_numpy()
    out["d_vol_peak_time"] = d_vol_peak_time.to_numpy()
    out["d_ret_close30"] = d_ret_close30.to_numpy()
    out["d_pm_ret"] = d_pm_ret.to_numpy()
    out["d_am_pm_ret_diff"] = d_am_pm_ret_diff.to_numpy()
    out["d_vol_close30_share"] = d_vol_close30_share.to_numpy()
    out["d_vol_am_share"] = d_vol_am_share.to_numpy()
    out["d_range_am_pm_ratio"] = d_range_am_pm_ratio.to_numpy()
    out["d_realized_vol"] = d_realized_vol.to_numpy()
    out["d_rv_am_pm_ratio"] = d_rv_am_pm_ratio.to_numpy()
    out["d_corr_pv"] = d_corr_pv.to_numpy()
    out["d2_vol_up_ratio"] = d2_vol_up_ratio
    out["d2_amt_up_ratio"] = d2_amt_up_ratio
    out["d2_vol_imbalance"] = d2_vol_imbalance
    out["d2_large_move_vol_share"] = d2_large_move_vol_share
    out["d2_max_up_bar_ret"] = d2_max_up_bar_ret
    out["d2_min_bar_ret"] = d2_min_bar_ret
    out["d2_median_abs_bar_ret"] = d2_median_abs_bar_ret
    out["d2_tail_abs_bar_ret"] = d2_tail_abs_bar_ret
    out["d2_bar_ret_iqr"] = d2_bar_ret_iqr
    out["d2_ret_skew_intra"] = skew
    out["d2_ret_kurt_intra"] = kurt
    out["d2_bar_up_share"] = d2_bar_up_share
    out["d2_pos_ret_mass"] = d2_pos_ret_mass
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
    """Daily fields require the full-session panel; morning provisional is not enough."""
    daily = five_min_root / f"sz_daily_{day}.fea"
    return daily if daily.is_file() else None


def update_feature_metadata(
    *,
    meta_dir: Path,
    start: str,
    end: str,
    n_stocks: int | None,
    n_days: int,
    five_min_root: Path,
) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "feature_list.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if n_stocks is None:
        n_stocks = int(payload.get("n_stocks") or 0)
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
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute unadjusted daily 5m fields")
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
        bars = load_session_bars(bar_path)
        fields = compute_fields(bars)
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        if written == 1 or written % 50 == 0 or day == target_days[-1]:
            print(f"[write] {day} rows={len(fields)} -> {output_path}")

    n_stocks = max(stock_counts) if stock_counts else None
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
