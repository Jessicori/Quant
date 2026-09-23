#!/usr/bin/env python3
"""Compute daily Shenwan-L1 industry fields mapped onto SZ stocks.

Input:
    data/raw_data/industry/fea/daily/{YYYYMMDD}.parquet
    data/raw_data/industry/fea/weight/{YYYYMMDD}.parquet
    data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea

Output:
    data/fields/industry/daily_v1/daily/{YYYYMMDD}.fea

Date semantics: file date T is the source trading day. No execution-day
shift happens here; factor_library availability=daily maps T to the next
trading day.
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
    AMT_RATIO_WINDOWS,
    BATCH_NAME,
    BROADCAST_NAMES,
    CORR_MIN_PAIRS,
    DAILY_DIR,
    DEFAULT_START,
    EPS,
    FEATURE_NAMES,
    FLOAT_CAP_UNIT,
    INDUSTRY_DAILY_COLS,
    INDUSTRY_ROOT,
    LOOKBACK_DAYS,
    MEAN_MIN,
    META_DIR,
    MOMENTUM_WINDOWS,
    ONE_D_ROOT,
    RET_STD_WINDOWS,
    RS_MIN_INDUSTRIES,
    STD_MIN,
    WEIGHT_COLS,
    WEIGHT_SCALE,
    ZSCORE_MIN_INDUSTRIES,
    is_sz_con_code,
    normalize_1d_code,
    to_field_code,
)


DATE_IN_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")


def parse_yyyymmdd(value: str) -> str:
    day = value.strip().replace("-", "")
    if len(day) != 8 or not day.isdigit():
        raise ValueError(f"invalid date: {value}")
    return day


def _as_str(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text


def _trade_date_tag(value) -> str:
    if hasattr(value, "strftime") and not isinstance(value, str):
        try:
            return value.strftime("%Y%m%d")
        except Exception:
            pass
    digits = "".join(ch for ch in _as_str(value) if ch.isdigit())
    return digits[:8]


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(num.shape, np.nan, dtype=float)
    ok = np.isfinite(num) & np.isfinite(den) & (den > EPS)
    out[ok] = num[ok] / den[ok]
    return out


def list_dated_parquets(folder: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    if not folder.is_dir():
        return result
    for path in sorted(folder.glob("*.parquet")):
        match = DATE_IN_NAME.search(path.stem)
        if match:
            result[match.group(1)] = path
    return result


def list_1d_days(one_d_root: Path) -> list[str]:
    days = []
    for path in sorted(one_d_root.glob("sz_daily_*.fea")):
        match = DATE_IN_NAME.search(path.stem)
        if match:
            days.append(match.group(1))
    return days


def list_output_days(output_root: Path) -> list[str]:
    days = []
    for path in sorted(output_root.glob("*.fea")):
        match = DATE_IN_NAME.search(path.stem)
        if match:
            days.append(match.group(1))
    return days


def lookback_start_day(all_days: list[str], first_target: str, lookback: int) -> str:
    if first_target not in all_days:
        return first_target
    idx = all_days.index(first_target)
    return all_days[max(0, idx - lookback)]


def load_industry_daily(daily_root: Path, start: str, end: str) -> pd.DataFrame:
    files = list_dated_parquets(daily_root)
    paths = [files[day] for day in files if start <= day <= end]
    if not paths:
        return pd.DataFrame(columns=list(INDUSTRY_DAILY_COLS))
    frames = [pd.read_parquet(path) for path in paths]
    panel = pd.concat(frames, ignore_index=True)
    return normalize_industry_daily(panel)


def normalize_industry_daily(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(INDUSTRY_DAILY_COLS))
    out = frame.copy()
    if "TRADE_DATE" not in out.columns and out.index.name:
        out = out.reset_index()
    out.columns = [str(col).strip() for col in out.columns]
    if "TRADE_DATE" in out.columns:
        out["TRADE_DATE"] = out["TRADE_DATE"].map(_trade_date_tag)
    if "INDEX_CODE" in out.columns:
        out["INDEX_CODE"] = out["INDEX_CODE"].map(_as_str)
    keep = [col for col in INDUSTRY_DAILY_COLS if col in out.columns]
    out = out[keep]
    for col in INDUSTRY_DAILY_COLS:
        if col not in out.columns:
            out[col] = np.nan if col not in {"TRADE_DATE", "INDEX_CODE"} else ""
    numeric = [col for col in INDUSTRY_DAILY_COLS if col not in {"TRADE_DATE", "INDEX_CODE"}]
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out[out["INDEX_CODE"] != ""]
    out = out.drop_duplicates(["TRADE_DATE", "INDEX_CODE"], keep="last")
    return out.sort_values(["TRADE_DATE", "INDEX_CODE"], kind="mergesort").reset_index(drop=True)


def load_weight(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=list(WEIGHT_COLS))
    frame = pd.read_parquet(path)
    return normalize_weight(frame)


def normalize_weight(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(WEIGHT_COLS))
    out = frame.copy()
    out.columns = [str(col).strip() for col in out.columns]
    for col in ("TRADE_DATE", "INDEX_CODE", "CON_CODE"):
        if col in out.columns:
            mapper = _trade_date_tag if col == "TRADE_DATE" else _as_str
            out[col] = out[col].map(mapper)
    if "WEIGHT" in out.columns:
        out["WEIGHT"] = pd.to_numeric(out["WEIGHT"], errors="coerce")
    keep = [col for col in WEIGHT_COLS if col in out.columns]
    out = out[keep]
    for col in WEIGHT_COLS:
        if col not in out.columns:
            out[col] = np.nan if col == "WEIGHT" else ""
    out = out[out["CON_CODE"] != ""]
    out = out[out["INDEX_CODE"] != ""]
    return out.reset_index(drop=True)


def pick_primary_industry(weight: pd.DataFrame) -> pd.DataFrame:
    """Keep SZ members; dual-industry → max WEIGHT, then max INDEX_CODE."""
    if weight is None or weight.empty:
        return pd.DataFrame(columns=["code", "INDEX_CODE", "WEIGHT"])
    work = weight.copy()
    work = work[work["CON_CODE"].map(is_sz_con_code)]
    work = work.dropna(subset=["WEIGHT"])
    if work.empty:
        return pd.DataFrame(columns=["code", "INDEX_CODE", "WEIGHT"])
    work = work.sort_values(["CON_CODE", "WEIGHT", "INDEX_CODE"], kind="mergesort")
    work = work.drop_duplicates("CON_CODE", keep="last")
    work["code"] = work["CON_CODE"].map(to_field_code)
    return work[["code", "INDEX_CODE", "WEIGHT"]].reset_index(drop=True)


def load_1d_universe(one_d_root: Path, day: str, symbols: set[str] | None = None) -> pd.DataFrame:
    path = one_d_root / f"sz_daily_{day}.fea"
    if not path.is_file():
        raise FileNotFoundError(f"missing 1d panel {path}")
    frame = pd.read_feather(path)
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    code_col = "code" if "code" in frame.columns else "symbol"
    amount_col = "amount" if "amount" in frame.columns else None
    out = pd.DataFrame(
        {
            "code": frame[code_col].map(normalize_1d_code),
            "amount": pd.to_numeric(frame[amount_col], errors="coerce")
            if amount_col
            else np.nan,
        }
    )
    out = out.dropna(subset=["code"]).drop_duplicates("code", keep="last")
    if symbols is not None:
        field_codes = {to_field_code(code) for code in symbols}
        out = out[out["code"].isin(field_codes)]
    return out.reset_index(drop=True)


def _pivot(panel: pd.DataFrame, column: str, dates: list[str], indices: list[str]) -> np.ndarray:
    table = panel.pivot(index="TRADE_DATE", columns="INDEX_CODE", values=column)
    table = table.reindex(index=dates, columns=indices)
    return table.to_numpy(dtype=float)


def _nd_return(close: np.ndarray, n: int) -> np.ndarray:
    """C_T / C_start - 1. Missing start day is skipped to the earliest finite close in-window."""
    n_days, n_ind = close.shape
    out = np.full((n_days, n_ind), np.nan, dtype=float)
    for t in range(n_days):
        end = close[t]
        ok_end = np.isfinite(end) & (end > EPS)
        start_idx = max(0, t - n)
        for j in range(n_ind):
            if not ok_end[j]:
                continue
            start_px = np.nan
            for s in range(start_idx, t):
                val = close[s, j]
                if np.isfinite(val) and val > EPS:
                    start_px = val
                    break
            if np.isfinite(start_px):
                out[t, j] = end[j] / start_px - 1.0
    return out


def _rolling_mean(values: np.ndarray, window: int, min_count: int) -> np.ndarray:
    frame = pd.DataFrame(values)
    rolled = frame.rolling(window, min_periods=min_count).mean()
    return rolled.to_numpy(dtype=float)


def _rolling_std(values: np.ndarray, window: int, min_count: int) -> np.ndarray:
    frame = pd.DataFrame(values)
    rolled = frame.rolling(window, min_periods=min_count).std(ddof=1)
    return rolled.to_numpy(dtype=float)


def _rolling_corr(left: np.ndarray, right: np.ndarray, window: int, min_pairs: int) -> np.ndarray:
    n_days, n_ind = left.shape
    out = np.full((n_days, n_ind), np.nan, dtype=float)
    for j in range(n_ind):
        a = left[:, j]
        b = right[:, j]
        for t in range(n_days):
            lo = max(0, t - window + 1)
            xa = a[lo : t + 1]
            yb = b[lo : t + 1]
            mask = np.isfinite(xa) & np.isfinite(yb)
            if int(mask.sum()) < min_pairs:
                continue
            xa = xa[mask]
            yb = yb[mask]
            xa = xa - xa.mean()
            yb = yb - yb.mean()
            denom = np.sqrt((xa ** 2).sum() * (yb ** 2).sum())
            if denom <= EPS:
                continue
            out[t, j] = float((xa * yb).sum() / denom)
    return out


def _cs_demean(values: np.ndarray, min_count: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    filled = np.where(finite, values, 0.0)
    means = filled.sum(axis=1) / np.maximum(counts, 1)
    demeaned = values - means[:, None]
    ok = counts >= min_count
    out[ok] = demeaned[ok]
    return out


def _cs_zscore(values: np.ndarray, min_count: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    filled = np.where(finite, values, 0.0)
    means = filled.sum(axis=1) / np.maximum(counts, 1)
    centered = np.where(finite, values - means[:, None], 0.0)
    var = (centered ** 2).sum(axis=1) / np.maximum(counts - 1, 1)
    std = np.sqrt(var)
    z = (values - means[:, None]) / np.where(std[:, None] > EPS, std[:, None], np.nan)
    ok = (counts >= min_count) & np.isfinite(std) & (std > EPS)
    out[ok] = z[ok]
    return out


def compute_industry_level(panel: pd.DataFrame) -> pd.DataFrame:
    """Industry-index fields, one row per (TRADE_DATE, INDEX_CODE). Includes AMOUNT."""
    if panel is None or panel.empty:
        cols = ["TRADE_DATE", "INDEX_CODE", "AMOUNT", *BROADCAST_NAMES]
        return pd.DataFrame(columns=cols)
    work = normalize_industry_daily(panel)
    dates = sorted(work["TRADE_DATE"].unique())
    indices = sorted(work["INDEX_CODE"].unique())
    open_px = _pivot(work, "OPEN", dates, indices)
    high = _pivot(work, "HIGH", dates, indices)
    low = _pivot(work, "LOW", dates, indices)
    close = _pivot(work, "CLOSE", dates, indices)
    pre_close = _pivot(work, "PRE_CLOSE", dates, indices)
    amount = _pivot(work, "AMOUNT", dates, indices)
    float_cap = _pivot(work, "A_FLOAT_CAP", dates, indices)

    ret_1d = _safe_div(close, pre_close) - 1.0
    fields: dict[str, np.ndarray] = {
        "ind_ret_1d": ret_1d,
        "ind_kmid": _safe_div(close - open_px, open_px),
        "ind_klen": _safe_div(high - low, open_px),
        "ind_gap": _safe_div(open_px, pre_close) - 1.0,
        "ind_range": _safe_div(high - low, pre_close),
        "ind_turn": _safe_div(amount, float_cap * FLOAT_CAP_UNIT),
    }
    for window in MOMENTUM_WINDOWS:
        fields[f"ind_ret_{window}d"] = _nd_return(close, window)
    for window in AMT_RATIO_WINDOWS:
        mean_amt = _rolling_mean(amount, window, MEAN_MIN)
        ratio = _safe_div(amount, mean_amt)
        ratio = np.where(np.isfinite(amount), ratio, np.nan)
        fields[f"ind_amt_ratio_{window}"] = ratio
    for window in RET_STD_WINDOWS:
        fields[f"ind_ret_std_{window}"] = _rolling_std(ret_1d, window, STD_MIN)
    fields["ind_rs_1d"] = _cs_demean(fields["ind_ret_1d"], RS_MIN_INDUSTRIES)
    fields["ind_rs_5d"] = _cs_demean(fields["ind_ret_5d"], RS_MIN_INDUSTRIES)
    fields["ind_rs_20d"] = _cs_demean(fields["ind_ret_20d"], RS_MIN_INDUSTRIES)
    z_amt = _cs_zscore(amount, ZSCORE_MIN_INDUSTRIES)
    fields["ind_pv"] = fields["ind_ret_1d"] * z_amt
    fields["ind_corr_pv_20"] = _rolling_corr(ret_1d, amount, 20, CORR_MIN_PAIRS)

    rows = []
    for t, day in enumerate(dates):
        for j, index_code in enumerate(indices):
            row = {
                "TRADE_DATE": day,
                "INDEX_CODE": index_code,
                "AMOUNT": amount[t, j],
            }
            for name in BROADCAST_NAMES:
                row[name] = fields[name][t, j]
            rows.append(row)
    return pd.DataFrame(rows)


def map_to_stocks(
    universe: pd.DataFrame,
    primary: pd.DataFrame,
    industry_day: pd.DataFrame,
) -> pd.DataFrame:
    """Broadcast industry fields onto the SZ 1d universe; compute ind_amt_vs_w."""
    out = universe[["code"]].copy()
    if primary is None or primary.empty:
        mapped = pd.DataFrame(columns=["code", "INDEX_CODE", "WEIGHT"])
    else:
        mapped = primary.copy()
    out = out.merge(mapped, on="code", how="left")
    ind = industry_day.copy() if industry_day is not None else pd.DataFrame()
    if not ind.empty:
        keep = ["INDEX_CODE", "AMOUNT", *BROADCAST_NAMES]
        keep = [col for col in keep if col in ind.columns]
        out = out.merge(ind[keep], on="INDEX_CODE", how="left")
    else:
        out["AMOUNT"] = np.nan
        for name in BROADCAST_NAMES:
            out[name] = np.nan
    stock_amt = pd.to_numeric(universe.set_index("code")["amount"].reindex(out["code"]), errors="coerce")
    industry_amt = pd.to_numeric(out.get("AMOUNT"), errors="coerce")
    weight = pd.to_numeric(out.get("WEIGHT"), errors="coerce")
    share = _safe_div(stock_amt.to_numpy(), industry_amt.to_numpy())
    weight_frac = weight.to_numpy(dtype=float) / WEIGHT_SCALE
    gap = share - weight_frac
    gap = np.where(np.isfinite(share) & np.isfinite(weight_frac), gap, np.nan)
    out["ind_amt_vs_w"] = gap
    result = out[["code", *FEATURE_NAMES]].copy()
    result["code"] = result["code"].astype(str)
    for col in FEATURE_NAMES:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype("float64")
    return result.sort_values("code").reset_index(drop=True)


def compute_fields_for_day(
    industry_level: pd.DataFrame,
    weight: pd.DataFrame,
    universe: pd.DataFrame,
    day: str,
) -> pd.DataFrame:
    primary = pick_primary_industry(weight)
    if industry_level is None or industry_level.empty:
        industry_day = pd.DataFrame()
    else:
        industry_day = industry_level.loc[industry_level["TRADE_DATE"] == day].copy()
    return map_to_stocks(universe, primary, industry_day)


def parse_symbols(text: str | None) -> set[str] | None:
    if not text:
        return None
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        field_code = to_field_code(part)
        digits = field_code.split(".", 1)[1]
        out.add(f"{digits.upper()}.SZ")
    return out or None


def update_feature_metadata(
    meta_dir: Path,
    start: str,
    end: str,
    n_stocks: int | None,
    n_days: int,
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
            "source_industry": INDUSTRY_ROOT,
            "source_1d": ONE_D_ROOT,
            "feature_names": FEATURE_NAMES,
            "start": start,
            "end": end,
            "n_stocks": n_stocks,
            "n_days": n_days,
            "lookback_days": {"maximum": LOOKBACK_DAYS},
            "date_semantics": "source_day",
            "n_fields": len(FEATURE_NAMES),
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute daily industry fields")
    parser.add_argument("--industry-root", default=INDUSTRY_ROOT)
    parser.add_argument("--one-d-root", default=ONE_D_ROOT)
    parser.add_argument("--output-root", default=DAILY_DIR)
    dates = parser.add_mutually_exclusive_group(required=True)
    dates.add_argument("--date", help="single source day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", help="inclusive start date (no default; avoids accidental full backfill)")
    parser.add_argument("--end", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--symbols",
        default=None,
        help="comma-separated 000001.SZ / SZSE.000001 for smoke tests",
    )
    args = parser.parse_args(argv)

    industry_root = Path(args.industry_root)
    daily_root = industry_root / "daily"
    weight_root = industry_root / "weight"
    one_d_root = Path(args.one_d_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    symbols = parse_symbols(args.symbols)

    one_d_days = list_1d_days(one_d_root)
    industry_days = sorted(list_dated_parquets(daily_root))
    weight_days = sorted(list_dated_parquets(weight_root))
    if not one_d_days:
        raise FileNotFoundError(f"no 1d daily panels under {one_d_root}")
    if not industry_days:
        raise FileNotFoundError(f"no industry daily panels under {daily_root}")

    if args.date:
        start = end = parse_yyyymmdd(args.date)
    else:
        start = parse_yyyymmdd(args.start or DEFAULT_START)
        end = parse_yyyymmdd(args.end) if args.end else one_d_days[-1]

    common = [day for day in one_d_days if day in set(industry_days) and day in set(weight_days)]
    target_days = [day for day in common if start <= day <= end]
    if not target_days:
        raise FileNotFoundError(
            f"no overlapping 1d/industry/weight days in [{start}, {end}]"
        )

    load_from = lookback_start_day(industry_days, target_days[0], LOOKBACK_DAYS)
    print(
        f"[load] industry daily {load_from}–{target_days[-1]} under {daily_root}",
        flush=True,
    )
    panel = load_industry_daily(daily_root, load_from, target_days[-1])
    industry_level = compute_industry_level(panel)
    print(
        f"[load] industry fields rows={len(industry_level)} indices="
        f"{industry_level['INDEX_CODE'].nunique() if not industry_level.empty else 0}",
        flush=True,
    )

    written = 0
    skipped = 0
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
        universe = load_1d_universe(one_d_root, day, symbols)
        if universe.empty:
            print(f"[skip] {day} empty 1d panel")
            continue
        weight = load_weight(weight_root / f"{day}.parquet")
        fields = compute_fields_for_day(industry_level, weight, universe, day)
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        print(f"[write] {day} rows={len(fields)} -> {output_path}", flush=True)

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
    )
    print(
        f"[done] batch={BATCH_NAME} written={written} skipped={skipped} "
        f"stocks={n_stocks} features={len(FEATURE_NAMES)} output={output_root}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
