#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AmazingData (星耀数智) SZSE backward-adjustment factor downloader.

Writes the same daily feather panels as scripts/bs_sz_adj_factor.py:

    data/raw_data/adj_factor/fea/sz_daily_YYYYMMDD.fea
      symbol, adj_factor_bwd, adj_factor_bwd_acc, created_at

adj_factor_bwd_acc is get_backward_factor (后复权, listing-day = 1).
adj_factor_bwd is get_adj_factor (单次乘数); if a cell is missing it is
acc_T / acc_{T-1}. adjusted_price = raw_price * adj_factor_bwd_acc.

Stock universe and AmazingData HDF5 cache both use the shared
data/raw_data/1d/_ad_local_data (same as xy_sz_1d / 5m / tick).
No morning mode. T-day rows show up after the close, around 16:30-17:00.

Credentials: AD_USERNAME / PASSWORD / HOST / PORT, or data/ad_credentials.txt.
Single-login account. HDF5 cache needs the ``tables`` package.

Examples:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/scripts/xy_sz_adj_factor.py --date 2026-09-03
  python3 scripts/xy_sz_adj_factor.py --start 2020-01-01 --end 2026-09-03 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from xy_sz_1d import (  # noqa: E402
    DEFAULT_AD_LOCAL,
    DEFAULT_CREDS,
    DEFAULT_END,
    DEFAULT_START,
    MAX_RETRIES,
    RETRY_BASE_SEC,
    calendar_days,
    date_tag,
    get_sz_symbols_for_period,
    is_transient,
    load_creds,
    login_ad,
    parse_date,
    setup_logging,
    to_ad_code,
    to_gm_symbol,
    _safe_ad_exit,
)

try:
    import AmazingData as ad  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "AmazingData is not installed in this Python. "
        "Use /home/wzw/Quant/fresearch/alphagen/.venv/bin/python"
    ) from exc

try:
    import tables  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "AmazingData adj-factor cache writes HDF5; install tables in this Python "
        "(pip install tables), or use /home/wzw/Quant/fresearch/alphagen/.venv/bin/python"
    ) from exc

if tuple(int(x) for x in pd.__version__.split(".")[:2]) < (2, 0):
    raise SystemExit(
        f"adj-factor HDF5 cache needs pandas 2 (this Python has {pd.__version__}). "
        "Use /home/wzw/Quant/fresearch/alphagen/.venv/bin/python"
    )

DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data/adj_factor/fea"
OUTPUT_COLUMNS = ["symbol", "adj_factor_bwd", "adj_factor_bwd_acc", "created_at"]
FEATHER_COMPRESSION = "zstd"


def ad_local_path(path: Path) -> str:
    return str(path.resolve()) + os.sep


def normalize_factor_frame(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    if raw is None or len(raw) == 0:
        raise ValueError(f"AmazingData {name} returned empty")
    out = raw.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out.index = pd.DatetimeIndex(out.index).tz_localize(None).normalize()
    out = out.sort_index()
    out = out.apply(pd.to_numeric, errors="coerce")
    return out


def fetch_factors(
    base: ad.BaseData,
    codes: list[str],
    local_path: Path,
    is_local: bool,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    local = ad_local_path(local_path)
    local_path.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.perf_counter()
            bwd = normalize_factor_frame(
                base.get_backward_factor(codes, local_path=local, is_local=is_local),
                "get_backward_factor",
            )
            logger.info(
                "backward rows=%d cols=%d last=%s elapsed=%.1fs is_local=%s",
                len(bwd), bwd.shape[1], bwd.index.max().date(),
                time.perf_counter() - t0, is_local,
            )
            t0 = time.perf_counter()
            adj = normalize_factor_frame(
                base.get_adj_factor(codes, local_path=local, is_local=is_local),
                "get_adj_factor",
            )
            logger.info(
                "adj rows=%d cols=%d last=%s elapsed=%.1fs is_local=%s",
                len(adj), adj.shape[1], adj.index.max().date(),
                time.perf_counter() - t0, is_local,
            )
            return bwd, adj
        except Exception as exc:
            last_error = exc
            if not is_transient(exc) or attempt == MAX_RETRIES:
                break
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning("retry factors attempt=%d wait=%.1fs: %s", attempt, wait, exc)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch AmazingData adj factors: {last_error}") from last_error


def codes_in_frame(frame: pd.DataFrame, wanted: list[str]) -> list[str]:
    have = set(frame.columns)
    return [code for code in wanted if code in have]


def day_index(frame: pd.DataFrame, day: str) -> pd.Timestamp | None:
    ts = pd.Timestamp(day).normalize()
    if ts in frame.index:
        return ts
    return None


def build_day_frame(
    bwd: pd.DataFrame,
    adj: pd.DataFrame,
    codes: list[str],
    day: str,
) -> pd.DataFrame:
    ts = day_index(bwd, day)
    if ts is None:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    acc = bwd.loc[ts, codes]
    if isinstance(acc, pd.DataFrame):
        acc = acc.iloc[0]
    acc = pd.to_numeric(acc, errors="coerce").fillna(1.0).astype("float64")
    acc = acc.clip(lower=1e-12)

    daily = None
    adj_ts = day_index(adj, day)
    if adj_ts is not None:
        daily = adj.loc[adj_ts, codes]
        if isinstance(daily, pd.DataFrame):
            daily = daily.iloc[0]
        daily = pd.to_numeric(daily, errors="coerce")

    prev_idx = bwd.index[bwd.index < ts]
    if len(prev_idx):
        prev = bwd.loc[prev_idx[-1], codes]
        if isinstance(prev, pd.DataFrame):
            prev = prev.iloc[0]
        prev = pd.to_numeric(prev, errors="coerce")
        derived = acc / prev.where(prev > 0)
        derived = derived.where(prev.notna() & (prev > 0), 1.0)
    else:
        derived = pd.Series(1.0, index=codes, dtype="float64")

    if daily is None:
        daily = derived
    else:
        daily = daily.fillna(derived).fillna(1.0)
    daily = daily.astype("float64")
    daily = daily.where(np.isfinite(daily) & (daily > 0), 1.0)

    created_at = pd.Timestamp(day).tz_localize("Asia/Shanghai")
    return pd.DataFrame(
        {
            "symbol": [to_gm_symbol(code) for code in codes],
            "adj_factor_bwd": daily.to_numpy(dtype="float64"),
            "adj_factor_bwd_acc": acc.to_numpy(dtype="float64"),
            "created_at": created_at,
        }
    )


def write_daily_fea(frame: pd.DataFrame, path: Path) -> None:
    out = frame[OUTPUT_COLUMNS].sort_values("symbol").reset_index(drop=True)
    arrays = {
        "symbol": pa.array(out["symbol"].tolist(), type=pa.large_string()),
        "adj_factor_bwd": pa.array(out["adj_factor_bwd"], type=pa.float64()),
        "adj_factor_bwd_acc": pa.array(out["adj_factor_bwd_acc"], type=pa.float64()),
        "created_at": pa.Array.from_pandas(out["created_at"]).cast(pa.timestamp("us", tz="+08:00")),
    }
    table = pa.table(
        arrays,
        schema=pa.schema(
            [
                ("symbol", pa.large_string()),
                ("adj_factor_bwd", pa.float64()),
                ("adj_factor_bwd_acc", pa.float64()),
                ("created_at", pa.timestamp("us", tz="+08:00")),
            ]
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".fea.tmp")
    feather.write_feather(table, tmp, compression=FEATHER_COMPRESSION)
    tmp.replace(path)


def verify_daily_fea(path: Path) -> None:
    table = feather.read_table(path)
    names = table.column_names
    if names != OUTPUT_COLUMNS:
        raise ValueError(f"{path} columns {names} != {OUTPUT_COLUMNS}")
    n = table.num_rows
    if n == 0:
        raise ValueError(f"{path} is empty")
    acc = table.column("adj_factor_bwd_acc").to_numpy()
    daily = table.column("adj_factor_bwd").to_numpy()
    if not np.isfinite(acc).all() or not np.isfinite(daily).all():
        raise ValueError(f"{path} has non-finite factors")
    if (acc <= 0).any() or (daily <= 0).any():
        raise ValueError(f"{path} has non-positive factors")


def parse_symbols(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    codes = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        codes.append(to_ad_code(part))
    if not codes:
        raise ValueError("--symbols did not contain any valid SZSE codes")
    return sorted(set(codes))


def run(args: argparse.Namespace) -> int:
    if args.date:
        start = end = parse_date(args.date)
    else:
        start = parse_date(args.start or DEFAULT_START)
        end = parse_date(args.end or DEFAULT_END)
    if start > end:
        raise ValueError(f"start date {start} is after end date {end}")

    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    local_path = Path(args.ad_local_dir).resolve()
    logger = setup_logging(meta_root / "xy_adj_factor.log", name="xy_adj")
    started = time.perf_counter()
    creds = load_creds(args.creds)
    logger.info("ad_local_data=%s is_local=%s", local_path, args.is_local)

    base, _md = login_ad(creds, logger)
    requested_days = calendar_days(base, start, end)
    if not requested_days:
        raise RuntimeError(f"no trading days in [{start}, {end}]")
    target_days = [
        day
        for day in requested_days
        if args.force or not args.skip_existing
        or not (fea_root / f"sz_daily_{date_tag(day)}.fea").is_file()
    ]
    if not target_days:
        logger.info("nothing to write start=%s end=%s skip-existing", start, end)
        _safe_ad_exit(0)

    requested = parse_symbols(args.symbols)
    if requested:
        codes = requested
        logger.info("symbols from --symbols count=%d", len(codes))
    else:
        codes = get_sz_symbols_for_period(base, start, end, local_path, logger)
    if args.test_symbols:
        codes = codes[: args.test_symbols]
        logger.info("test_symbols=%d", len(codes))
    if not codes:
        raise RuntimeError("empty SZ_A universe")

    logger.info(
        "START start=%s end=%s trading_days=%d target_days=%d symbols=%d",
        start, end, len(requested_days), len(target_days), len(codes),
    )
    bwd, adj = fetch_factors(base, codes, local_path, args.is_local, logger)
    codes = codes_in_frame(bwd, codes)
    if not codes:
        raise RuntimeError("none of the requested codes are in get_backward_factor")
    missing_adj = [c for c in codes if c not in adj.columns]
    if missing_adj:
        logger.warning("get_adj_factor missing %d codes; daily will use acc ratio", len(missing_adj))

    written: dict[str, dict] = {}
    skipped_missing = 0
    for day in target_days:
        output = fea_root / f"sz_daily_{date_tag(day)}.fea"
        frame = build_day_frame(bwd, adj, codes, day)
        if frame.empty:
            skipped_missing += 1
            logger.warning("EMPTY %s: factor calendar has no row", day)
            written[day] = {"status": "empty", "rows": 0, "path": str(output)}
            continue
        write_daily_fea(frame, output)
        verify_daily_fea(output)
        written[day] = {"status": "ok", "rows": int(len(frame)), "path": str(output)}
        logger.info("WRITE %s rows=%d -> %s", day, len(frame), output)

    summary = {
        "start": start,
        "end": end,
        "trading_days": len(requested_days),
        "target_days": len(target_days),
        "symbols": len(codes),
        "ad_local_dir": str(local_path),
        "is_local": args.is_local,
        "written": written,
        "days_ok": sum(1 for x in written.values() if x.get("status") == "ok"),
        "days_empty": skipped_missing,
        "elapsed_sec": round(time.perf_counter() - started, 1),
    }
    meta_root.mkdir(parents=True, exist_ok=True)
    (meta_root / "xy_adj_factor_state.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "DONE elapsed=%.1fs days_ok=%d days_empty=%d",
        summary["elapsed_sec"], summary["days_ok"], summary["days_empty"],
    )
    _safe_ad_exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AmazingData SZSE daily backward-adjustment factors (Baostock-mapped fea)",
    )
    dates = parser.add_mutually_exclusive_group(required=False)
    dates.add_argument("--date", help="single date YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", default=None, help=f"historical start (default {DEFAULT_START})")
    parser.add_argument("--end", default=None, help=f"historical end (default {DEFAULT_END})")
    parser.add_argument("--fea-dir", default=DEFAULT_FEA_ROOT,
                        help="daily fea output directory")
    parser.add_argument(
        "--ad-local-dir",
        default=DEFAULT_AD_LOCAL,
        help="shared AmazingData cache (hist_code_list + factor HDF5); default 1d/_ad_local_data",
    )
    parser.add_argument("--symbols", help="comma-separated symbols, mainly for smoke tests")
    parser.add_argument("--test-symbols", type=int, default=None,
                        help="use only the first N universe symbols")
    parser.add_argument("--skip-existing", action="store_true",
                        help="do not rewrite existing per-day fea files")
    parser.add_argument("--force", action="store_true",
                        help="rewrite existing requested files")
    parser.add_argument(
        "--is-local",
        action="store_true",
        help="read AmazingData HDF5 cache only (no server refresh)",
    )
    parser.add_argument("--creds", default=DEFAULT_CREDS,
                        help="AmazingData credentials file")
    args = parser.parse_args()
    if args.force and args.skip_existing:
        parser.error("--force and --skip-existing cannot be combined")
    try:
        _safe_ad_exit(run(args))
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        logging.exception("FAILED")
        _safe_ad_exit(1)


if __name__ == "__main__":
    main()
