# -*- coding: utf-8 -*-
"""GM SZSE daily K-line downloader.

Modes:
  morning  pull the current day's partial daily bar at noon
           -> data/raw_data_old/1d/fea/sz_morning_{date}.fea
  daily    pull complete daily bars in the evening, or historical bars
           -> data/raw_data_old/1d/fea/sz_daily_{date}.fea

The output fea schema is the same as the existing 5m fea:
  symbol, open, high, low, close, volume, amount, created_at
with large_string/float64/int64/timestamp[us,+08:00], zstd compression.

GM's 1d eob/bob is midnight Asia/Shanghai.  It is used as created_at.
For historical pulls, requests are made by stock batches and staged by day,
so the API is not called once per stock per day.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from gm.api import *  # noqa: F401,F403

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_bs5m_daily_fea import FEA_COLUMNS, verify_fea_file, write_fea  # noqa: E402
from gm_sz_morning_5m import (  # noqa: E402
    DEFAULT_SERV_ADDR,
    ensure_auth,
    is_transient,
    load_token,
)

DEFAULT_START = "2020-01-01"
DEFAULT_END = date.today().isoformat()
DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data_old/1d/fea"
DEFAULT_WORK_ROOT = "/home/wzw/Quant/data/raw_data_old/1d"

MODES = {
    "morning": {
        "fea_prefix": "sz_morning",
    },
    "daily": {
        "fea_prefix": "sz_daily",
    },
}

FREQUENCY = "1d"
FIELDS = "symbol,open,high,low,close,volume,amount,eob"
MAX_RETRIES, RETRY_BASE_SEC = 8, 2.0
DEFAULT_BATCH_SIZE = 100
RECONNECT_ERRORS = (
    "1001", "1010", "1014", "1100", "1101", "1200", "1201", "3001",
    "timeout", "Timeout",
)


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("gm_1d")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def parse_date(value: str) -> str:
    value = value.strip().replace("-", "")
    if len(value) != 8 or not value.isdigit():
        raise ValueError(f"invalid date: {value!r}; expected YYYYMMDD or YYYY-MM-DD")
    return f"{value[:4]}-{value[4:6]}-{value[6:]}"


def date_tag(value: str) -> str:
    return parse_date(value).replace("-", "")


def normalize_daily_bars(raw: pd.DataFrame | None, wanted_dates: set[str]) -> pd.DataFrame:
    """Normalize GM 1d rows and retain only requested calendar dates."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"])
    required = {"symbol", "open", "high", "low", "close", "volume", "amount"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"GM daily response missing columns: {sorted(missing)}")
    ts_col = "eob" if "eob" in raw.columns else "bob"
    if ts_col not in raw.columns:
        raise ValueError("GM daily response missing eob/bob")

    ts = pd.to_datetime(raw[ts_col], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Shanghai")
    else:
        ts = ts.dt.tz_convert("Asia/Shanghai")
    trade_date = ts.dt.strftime("%Y-%m-%d")
    keep = trade_date.isin(wanted_dates)
    if not keep.any():
        return pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"])

    out = raw.loc[keep].copy()
    ts = ts.loc[keep]
    trade_date = trade_date.loc[keep]
    result = pd.DataFrame({
        "symbol": out["symbol"].astype(str).to_numpy(),
        "open": pd.to_numeric(out["open"], errors="coerce").astype("float64").to_numpy(),
        "high": pd.to_numeric(out["high"], errors="coerce").astype("float64").to_numpy(),
        "low": pd.to_numeric(out["low"], errors="coerce").astype("float64").to_numpy(),
        "close": pd.to_numeric(out["close"], errors="coerce").astype("float64").to_numpy(),
        "volume": pd.to_numeric(out["volume"], errors="coerce").fillna(0).round().astype("int64").to_numpy(),
        "amount": pd.to_numeric(out["amount"], errors="coerce").astype("float64").to_numpy(),
        "created_at": pd.DatetimeIndex(ts).tz_convert("Asia/Shanghai"),
        "trade_date": trade_date.to_numpy(),
    })
    result = result.dropna(subset=["open", "high", "low", "close", "amount"])
    result = result.drop_duplicates(["symbol", "trade_date"], keep="last")
    return result.reset_index(drop=True)


def get_trading_days(start: str, end: str) -> list[str]:
    days = get_trading_dates(exchange="SZSE", start_date=start, end_date=end)
    return sorted({parse_date(str(day)[:10]) for day in days})


def get_sz_symbols_for_period(start: str, end: str, logger: logging.Logger) -> list[str]:
    """Union yearly SZ stock universes so historical listed stocks are included."""
    years = range(int(start[:4]), int(end[:4]) + 1)
    query_dates = [f"{year}-01-01" for year in years]
    query_dates.extend([start, end, ""])
    symbols: set[str] = set()
    for trade_date in query_dates:
        try:
            frame = get_symbols(
                sec_type1=1010,
                sec_type2=101001,
                exchanges="SZSE",
                skip_suspended=False,
                skip_st=False,
                trade_date=trade_date,
                df=True,
            )
        except Exception as exc:
            logger.warning("universe query failed trade_date=%r: %s", trade_date, exc)
            continue
        if frame is not None and len(frame) and "symbol" in frame.columns:
            symbols.update(frame["symbol"].astype(str).tolist())
            logger.info("universe trade_date=%s count=%d union=%d",
                        trade_date or "current", len(frame), len(symbols))
    if not symbols:
        raise RuntimeError("GM returned empty SZ stock universe")
    return sorted(symbols)


def fetch_batch(
    symbols: list[str],
    start: str,
    end: str,
    wanted_dates: set[str],
    logger: logging.Logger,
    stats: dict,
) -> tuple[pd.DataFrame, float, str | None]:
    started = time.perf_counter()
    joined = ",".join(symbols)
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = history(
                symbol=joined,
                frequency=FREQUENCY,
                start_time=start,
                end_time=end,
                fields=FIELDS,
                skip_suspended=False,
                df=True,
            )
            elapsed = time.perf_counter() - started
            return normalize_daily_bars(raw, wanted_dates), elapsed, None
        except Exception as exc:
            last_error = str(exc)
            if not is_transient(exc):
                return pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"]), time.perf_counter() - started, last_error
            stats["disconnects"] += 1
            stats["disconnect_reasons"].append(f"batch={len(symbols)} attempt={attempt}: {exc}")
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning("retry batch=%d attempt=%d wait=%.1fs: %s",
                           len(symbols), attempt, wait, exc)
            time.sleep(wait)
            try:
                ensure_auth(logger, stats)
            except Exception as auth_exc:
                logger.warning("reauth failed: %s", auth_exc)
    return pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"]), time.perf_counter() - started, last_error


def existing_output(fea_root: Path, prefix: str, day: str) -> Path:
    return fea_root / f"{prefix}_{date_tag(day)}.fea"


def write_day_from_parts(
    day: str,
    part_files: list[Path],
    output: Path,
    logger: logging.Logger,
) -> dict:
    frames = [pd.read_parquet(path) for path in part_files]
    if not frames:
        return {"status": "empty", "rows": 0, "symbols": 0, "path": str(output)}
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(["symbol", "trade_date"], keep="last")
    merged = merged[FEA_COLUMNS]
    if merged.empty:
        return {"status": "empty", "rows": 0, "symbols": 0, "path": str(output)}
    write_fea(merged, output)
    verify_fea_file(output)
    result = {
        "status": "ok",
        "rows": int(len(merged)),
        "symbols": int(merged["symbol"].nunique()),
        "path": str(output),
    }
    logger.info("WRITE %s rows=%d symbols=%d -> %s",
                day, result["rows"], result["symbols"], output)
    return result


def run(args: argparse.Namespace) -> int:
    mode = MODES[args.mode]
    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    log_path = meta_root / f"gm_{args.mode}_1d.log"
    state_path = meta_root / f"gm_{args.mode}_1d_state.json"
    work_root = Path(args.work_dir).resolve()
    tmp_root = work_root / f".tmp_gm_{args.mode}_1d"
    logger = setup_logging(log_path)
    stats = {
        "disconnects": 0,
        "disconnect_reasons": [],
        "batches_ok": 0,
        "batches_err": 0,
        "rows": 0,
        "per_batch_sec": [],
    }
    started = time.perf_counter()

    if args.date:
        day = parse_date(args.date)
        start = end = day
        requested_days = [day]
    else:
        start = parse_date(args.start or DEFAULT_START)
        end = parse_date(args.end or DEFAULT_END)
        if start > end:
            raise ValueError(f"start > end: {start} > {end}")
        # Calendar API also requires the GM session to be initialized.
        ensure_auth(logger, stats, token=args.token, serv_addr=args.serv_addr)
        requested_days = get_trading_days(start, end)
    if args.mode == "morning" and not args.date:
        raise ValueError("morning mode requires --date; use it at noon for today's partial daily bar")
    if not requested_days:
        raise RuntimeError(f"no SZSE trading days in [{start}, {end}]")

    logger.info("START mode=%s frequency=%s start=%s end=%s days=%d fea=%s",
                args.mode, FREQUENCY, start, end, len(requested_days), fea_root)
    target_days = [
        day for day in requested_days
        if not (args.skip_existing and existing_output(fea_root, mode["fea_prefix"], day).is_file())
    ]
    logger.info("target_days=%d skip_existing=%d",
                len(target_days), len(requested_days) - len(target_days))
    if not target_days:
        logger.info("all requested fea already exist")
        return 0

    fea_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        if args.date:
            ensure_auth(logger, stats, token=args.token, serv_addr=args.serv_addr)
        if args.symbols:
            symbols = sorted({s.strip() for s in args.symbols.split(",") if s.strip()})
        else:
            symbols = get_sz_symbols_for_period(start, end, logger)
        if args.test_symbols:
            symbols = symbols[:args.test_symbols]
        if not symbols:
            raise RuntimeError("empty symbol list")
        logger.info("symbols=%d batch_size=%d", len(symbols), args.batch_size)

        wanted_dates = set(target_days)
        batches = [
            symbols[i:i + args.batch_size]
            for i in range(0, len(symbols), args.batch_size)
        ]
        for batch_no, batch in enumerate(batches, 1):
            frame, elapsed, error = fetch_batch(
                batch, start, end, wanted_dates, logger, stats,
            )
            stats["per_batch_sec"].append(round(elapsed, 3))
            if error:
                stats["batches_err"] += 1
                logger.error("FAIL batch %d/%d symbols=%d: %s",
                             batch_no, len(batches), len(batch), error)
                raise RuntimeError(error)
            stats["batches_ok"] += 1
            stats["rows"] += len(frame)
            for day, group in frame.groupby("trade_date", sort=True):
                part_path = tmp_root / f"{date_tag(str(day))}_{batch_no:05d}.parquet"
                group.to_parquet(part_path, index=False)
            if batch_no % 5 == 0 or batch_no == len(batches):
                logger.info("FETCH progress %d/%d rows=%d",
                            batch_no, len(batches), stats["rows"])

        day_stats = {}
        for day in target_days:
            parts = sorted(tmp_root.glob(f"{date_tag(day)}_*.parquet"))
            output = existing_output(fea_root, mode["fea_prefix"], day)
            if parts:
                day_stats[day] = write_day_from_parts(day, parts, output, logger)
            else:
                day_stats[day] = {
                    "status": "empty", "rows": 0, "symbols": 0, "path": str(output),
                }
                logger.warning("EMPTY %s: no GM daily rows", day)
        summary = {
            "mode": args.mode,
            "frequency": FREQUENCY,
            "start": start,
            "end": end,
            "requested_days": len(requested_days),
            "target_days": len(target_days),
            "symbols": len(symbols),
            "batches": len(batches),
            "elapsed_sec": round(time.perf_counter() - started, 1),
            "stats": stats,
            "days": day_stats,
        }
        state_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("DONE elapsed=%.1fs days_ok=%d days_empty=%d",
                    summary["elapsed_sec"],
                    sum(x["status"] == "ok" for x in day_stats.values()),
                    sum(x["status"] == "empty" for x in day_stats.values()))
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GM SZSE daily K downloader: morning partial or daily full",
    )
    parser.add_argument("mode", choices=["morning", "daily"],
                        help="morning=noon current-day partial; daily=evening full/history")
    parser.add_argument("--date", help="single date YYYYMMDD or YYYY-MM-DD")
    parser.add_argument("--start", default=None, help=f"historical start (default {DEFAULT_START})")
    parser.add_argument("--end", default=None, help=f"historical end (default {DEFAULT_END})")
    parser.add_argument("--fea-dir", default=DEFAULT_FEA_ROOT,
                        help="daily fea output directory")
    parser.add_argument("--work-dir", default=DEFAULT_WORK_ROOT,
                        help="temporary staging root")
    parser.add_argument("--symbols", help="comma-separated symbols, mainly for smoke tests")
    parser.add_argument("--test-symbols", type=int, default=None,
                        help="use only the first N universe symbols")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="symbols per GM history call")
    parser.add_argument("--skip-existing", action="store_true",
                        help="do not rewrite existing per-day fea files")
    parser.add_argument("--token", default=None,
                        help="GM token; else GM_TOKEN / data/gm_token.txt")
    parser.add_argument("--serv-addr", default=DEFAULT_SERV_ADDR,
                        help="GM gateway address")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
