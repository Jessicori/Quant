#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AmazingData (星耀数智) SZSE Level-1 snapshot downloader.

Modes:
  morning  09:15:00-11:30:00 inclusive
           -> data/raw_data/tick/fea/sz_morning_{date}.fea
  daily    09:15:00-11:30:00 and 13:00:00-15:00:00 inclusive
           -> data/raw_data/tick/fea/sz_daily_{date}.fea
           (deletes sz_morning_{date}.fea for the same day)

The extra 09:15:00 snapshot (掘金 often starts at 09:15:09) is kept.
Lunch snapshots strictly between 11:30:00 and 13:00:00 are dropped,
as are S0 (before 09:15) and E0 after 15:00:00.

Overlap fields are renamed to the 掘金 tick fea names. last_volume /
last_amount are the session-filtered diffs of cum_volume / cum_amount.
trade_type is omitted. AmazingData-only columns keep original names:
pre_close, high_limited, low_limited, num_trades. close / iopv /
trading_phase_code are not written.

Schema (zstd, large_string / float64 / int64 / timestamp[us,+08:00]):
  symbol, open, high, low, price, cum_volume, cum_amount,
  last_amount, last_volume, created_at,
  a1..a5, b1..b5, a1_v..a5_v, b1_v..b5_v,
  pre_close, high_limited, low_limited, num_trades

query_snapshot is issued one calendar day at a time (payload does not
amortize like K-line). Default batch is 80 symbols. Single-login account.

Example:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/scripts/xy_sz_tick.py daily --date 2026-09-01
  python3 scripts/xy_sz_tick.py morning --date 2026-09-02
  python3 scripts/xy_sz_tick.py daily --start 2026-08-24 --end 2026-08-28
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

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
    date_int,
    date_tag,
    existing_output,
    drop_morning_after_daily,
    get_sz_symbols_for_period,
    is_transient,
    load_creds,
    login_ad,
    parse_date,
    setup_logging,
    to_ad_code,
    to_gm_symbol,
    unwrap_kline,
    _safe_ad_exit,
)

try:
    import AmazingData as ad
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "AmazingData is not installed in this Python. "
        "Use /home/wzw/Quant/fresearch/alphagen/.venv/bin/python"
    ) from exc

DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data/tick/fea"
DEFAULT_WORK_ROOT = "/home/wzw/Quant/data/raw_data/tick"
DEFAULT_BATCH_SIZE = 80
FEATHER_COMPRESSION = "zstd"
LUNCH_START, LUNCH_END = "11:30:00", "13:00:00"
SESSION_START, SESSION_END = "09:15:00", "15:00:00"
MORNING_END = "11:30:00"

BOOK_COLS = (
    [f"a{i}" for i in range(1, 6)]
    + [f"b{i}" for i in range(1, 6)]
    + [f"a{i}_v" for i in range(1, 6)]
    + [f"b{i}_v" for i in range(1, 6)]
)
AD_BOOK = {
    **{f"a{i}": f"ask_price{i}" for i in range(1, 6)},
    **{f"b{i}": f"bid_price{i}" for i in range(1, 6)},
    **{f"a{i}_v": f"ask_volume{i}" for i in range(1, 6)},
    **{f"b{i}_v": f"bid_volume{i}" for i in range(1, 6)},
}
AD_EXTRA = ("pre_close", "high_limited", "low_limited", "num_trades")
FEA_FRONT = (
    "symbol", "open", "high", "low", "price",
    "cum_volume", "cum_amount", "last_amount", "last_volume", "created_at",
)
FEA_COLUMNS = FEA_FRONT + tuple(BOOK_COLS) + AD_EXTRA
FEA_INT_COLS = {"cum_volume", "last_volume", "num_trades"}

MODES = {
    "morning": {
        "fea_prefix": "sz_morning",
        "begin_time": 91500000,
        "end_time": 113000000,
    },
    "daily": {
        "fea_prefix": "sz_daily",
        "begin_time": 91500000,
        "end_time": 150000000,
    },
}


def session_clock_mask(clock: pd.Series, mode: str) -> pd.Series:
    """Keep 09:15:00 inclusive; drop lunch (11:30, 13:00 exclusive) and after 15:00."""
    am = (clock >= SESSION_START) & (clock <= MORNING_END)
    if mode == "morning":
        return am
    pm = (clock >= LUNCH_END) & (clock <= SESSION_END)
    return am | pm


def add_increments(df: pd.DataFrame) -> pd.DataFrame:
    """last_volume / last_amount = diff of cumulative columns within each symbol."""
    if df is None or len(df) == 0:
        return df
    out = df.sort_values(["symbol", "created_at"]).reset_index(drop=True)
    grouped = out.groupby("symbol", sort=False)
    vol_diff = grouped["cum_volume"].diff()
    amt_diff = grouped["cum_amount"].diff()
    out["last_volume"] = vol_diff.fillna(out["cum_volume"]).round().astype("int64")
    out["last_amount"] = amt_diff.fillna(out["cum_amount"]).astype("float64")
    return out


def normalize_snapshots(
    raw: pd.DataFrame | None,
    wanted_dates: set[str],
    mode: str,
) -> pd.DataFrame:
    empty = pd.DataFrame(columns=list(FEA_COLUMNS) + ["trade_date"])
    if raw is None or len(raw) == 0:
        return empty
    required = {
        "open", "high", "low", "last", "volume", "amount",
        "pre_close", "high_limited", "low_limited", "num_trades",
        *AD_BOOK.values(),
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"AmazingData snapshot missing columns: {sorted(missing)}")
    if "code" not in raw.columns:
        raise ValueError("AmazingData snapshot missing code")
    if "trade_time" not in raw.columns:
        raise ValueError("AmazingData snapshot missing trade_time")

    ts = pd.to_datetime(raw["trade_time"], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Shanghai")
    else:
        ts = ts.dt.tz_convert("Asia/Shanghai")
    trade_date = ts.dt.strftime("%Y-%m-%d")
    clock = ts.dt.strftime("%H:%M:%S")
    keep = trade_date.isin(wanted_dates) & session_clock_mask(clock, mode)
    if not keep.any():
        return empty

    src = raw.loc[keep]
    ts = ts.loc[keep]
    mapped = {
        "symbol": src["code"].map(to_gm_symbol).astype(str).to_numpy(),
        "open": pd.to_numeric(src["open"], errors="coerce").astype("float64").to_numpy(),
        "high": pd.to_numeric(src["high"], errors="coerce").astype("float64").to_numpy(),
        "low": pd.to_numeric(src["low"], errors="coerce").astype("float64").to_numpy(),
        "price": pd.to_numeric(src["last"], errors="coerce").astype("float64").to_numpy(),
        "cum_volume": pd.to_numeric(src["volume"], errors="coerce").fillna(0).round().astype("int64").to_numpy(),
        "cum_amount": pd.to_numeric(src["amount"], errors="coerce").astype("float64").to_numpy(),
        "created_at": ts,
        "pre_close": pd.to_numeric(src["pre_close"], errors="coerce").astype("float64").to_numpy(),
        "high_limited": pd.to_numeric(src["high_limited"], errors="coerce").astype("float64").to_numpy(),
        "low_limited": pd.to_numeric(src["low_limited"], errors="coerce").astype("float64").to_numpy(),
        "num_trades": pd.to_numeric(src["num_trades"], errors="coerce").fillna(0).round().astype("int64").to_numpy(),
        "trade_date": trade_date.loc[keep].to_numpy(),
    }
    for dest, src_col in AD_BOOK.items():
        mapped[dest] = pd.to_numeric(src[src_col], errors="coerce").astype("float64").to_numpy()
    out = pd.DataFrame(mapped)
    out = out.dropna(subset=["open", "high", "low", "price", "cum_amount"])
    out = out.drop_duplicates(["symbol", "created_at"], keep="last")
    out = add_increments(out)
    return out.reset_index(drop=True)


def fetch_batch(
    md: ad.MarketData,
    codes: list[str],
    day: str,
    mode: str,
    begin_time: int,
    end_time: int,
    logger: logging.Logger,
    stats: dict,
) -> tuple[pd.DataFrame, float, str | None]:
    started = time.perf_counter()
    last_error = None
    empty = pd.DataFrame(columns=list(FEA_COLUMNS) + ["trade_date"])
    wanted = {day}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = md.query_snapshot(
                codes,
                begin_date=date_int(day),
                end_date=date_int(day),
                begin_time=begin_time,
                end_time=end_time,
            )
            frame = normalize_snapshots(unwrap_kline(raw), wanted, mode)
            return frame, time.perf_counter() - started, None
        except Exception as exc:
            last_error = str(exc)
            if not is_transient(exc) or attempt == MAX_RETRIES:
                return empty, time.perf_counter() - started, last_error
            stats["disconnects"] += 1
            stats["disconnect_reasons"].append(
                f"day={day} batch={len(codes)} attempt={attempt}: {exc}"
            )
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning(
                "retry day=%s batch=%d attempt=%d wait=%.1fs: %s",
                day, len(codes), attempt, wait, exc,
            )
            time.sleep(wait)
    return empty, time.perf_counter() - started, last_error


def tick_schema() -> pa.Schema:
    fields = []
    for col in FEA_COLUMNS:
        if col == "symbol":
            fields.append(pa.field(col, pa.large_string()))
        elif col == "created_at":
            fields.append(pa.field(col, pa.timestamp("us", tz="+08:00")))
        elif col in FEA_INT_COLS:
            fields.append(pa.field(col, pa.int64()))
        else:
            fields.append(pa.field(col, pa.float64()))
    return pa.schema(fields)


def write_tick_fea(df: pd.DataFrame, output: Path) -> None:
    out = df[list(FEA_COLUMNS)].sort_values(["symbol", "created_at"]).reset_index(drop=True)
    ts = pd.to_datetime(out["created_at"], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Shanghai")
    else:
        ts = ts.dt.tz_convert("Asia/Shanghai")
    out["created_at"] = ts
    arrays = {}
    for col in FEA_COLUMNS:
        if col == "symbol":
            arrays[col] = pa.array(out[col].astype(str), type=pa.large_string())
        elif col == "created_at":
            arrays[col] = pa.Array.from_pandas(out[col]).cast(pa.timestamp("us", tz="+08:00"))
        elif col in FEA_INT_COLS:
            arrays[col] = pa.array(
                pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64"),
                type=pa.int64(),
            )
        else:
            arrays[col] = pa.array(
                pd.to_numeric(out[col], errors="coerce").astype("float64"),
                type=pa.float64(),
            )
    table = pa.table(arrays, schema=tick_schema())
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".fea.tmp")
    if tmp.exists():
        tmp.unlink()
    feather.write_feather(table, tmp, compression=FEATHER_COMPRESSION)
    if output.exists():
        output.unlink()
    tmp.replace(output)


def verify_tick_fea(path: Path) -> None:
    table = feather.read_table(path)
    expect = tick_schema()
    if list(table.schema.names) != list(expect.names):
        raise AssertionError(f"{path.name} columns {table.schema.names} != {expect.names}")
    for name, typ in zip(expect.names, expect.types):
        got = table.schema.field(name).type
        if got != typ:
            raise AssertionError(f"{path.name} {name} type {got} != {typ}")
    if table.num_rows == 0:
        raise AssertionError(f"{path.name} is empty")
    df = table.select(["symbol", "created_at"]).to_pandas()
    ordered = df.sort_values(["symbol", "created_at"]).reset_index(drop=True)
    if not df.equals(ordered):
        raise AssertionError(f"{path.name} not sorted by (symbol, created_at)")
    dup = int(df.duplicated(["symbol", "created_at"]).sum())
    if dup:
        raise AssertionError(f"{path.name} duplicate (symbol, created_at): {dup}")
    ts = pd.to_datetime(df["created_at"], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        raise AssertionError(f"{path.name} created_at has no tz")
    offset = ts.dt.tz.utcoffset(None) if hasattr(ts.dt.tz, "utcoffset") else None
    if offset is not None and offset.total_seconds() != 8 * 3600:
        raise AssertionError(f"{path.name} tz offset {offset} != +08:00")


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
    merged = merged.drop_duplicates(["symbol", "created_at"], keep="last")
    merged = add_increments(merged[list(FEA_COLUMNS)])
    if merged.empty:
        return {"status": "empty", "rows": 0, "symbols": 0, "path": str(output)}
    write_tick_fea(merged, output)
    verify_tick_fea(output)
    result = {
        "status": "ok",
        "rows": int(len(merged)),
        "symbols": int(merged["symbol"].nunique()),
        "path": str(output),
        "size_mb": round(output.stat().st_size / 1024 / 1024, 2),
    }
    logger.info(
        "WRITE %s rows=%d symbols=%d size_mb=%.2f -> %s",
        day, result["rows"], result["symbols"], result["size_mb"], output,
    )
    return result


def run(args: argparse.Namespace) -> int:
    mode = MODES[args.mode]
    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    log_path = meta_root / f"xy_{args.mode}_tick.log"
    state_path = meta_root / f"xy_{args.mode}_tick_state.json"
    work_root = Path(args.work_dir).resolve()
    tmp_root = work_root / f".tmp_xy_{args.mode}_tick"
    local_path = Path(args.ad_local_dir).resolve()
    logger = setup_logging(log_path, name="xy_tick")
    stats = {
        "disconnects": 0,
        "disconnect_reasons": [],
        "batches_ok": 0,
        "batches_err": 0,
        "rows": 0,
        "per_batch_sec": [],
    }
    started = time.perf_counter()

    creds = load_creds(args.creds)
    base, md = login_ad(creds, logger)

    if args.date:
        day = parse_date(args.date)
        start = end = day
        requested_days = [day]
    else:
        start = parse_date(args.start or DEFAULT_START)
        end = parse_date(args.end or DEFAULT_END)
        if start > end:
            raise ValueError(f"start > end: {start} > {end}")
        requested_days = calendar_days(base, start, end)
    if not requested_days:
        raise RuntimeError(f"no SZSE trading days in [{start}, {end}]")

    logger.info(
        "START mode=%s start=%s end=%s days=%d fea=%s",
        args.mode, start, end, len(requested_days), fea_root,
    )
    target_days = [
        day for day in requested_days
        if not (args.skip_existing and existing_output(fea_root, mode["fea_prefix"], day).is_file())
    ]
    logger.info("target_days=%d skip_existing=%d",
                len(target_days), len(requested_days) - len(target_days))
    if not target_days:
        logger.info("all requested fea already exist")
        _safe_ad_exit(0)

    fea_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    ok = False
    try:
        if args.symbols:
            codes = sorted({to_ad_code(s) for s in args.symbols.split(",") if s.strip()})
        else:
            logger.info("ad_local_data=%s", local_path)
            codes = get_sz_symbols_for_period(base, start, end, local_path, logger)
        if args.test_symbols:
            codes = codes[: args.test_symbols]
        if not codes:
            raise RuntimeError("empty symbol list")
        logger.info(
            "symbols=%d batch_size=%d begin_time=%d end_time=%d columns=%s",
            len(codes), args.batch_size, mode["begin_time"], mode["end_time"],
            list(FEA_COLUMNS),
        )

        batches = [
            codes[i:i + args.batch_size]
            for i in range(0, len(codes), args.batch_size)
        ]
        day_stats = {}
        for day_no, day in enumerate(target_days, 1):
            day_tmp = tmp_root / date_tag(day)
            if day_tmp.exists():
                shutil.rmtree(day_tmp)
            day_tmp.mkdir(parents=True, exist_ok=True)
            day_rows = 0
            logger.info("DAY %s (%d/%d) batches=%d", day, day_no, len(target_days), len(batches))
            for batch_no, batch in enumerate(batches, 1):
                frame, elapsed, error = fetch_batch(
                    md, batch, day, args.mode,
                    mode["begin_time"], mode["end_time"], logger, stats,
                )
                stats["per_batch_sec"].append(round(elapsed, 3))
                if error:
                    stats["batches_err"] += 1
                    logger.error("FAIL day=%s batch %d/%d symbols=%d: %s",
                                 day, batch_no, len(batches), len(batch), error)
                    raise RuntimeError(error)
                stats["batches_ok"] += 1
                stats["rows"] += len(frame)
                day_rows += len(frame)
                if len(frame):
                    part_path = day_tmp / f"{batch_no:05d}.parquet"
                    frame[list(FEA_COLUMNS)].to_parquet(part_path, index=False)
                if batch_no % 5 == 0 or batch_no == len(batches):
                    logger.info(
                        "FETCH %s progress %d/%d rows=%d batch_sec=%.1f",
                        day, batch_no, len(batches), day_rows, elapsed,
                    )
            parts = sorted(day_tmp.glob("*.parquet"))
            output = existing_output(fea_root, mode["fea_prefix"], day)
            if parts:
                day_stats[day] = write_day_from_parts(day, parts, output, logger)
            else:
                day_stats[day] = {
                    "status": "empty", "rows": 0, "symbols": 0, "path": str(output),
                }
                logger.warning("EMPTY %s: no AmazingData snapshot rows", day)
            if args.mode == "daily" and day_stats[day].get("status") == "ok":
                drop_morning_after_daily(fea_root, day, logger)
            shutil.rmtree(day_tmp, ignore_errors=True)

        summary = {
            "mode": args.mode,
            "start": start,
            "end": end,
            "requested_days": len(requested_days),
            "target_days": len(target_days),
            "symbols": len(codes),
            "batches_per_day": len(batches),
            "columns": list(FEA_COLUMNS),
            "elapsed_sec": round(time.perf_counter() - started, 1),
            "stats": stats,
            "days": day_stats,
        }
        state_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("DONE elapsed=%.1fs days_ok=%d days_empty=%d",
                    summary["elapsed_sec"],
                    sum(x["status"] == "ok" for x in day_stats.values()),
                    sum(x["status"] == "empty" for x in day_stats.values()))
        ok = True
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    if ok:
        _safe_ad_exit(0)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AmazingData SZSE L1 snapshot downloader (掘金-mapped tick fea)",
    )
    parser.add_argument("mode", choices=["morning", "daily"],
                        help="morning=09:15-11:30; daily=09:15-11:30 + 13:00-15:00")
    parser.add_argument("--date", help="single date YYYYMMDD or YYYY-MM-DD")
    parser.add_argument("--start", default=None, help=f"historical start (default {DEFAULT_START})")
    parser.add_argument("--end", default=None, help=f"historical end (default {DEFAULT_END})")
    parser.add_argument("--fea-dir", default=DEFAULT_FEA_ROOT,
                        help="daily fea output directory")
    parser.add_argument("--work-dir", default=DEFAULT_WORK_ROOT,
                        help="temporary staging root")
    parser.add_argument("--ad-local-dir", default=DEFAULT_AD_LOCAL,
                        help="shared AmazingData hist_code_list cache (1d/5m/tick)")
    parser.add_argument("--symbols", help="comma-separated symbols, mainly for smoke tests")
    parser.add_argument("--test-symbols", type=int, default=None,
                        help="use only the first N universe symbols")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="symbols per query_snapshot call (default 80)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="do not rewrite existing per-day fea files")
    parser.add_argument("--creds", default=DEFAULT_CREDS,
                        help="AmazingData credentials file")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if not args.date and args.start is None:
        parser.error("tick downloader requires --date or --start/--end")
    try:
        _safe_ad_exit(run(args))
    except Exception:
        logging.exception("FAILED")
        _safe_ad_exit(1)


if __name__ == "__main__":
    main()
