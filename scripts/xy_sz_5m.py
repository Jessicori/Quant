#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AmazingData (星耀数智) SZSE 5-minute K-line downloader.

Modes:
  morning  09:35-11:30 eob (24 bars)
           -> data/raw_data/5m/fea/sz_morning_{date}.fea
  daily    09:35-11:30 + 13:05-15:00 eob (48 bars)
           -> data/raw_data/5m/fea/sz_daily_{date}.fea
           (deletes sz_morning_{date}.fea for the same day)

AmazingData min5 ``kline_time`` is bar start. created_at is eob:
  created_at = kline_time + 5 minutes
so 09:30/14:55 become 09:35/15:00, matching 掘金 / BS 5m fea.

Schema matches existing 5m fea:
  symbol, open, high, low, close, volume, amount, created_at
with large_string/float64/int64/timestamp[us,+08:00], zstd compression.

No-trade bars are forward-filled from the previous close
(O=H=L=C=prev close, volume=amount=0), same as gm_sz_morning_5m.py.
Leading empty bars and all-day halted names are not invented.

Example:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/scripts/xy_sz_5m.py daily --date 2026-09-01
  python3 scripts/xy_sz_5m.py morning --date 2026-09-02
  python3 scripts/xy_sz_5m.py daily --start 2020-01-01 --end 2026-09-01 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_bs5m_daily_fea import FEA_COLUMNS, verify_fea_file, write_fea  # noqa: E402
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

DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data/5m/fea"
DEFAULT_WORK_ROOT = "/home/wzw/Quant/data/raw_data/5m"
DEFAULT_BATCH_SIZE = 400

MODES = {
    "morning": {"fea_prefix": "sz_morning", "begin_time": 900, "end_time": 1130},
    "daily": {"fea_prefix": "sz_daily", "begin_time": 900, "end_time": 1500},
}


def bar_clocks(mode: str) -> list[str]:
    """A-share 5m eob grid used by existing raw_data/5m/fea files (ordered)."""

    def _range(start: str, end: str) -> list[str]:
        t = datetime.strptime(start, "%H:%M:%S")
        stop = datetime.strptime(end, "%H:%M:%S")
        out = []
        while t <= stop:
            out.append(t.strftime("%H:%M:%S"))
            t += timedelta(minutes=5)
        return out

    morning = _range("09:35:00", "11:30:00")
    if mode == "morning":
        return morning
    return morning + _range("13:05:00", "15:00:00")


def fill_missing_bars(df: pd.DataFrame, clock_grid: list[str]) -> pd.DataFrame:
    """Forward-fill omitted no-trade 5m bars to match GM/BS empty-bar layout."""
    if df is None or len(df) == 0:
        empty = pd.DataFrame(columns=FEA_COLUMNS)
        empty.attrs["n_filled"] = 0
        return empty
    clock_grid = list(clock_grid)
    if not clock_grid:
        out = df.reset_index(drop=True)
        out.attrs["n_filled"] = 0
        return out
    frames = []
    n_filled = 0
    for sym, group in df.groupby("symbol", sort=False):
        group = group.sort_values("created_at").drop_duplicates("created_at", keep="last")
        if group.empty:
            continue
        base = pd.Timestamp(group["created_at"].iloc[0])
        full_idx = pd.DatetimeIndex(
            [
                base.replace(
                    hour=int(clock[:2]),
                    minute=int(clock[3:5]),
                    second=int(clock[6:8]),
                    microsecond=0,
                )
                for clock in clock_grid
            ],
            name="created_at",
        )
        aligned = group.set_index("created_at").reindex(full_idx)
        first = aligned["close"].first_valid_index()
        if first is None:
            continue
        aligned = aligned.loc[first:]
        missing = aligned["close"].isna()
        n_filled += int(missing.sum())
        px = aligned["close"].ffill()
        aligned["close"] = px
        aligned["open"] = aligned["open"].where(~missing, px)
        aligned["high"] = aligned["high"].where(~missing, px)
        aligned["low"] = aligned["low"].where(~missing, px)
        aligned["volume"] = aligned["volume"].fillna(0).round().astype("int64")
        aligned["amount"] = aligned["amount"].fillna(0.0).astype("float64")
        aligned["symbol"] = str(sym)
        frames.append(aligned.reset_index())
    if not frames:
        empty = pd.DataFrame(columns=FEA_COLUMNS)
        empty.attrs["n_filled"] = 0
        return empty
    out = pd.concat(frames, ignore_index=True)[FEA_COLUMNS]
    out.attrs["n_filled"] = n_filled
    return out


def normalize_5m_bars(
    raw: pd.DataFrame | None,
    wanted_dates: set[str],
    keep_clocks: set[str],
) -> pd.DataFrame:
    empty = pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"])
    if raw is None or len(raw) == 0:
        return empty
    required = {"open", "high", "low", "close", "volume", "amount"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"AmazingData 5m response missing columns: {sorted(missing)}")
    if "code" not in raw.columns:
        raise ValueError("AmazingData 5m response missing code")
    if "kline_time" not in raw.columns:
        raise ValueError("AmazingData 5m response missing kline_time")

    ts = pd.to_datetime(raw["kline_time"], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Shanghai")
    else:
        ts = ts.dt.tz_convert("Asia/Shanghai")
    ts_eob = ts + pd.Timedelta(minutes=5)
    trade_date = ts_eob.dt.strftime("%Y-%m-%d")
    clock = ts_eob.dt.strftime("%H:%M:%S")
    keep = trade_date.isin(wanted_dates) & clock.isin(keep_clocks)
    if not keep.any():
        return empty

    out = raw.loc[keep].copy()
    result = pd.DataFrame({
        "symbol": out["code"].map(to_gm_symbol).astype(str).to_numpy(),
        "open": pd.to_numeric(out["open"], errors="coerce").astype("float64").to_numpy(),
        "high": pd.to_numeric(out["high"], errors="coerce").astype("float64").to_numpy(),
        "low": pd.to_numeric(out["low"], errors="coerce").astype("float64").to_numpy(),
        "close": pd.to_numeric(out["close"], errors="coerce").astype("float64").to_numpy(),
        "volume": pd.to_numeric(out["volume"], errors="coerce").fillna(0).round().astype("int64").to_numpy(),
        "amount": pd.to_numeric(out["amount"], errors="coerce").astype("float64").to_numpy(),
        "created_at": ts_eob.loc[keep],
        "trade_date": trade_date.loc[keep].to_numpy(),
    })
    result = result.dropna(subset=["open", "high", "low", "close", "amount"])
    result = result.drop_duplicates(["symbol", "created_at"], keep="last")
    return result.reset_index(drop=True)


def fetch_batch(
    md: ad.MarketData,
    codes: list[str],
    start: str,
    end: str,
    wanted_dates: set[str],
    keep_clocks: set[str],
    begin_time: int,
    end_time: int,
    logger: logging.Logger,
    stats: dict,
) -> tuple[pd.DataFrame, float, str | None]:
    started = time.perf_counter()
    last_error = None
    period = ad.constant.Period.min5.value
    empty = pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"])
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = md.query_kline(
                codes,
                begin_date=date_int(start),
                end_date=date_int(end),
                period=period,
                begin_time=begin_time,
                end_time=end_time,
            )
            frame = normalize_5m_bars(unwrap_kline(raw), wanted_dates, keep_clocks)
            return frame, time.perf_counter() - started, None
        except Exception as exc:
            last_error = str(exc)
            if not is_transient(exc) or attempt == MAX_RETRIES:
                return empty, time.perf_counter() - started, last_error
            stats["disconnects"] += 1
            stats["disconnect_reasons"].append(
                f"batch={len(codes)} attempt={attempt}: {exc}"
            )
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning(
                "retry batch=%d attempt=%d wait=%.1fs: %s",
                len(codes), attempt, wait, exc,
            )
            time.sleep(wait)
    return empty, time.perf_counter() - started, last_error


def write_day_from_parts(
    day: str,
    part_files: list[Path],
    output: Path,
    clock_grid: list[str],
    logger: logging.Logger,
) -> dict:
    frames = [pd.read_parquet(path) for path in part_files]
    if not frames:
        return {"status": "empty", "rows": 0, "symbols": 0, "n_filled": 0, "path": str(output)}
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(["symbol", "created_at"], keep="last")
    merged = fill_missing_bars(merged[FEA_COLUMNS], clock_grid)
    n_filled = int(merged.attrs.get("n_filled", 0))
    if merged.empty:
        return {"status": "empty", "rows": 0, "symbols": 0, "n_filled": n_filled, "path": str(output)}
    write_fea(merged, output)
    verify_fea_file(output)
    result = {
        "status": "ok",
        "rows": int(len(merged)),
        "symbols": int(merged["symbol"].nunique()),
        "n_filled": n_filled,
        "path": str(output),
    }
    logger.info(
        "WRITE %s rows=%d symbols=%d filled=%d -> %s",
        day, result["rows"], result["symbols"], n_filled, output,
    )
    return result


def run(args: argparse.Namespace) -> int:
    mode = MODES[args.mode]
    clock_grid = bar_clocks(args.mode)
    keep_clocks = set(clock_grid)
    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    log_path = meta_root / f"xy_{args.mode}_5m.log"
    state_path = meta_root / f"xy_{args.mode}_5m_state.json"
    work_root = Path(args.work_dir).resolve()
    tmp_root = work_root / f".tmp_xy_{args.mode}_5m"
    local_path = Path(args.ad_local_dir).resolve()
    logger = setup_logging(log_path, name="xy_5m")
    stats = {
        "disconnects": 0,
        "disconnect_reasons": [],
        "batches_ok": 0,
        "batches_err": 0,
        "rows": 0,
        "per_batch_sec": [],
        "n_eob_clocks": len(clock_grid),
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
        "START mode=%s eob_clocks=%d start=%s end=%s days=%d fea=%s",
        args.mode, len(clock_grid), start, end, len(requested_days), fea_root,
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
        logger.info("symbols=%d batch_size=%d begin_time=%d end_time=%d",
                    len(codes), args.batch_size, mode["begin_time"], mode["end_time"])

        wanted_dates = set(target_days)
        pull_start, pull_end = target_days[0], target_days[-1]
        batches = [
            codes[i:i + args.batch_size]
            for i in range(0, len(codes), args.batch_size)
        ]
        for batch_no, batch in enumerate(batches, 1):
            frame, elapsed, error = fetch_batch(
                md, batch, pull_start, pull_end, wanted_dates, keep_clocks,
                mode["begin_time"], mode["end_time"], logger, stats,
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
                day_stats[day] = write_day_from_parts(
                    day, parts, output, clock_grid, logger,
                )
            else:
                day_stats[day] = {
                    "status": "empty", "rows": 0, "symbols": 0,
                    "n_filled": 0, "path": str(output),
                }
                logger.warning("EMPTY %s: no AmazingData 5m rows", day)
            if args.mode == "daily" and day_stats[day].get("status") == "ok":
                drop_morning_after_daily(fea_root, day, logger)
        summary = {
            "mode": args.mode,
            "eob_clocks": clock_grid,
            "start": start,
            "end": end,
            "requested_days": len(requested_days),
            "target_days": len(target_days),
            "symbols": len(codes),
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
        ok = True
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    if ok:
        _safe_ad_exit(0)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AmazingData SZSE 5m K downloader (bar timestamp = kline_time + 5min eob)",
    )
    parser.add_argument("mode", choices=["morning", "daily"],
                        help="morning=09:35-11:30 eob; daily=full session 48 bars")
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
                        help="symbols per query_kline call")
    parser.add_argument("--skip-existing", action="store_true",
                        help="do not rewrite existing per-day fea files")
    parser.add_argument("--creds", default=DEFAULT_CREDS,
                        help="AmazingData credentials file")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    try:
        _safe_ad_exit(run(args))
    except Exception:
        logging.exception("FAILED")
        _safe_ad_exit(1)


if __name__ == "__main__":
    main()
