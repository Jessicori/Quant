#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AmazingData (星耀数智) SZSE daily K-line downloader.

Modes:
  morning  pull the current day's partial daily bar at noon
           -> data/raw_data/1d/fea/sz_morning_{date}.fea
  daily    pull complete daily bars in the evening, or historical bars
           -> data/raw_data/1d/fea/sz_daily_{date}.fea

Output schema matches existing GM/BS 1d fea:
  symbol, open, high, low, close, volume, amount, created_at
with large_string/float64/int64/timestamp[us,+08:00], zstd compression.

Bars are unadjusted. created_at is midnight Asia/Shanghai of the trade date.
Symbols are written as SZSE.000001 (same as 掘金).

Credentials: AD_USERNAME / AD_PASSWORD / AD_HOST / AD_PORT, or
data/ad_credentials.txt, or --creds. Single-login account.

Example:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/scripts/xy_sz_1d.py daily --date 2026-09-01
  python3 scripts/xy_sz_1d.py morning --date 2026-09-02
  python3 scripts/xy_sz_1d.py daily --start 2020-01-01 --end 2026-09-01 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_bs5m_daily_fea import FEA_COLUMNS, verify_fea_file, write_fea  # noqa: E402

try:
    import AmazingData as ad
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "AmazingData is not installed in this Python. "
        "Use /home/wzw/Quant/fresearch/alphagen/.venv/bin/python"
    ) from exc

DEFAULT_START = "2020-01-01"
DEFAULT_END = date.today().isoformat()
DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data/1d/fea"
DEFAULT_WORK_ROOT = "/home/wzw/Quant/data/raw_data/1d"
DEFAULT_AD_LOCAL = "/home/wzw/Quant/data/raw_data/1d/_ad_local_data"
DEFAULT_CREDS = "/home/wzw/Quant/data/ad_credentials.txt"
MAX_RETRIES, RETRY_BASE_SEC = 8, 2.0
DEFAULT_BATCH_SIZE = 3000
RECONNECT_ERRORS = (
    "timeout",
    "Timeout",
    "timed out",
    "Connection",
    "connection",
    "Broken pipe",
    "temporarily unavailable",
    "Network",
    "network",
)

MODES = {
    "morning": {"fea_prefix": "sz_morning"},
    "daily": {"fea_prefix": "sz_daily"},
}


def setup_logging(log_path: Path, name: str = "xy_1d") -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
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


def date_int(value: str) -> int:
    return int(date_tag(value))


def to_ad_code(sym: str) -> str:
    s = str(sym).strip().upper()
    if s.startswith("SZSE."):
        return f"{s.split('.', 1)[1]}.SZ"
    if s.startswith("SZ."):
        return f"{s.split('.', 1)[1]}.SZ"
    if s.endswith(".SZ") and s.split(".", 1)[0].isdigit():
        return f"{s.split('.', 1)[0]}.SZ"
    if s.isdigit() and len(s) == 6:
        return f"{s}.SZ"
    raise ValueError(f"unsupported symbol: {sym!r}")


def to_gm_symbol(code: str) -> str:
    return f"SZSE.{str(code).split('.', 1)[0]}"


def load_creds(path: str | None) -> dict[str, str]:
    creds: dict[str, str] = {}
    for key in ("AD_USERNAME", "AD_PASSWORD", "AD_HOST", "AD_PORT"):
        val = (os.environ.get(key) or "").strip()
        if val:
            creds[key] = val
    cred_path = Path(path or DEFAULT_CREDS)
    if cred_path.is_file():
        for line in cred_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key in ("AD_USERNAME", "AD_PASSWORD", "AD_HOST", "AD_PORT") and key not in creds:
                creds[key] = value.strip()
    missing = [k for k in ("AD_USERNAME", "AD_PASSWORD", "AD_HOST", "AD_PORT") if not creds.get(k)]
    if missing:
        raise RuntimeError(
            f"missing AmazingData credentials {missing}; "
            f"set env or write {DEFAULT_CREDS}"
        )
    return creds


def is_transient(exc: BaseException) -> bool:
    text = str(exc)
    return any(token in text for token in RECONNECT_ERRORS)


def unwrap_kline(raw) -> pd.DataFrame:
    """Flatten query_kline dict (code->df or date->{code:df}) into one frame."""
    if not isinstance(raw, dict) or not raw:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []

    def _append(code, df):
        if df is None or len(df) == 0:
            return
        part = df.copy()
        if "code" not in part.columns:
            part.insert(0, "code", code)
        frames.append(part)

    first = next(iter(raw.values()))
    if isinstance(first, pd.DataFrame):
        for code, df in raw.items():
            _append(code, df)
    else:
        for value in raw.values():
            if isinstance(value, dict):
                for code, df in value.items():
                    _append(code, df)
            elif isinstance(value, pd.DataFrame):
                frames.append(value.copy())
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def normalize_daily_bars(raw: pd.DataFrame | None, wanted_dates: set[str]) -> pd.DataFrame:
    empty = pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"])
    if raw is None or len(raw) == 0:
        return empty
    required = {"open", "high", "low", "close", "volume", "amount"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"AmazingData daily response missing columns: {sorted(missing)}")
    if "code" not in raw.columns:
        raise ValueError("AmazingData daily response missing code")

    if "kline_time" in raw.columns:
        ts = pd.to_datetime(raw["kline_time"], utc=False)
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("Asia/Shanghai")
        trade_date = ts.dt.strftime("%Y-%m-%d")
    else:
        raise ValueError("AmazingData daily response missing kline_time")

    keep = trade_date.isin(wanted_dates)
    if not keep.any():
        return empty

    out = raw.loc[keep].copy()
    trade_date = trade_date.loc[keep]
    created = pd.to_datetime(trade_date, format="%Y-%m-%d").dt.tz_localize("Asia/Shanghai")
    result = pd.DataFrame({
        "symbol": out["code"].map(to_gm_symbol).astype(str).to_numpy(),
        "open": pd.to_numeric(out["open"], errors="coerce").astype("float64").to_numpy(),
        "high": pd.to_numeric(out["high"], errors="coerce").astype("float64").to_numpy(),
        "low": pd.to_numeric(out["low"], errors="coerce").astype("float64").to_numpy(),
        "close": pd.to_numeric(out["close"], errors="coerce").astype("float64").to_numpy(),
        "volume": pd.to_numeric(out["volume"], errors="coerce").fillna(0).round().astype("int64").to_numpy(),
        "amount": pd.to_numeric(out["amount"], errors="coerce").astype("float64").to_numpy(),
        "created_at": created,
        "trade_date": trade_date.to_numpy(),
    })
    result = result.dropna(subset=["open", "high", "low", "close", "amount"])
    result = result.drop_duplicates(["symbol", "trade_date"], keep="last")
    return result.reset_index(drop=True)


def calendar_days(base: ad.BaseData, start: str, end: str) -> list[str]:
    raw = base.get_calendar()
    start_i, end_i = date_int(start), date_int(end)
    days = []
    for item in raw:
        text = str(item).replace("-", "")[:8]
        if not text.isdigit():
            continue
        value = int(text)
        if start_i <= value <= end_i:
            days.append(f"{text[:4]}-{text[4:6]}-{text[6:]}")
    return sorted(set(days))


def get_sz_symbols_for_period(
    base: ad.BaseData,
    start: str,
    end: str,
    local_path: Path,
    logger: logging.Logger,
) -> list[str]:
    """Union historical SZ_A and the latest code table, as GM unions yearly pools."""
    symbols: set[str] = set()
    local_path.mkdir(parents=True, exist_ok=True)
    try:
        hist = base.get_hist_code_list(
            security_type="SZ_A",
            start_date=date_int(start),
            end_date=date_int(end),
            local_path=str(local_path) + os.sep,
        )
        if hist:
            symbols.update(str(code) for code in hist)
            logger.info("hist SZ_A start=%s end=%s count=%d", start, end, len(hist))
    except Exception as exc:
        logger.warning("hist_code_list failed: %s", exc)
    try:
        latest = base.get_code_list(security_type="SZ_A")
        if latest:
            symbols.update(str(code) for code in latest)
            logger.info("latest SZ_A count=%d union=%d", len(latest), len(symbols))
    except Exception as exc:
        logger.warning("code_list failed: %s", exc)
    codes = sorted(code for code in symbols if str(code).upper().endswith(".SZ"))
    if not codes:
        raise RuntimeError("AmazingData returned empty SZ_A universe")
    return codes


def fetch_batch(
    md: ad.MarketData,
    codes: list[str],
    start: str,
    end: str,
    wanted_dates: set[str],
    logger: logging.Logger,
    stats: dict,
) -> tuple[pd.DataFrame, float, str | None]:
    started = time.perf_counter()
    last_error = None
    period = ad.constant.Period.day.value
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = md.query_kline(
                codes,
                begin_date=date_int(start),
                end_date=date_int(end),
                period=period,
            )
            frame = normalize_daily_bars(unwrap_kline(raw), wanted_dates)
            return frame, time.perf_counter() - started, None
        except Exception as exc:
            last_error = str(exc)
            if not is_transient(exc) or attempt == MAX_RETRIES:
                return (
                    pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"]),
                    time.perf_counter() - started,
                    last_error,
                )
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
    return (
        pd.DataFrame(columns=FEA_COLUMNS + ["trade_date"]),
        time.perf_counter() - started,
        last_error,
    )


def existing_output(fea_root: Path, prefix: str, day: str) -> Path:
    return fea_root / f"{prefix}_{date_tag(day)}.fea"


def drop_morning_after_daily(fea_root: Path, day: str, logger: logging.Logger) -> None:
    """Daily 5m/tick panels contain the morning session; do not keep both files."""
    morning = existing_output(fea_root, "sz_morning", day)
    if morning.is_file():
        morning.unlink()
        logger.info("DROP morning after daily %s -> %s", day, morning)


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


def login_ad(creds: dict[str, str], logger: logging.Logger):
    ad.login(
        username=creds["AD_USERNAME"],
        password=creds["AD_PASSWORD"],
        host=creds["AD_HOST"],
        port=int(creds["AD_PORT"]),
    )
    logger.info("login host=%s port=%s user=%s",
                creds["AD_HOST"], creds["AD_PORT"], creds["AD_USERNAME"])
    base = ad.BaseData()
    calendar = base.get_calendar()
    return base, ad.MarketData(calendar)


def _safe_ad_exit(code: int = 0) -> None:
    """Avoid tgw SIGSEGV during interpreter teardown after a successful run.

    The native SDK often dumps core when Python destroys BaseData/MarketData
    or when the process then calls exit(). os._exit skips those destructors.
    Call this only after tmp dirs are already cleaned up.
    """
    try:
        logging.shutdown()
    except Exception:
        pass
    os._exit(int(code))


def run(args: argparse.Namespace) -> int:
    mode = MODES[args.mode]
    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    log_path = meta_root / f"xy_{args.mode}_1d.log"
    state_path = meta_root / f"xy_{args.mode}_1d_state.json"
    work_root = Path(args.work_dir).resolve()
    tmp_root = work_root / f".tmp_xy_{args.mode}_1d"
    local_path = Path(args.ad_local_dir).resolve()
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

    if args.mode == "morning" and not args.date:
        raise ValueError("morning mode requires --date; use it at noon for today's partial daily bar")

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

    logger.info("START mode=%s start=%s end=%s days=%d fea=%s",
                args.mode, start, end, len(requested_days), fea_root)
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
        logger.info("symbols=%d batch_size=%d", len(codes), args.batch_size)

        wanted_dates = set(target_days)
        pull_start, pull_end = target_days[0], target_days[-1]
        batches = [
            codes[i:i + args.batch_size]
            for i in range(0, len(codes), args.batch_size)
        ]
        for batch_no, batch in enumerate(batches, 1):
            frame, elapsed, error = fetch_batch(
                md, batch, pull_start, pull_end, wanted_dates, logger, stats,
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
                logger.warning("EMPTY %s: no AmazingData daily rows", day)
        summary = {
            "mode": args.mode,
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
        description="AmazingData SZSE daily K downloader: morning partial or daily full",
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
