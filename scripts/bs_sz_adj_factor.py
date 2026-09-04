#!/usr/bin/env python3
"""Build daily SZSE causal adjustment-factor panels from Baostock.

Output follows the raw_data/1d convention of one compressed Feather panel per
trading day:
    data/raw_data_old/adj_factor/fea/sz_daily_YYYYMMDD.fea

Each panel has ``symbol``, ``adj_factor_bwd``, ``adj_factor_bwd_acc`` and
``created_at``.  The cumulative factor is Baostock's ``backAdjustFactor`` (not
the dynamic forward factor), so an adjusted price is:

    adjusted_price = raw_price * adj_factor_bwd_acc

Baostock returns only sparse ex-right/ex-dividend event rows.  This script
persists those rows in ``_meta/events.parquet`` and forward-fills them into
one panel per trading day.  A first run queries each stock back to 1990; later
daily runs query only a small revision window, while newly seen symbols still
receive a full-history query.

Examples:
    # Historical backfill
    python3 scripts/bs_sz_adj_factor.py --start 2021-01-01 --end 2026-08-14

    # Daily job, after Baostock publishes factors at about 18:00
    python3 scripts/bs_sz_adj_factor.py --date 2026-08-14
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import baostock as bs
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_START = "2020-01-01"
DEFAULT_END = date.today().isoformat()
FACTOR_HISTORY_START = "1990-01-01"
DEFAULT_FEA_ROOT = PROJECT_ROOT / "data/raw_data_old/adj_factor/fea"
DEFAULT_REVISION_DAYS = 7
DEFAULT_SLEEP_SECONDS = 0.0
RETRY_BASE_SECONDS = 1.0
MAX_RETRIES = 3

EVENT_COLUMNS = ["code", "date", "back_adjust_factor"]
OUTPUT_COLUMNS = ["symbol", "adj_factor_bwd", "adj_factor_bwd_acc", "created_at"]


def parse_date(value: str) -> str:
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid date {value!r}") from exc


def date_tag(value: str) -> str:
    return parse_date(value).replace("-", "")


def baostock_to_symbol(code: str) -> str:
    code = str(code).strip().lower()
    if code.startswith("sz."):
        return f"SZSE.{code.split('.', 1)[1]}"
    raise ValueError(f"expected Baostock SZSE code, got {code!r}")


def normalize_baostock_code(code: str) -> str:
    value = str(code).strip()
    upper = value.upper()
    if upper.startswith("SZSE."):
        return f"sz.{upper.split('.', 1)[1]}"
    if value.lower().startswith("sz."):
        return value.lower()
    raise ValueError(f"expected sz.000001 or SZSE.000001, got {code!r}")


def is_sz_stock(code: str) -> bool:
    code = str(code).lower()
    if not code.startswith("sz."):
        return False
    number = code.split(".", 1)[1]
    return number.startswith(("000", "001", "002", "003", "300", "301", "302"))


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("bs_sz_adj_factor")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in (
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def ensure_login() -> None:
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {result.error_code} {result.error_msg}")


def collect_rows(result: Any, operation: str) -> list[list[str]]:
    if result.error_code != "0":
        raise RuntimeError(f"{operation} failed: {result.error_code} {result.error_msg}")
    rows: list[list[str]] = []
    while result.next():
        rows.append(result.get_row_data())
    return rows


def trading_days(start: str, end: str) -> list[str]:
    result = bs.query_trade_dates(start_date=start, end_date=end)
    rows = collect_rows(result, "query_trade_dates")
    return [parse_date(row[0]) for row in rows if len(row) > 1 and row[1] == "1"]


def list_sz_stocks(day: str) -> list[str]:
    result = bs.query_all_stock(day=day)
    rows = collect_rows(result, f"query_all_stock({day})")
    return sorted({row[0].lower() for row in rows if row and is_sz_stock(row[0])})


def get_universe(target_days: list[str], requested_symbols: str | None, logger: logging.Logger) -> list[str]:
    if requested_symbols:
        symbols = sorted({
            normalize_baostock_code(symbol)
            for symbol in requested_symbols.split(",")
            if symbol.strip()
        })
        if not symbols:
            raise ValueError("--symbols did not contain any valid SZSE symbols")
        return symbols

    by_year: dict[int, str] = {}
    for day in target_days:
        by_year.setdefault(int(day[:4]), day)
    query_days = sorted(set(by_year.values()) | {target_days[-1]})
    symbols: set[str] = set()
    for day in query_days:
        current = list_sz_stocks(day)
        symbols.update(current)
        logger.info("universe date=%s symbols=%d union=%d", day, len(current), len(symbols))
    if not symbols:
        raise RuntimeError("Baostock returned an empty Shenzhen stock universe")
    return sorted(symbols)


def empty_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": pd.Series(dtype="string"),
            "date": pd.Series(dtype="string"),
            "back_adjust_factor": pd.Series(dtype="float64"),
        }
    )


def load_events(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return empty_events()
    frame = pd.read_parquet(path)
    missing = set(EVENT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"event cache {path} missing columns: {sorted(missing)}")
    out = frame[EVENT_COLUMNS].copy()
    out["code"] = out["code"].astype(str).str.lower()
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.strftime("%Y-%m-%d")
    out["back_adjust_factor"] = pd.to_numeric(out["back_adjust_factor"], errors="coerce")
    out = out.dropna(subset=EVENT_COLUMNS)
    if (out["back_adjust_factor"] <= 0).any():
        raise ValueError(f"event cache {path} has non-positive back-adjustment factors")
    return out.drop_duplicates(["code", "date"], keep="last").sort_values(EVENT_COLUMNS[:2]).reset_index(drop=True)


def write_events(frame: pd.DataFrame, path: Path) -> None:
    out = frame[EVENT_COLUMNS].sort_values(["code", "date"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(path)


def fetch_events(code: str, start: str, end: str) -> pd.DataFrame:
    result = bs.query_adjust_factor(code=code, start_date=start, end_date=end)
    rows = collect_rows(result, f"query_adjust_factor({code})")
    if not rows:
        return empty_events()
    raw = pd.DataFrame(rows, columns=result.fields)
    required = {"dividOperateDate", "backAdjustFactor"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Baostock factor response missing fields: {sorted(missing)}")
    out = pd.DataFrame(
        {
            "code": code,
            "date": pd.to_datetime(raw["dividOperateDate"], errors="raise").dt.strftime("%Y-%m-%d"),
            "back_adjust_factor": pd.to_numeric(raw["backAdjustFactor"], errors="coerce"),
        }
    ).dropna(subset=EVENT_COLUMNS)
    if (out["back_adjust_factor"] <= 0).any():
        raise ValueError(f"{code} returned non-positive back-adjustment factors")
    return out.drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"fully_synced_symbols": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid state file {path}") from exc
    if not isinstance(payload.get("fully_synced_symbols", []), list):
        raise ValueError(f"invalid fully_synced_symbols in {path}")
    return payload


def write_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def refresh_events(
    *,
    symbols: list[str],
    existing: pd.DataFrame,
    previously_synced: set[str],
    request_start: str,
    end: str,
    revision_days: int,
    sleep_seconds: float,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, set[str]]:
    revision_start = max(
        FACTOR_HISTORY_START,
        (pd.Timestamp(request_start) - timedelta(days=revision_days)).strftime("%Y-%m-%d"),
    )
    frames = [existing]
    synced = set(previously_synced)
    for index, code in enumerate(symbols, 1):
        start = revision_start if code in previously_synced else FACTOR_HISTORY_START
        error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                fresh = fetch_events(code, start, end)
                frames.append(fresh)
                synced.add(code)
                error = None
                break
            except Exception as exc:  # Baostock exposes errors as API result strings.
                error = exc
                if attempt < MAX_RETRIES:
                    wait = RETRY_BASE_SECONDS * (2 ** (attempt - 1))
                    logger.warning("retry code=%s attempt=%d wait=%.1fs: %s", code, attempt, wait, exc)
                    time.sleep(wait)
                    bs.logout()
                    ensure_login()
        if error is not None:
            raise RuntimeError(f"failed to fetch factors for {code}: {error}") from error
        if sleep_seconds:
            time.sleep(sleep_seconds)
        if index % 100 == 0 or index == len(symbols):
            logger.info("factor fetch progress=%d/%d", index, len(symbols))

    merged = pd.concat(frames, ignore_index=True)
    merged = (
        merged.drop_duplicates(["code", "date"], keep="last")
        .sort_values(["code", "date"])
        .reset_index(drop=True)
    )
    return merged, synced


def build_day_frame(events: pd.DataFrame, symbols: list[str], day: str) -> pd.DataFrame:
    latest = (
        events.loc[events["date"] <= day]
        .sort_values(["code", "date"])
        .drop_duplicates("code", keep="last")
        .set_index("code")["back_adjust_factor"]
    )
    previous = (
        events.loc[events["date"] < day]
        .sort_values(["code", "date"])
        .drop_duplicates("code", keep="last")
        .set_index("code")["back_adjust_factor"]
    )
    codes = pd.Series(symbols, name="code", dtype="string")
    cumulative = codes.map(latest).fillna(1.0).astype("float64")
    prior_cumulative = codes.map(previous).fillna(cumulative).astype("float64")
    daily = (cumulative / prior_cumulative).astype("float64")
    created_at = pd.Series(
        pd.Timestamp(day).tz_localize("Asia/Shanghai"),
        index=range(len(codes)),
        name="created_at",
    )
    return pd.DataFrame(
        {
            "symbol": codes.map(baostock_to_symbol).astype(str),
            "adj_factor_bwd": daily,
            "adj_factor_bwd_acc": cumulative,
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
    feather.write_feather(table, tmp, compression="zstd")
    tmp.replace(path)


def run(args: argparse.Namespace) -> int:
    if args.date:
        start = end = parse_date(args.date)
    else:
        start = parse_date(args.start)
        end = parse_date(args.end)
    if start > end:
        raise ValueError(f"start date {start} is after end date {end}")

    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    logger = setup_logger(meta_root / "bs_sz_adj_factor.log")
    started_at = time.perf_counter()
    ensure_login()
    try:
        days = trading_days(start, end)
        if not days:
            raise RuntimeError(f"no trading days in [{start}, {end}]")
        symbols = get_universe(days, args.symbols, logger)
        target_days = [
            day
            for day in days
            if args.force or not args.skip_existing or not (fea_root / f"sz_daily_{date_tag(day)}.fea").is_file()
        ]
        logger.info(
            "START start=%s end=%s trading_days=%d target_days=%d symbols=%d "
            "revision_days=%d sleep_seconds=%.3f",
            start,
            end,
            len(days),
            len(target_days),
            len(symbols),
            args.revision_days,
            args.sleep_seconds,
        )

        event_path = meta_root / "events.parquet"
        state_path = meta_root / "state.json"
        state = load_state(state_path)
        events, synced = refresh_events(
            symbols=symbols,
            existing=load_events(event_path),
            previously_synced=set(state["fully_synced_symbols"]),
            request_start=start,
            end=end,
            revision_days=args.revision_days,
            sleep_seconds=args.sleep_seconds,
            logger=logger,
        )
        write_events(events, event_path)

        written: dict[str, dict[str, int | str]] = {}
        for day in target_days:
            output = fea_root / f"sz_daily_{date_tag(day)}.fea"
            frame = build_day_frame(events, symbols, day)
            write_daily_fea(frame, output)
            written[day] = {"rows": len(frame), "path": str(output)}
            logger.info("WRITE day=%s rows=%d -> %s", day, len(frame), output)

        state.update(
            {
                "fully_synced_symbols": sorted(synced),
                "factor_history_start": FACTOR_HISTORY_START,
                "last_update_end": end,
                "updated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
            }
        )
        write_state(state_path, state)
        summary = {
            "start": start,
            "end": end,
            "trading_days": len(days),
            "target_days": len(target_days),
            "symbols": len(symbols),
            "event_rows": len(events),
            "written": written,
            "elapsed_seconds": round(time.perf_counter() - started_at, 1),
        }
        (meta_root / "last_run.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("DONE outputs=%d events=%d elapsed=%.1fs", len(written), len(events), summary["elapsed_seconds"])
        return 0
    finally:
        bs.logout()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Baostock SZSE daily backward-adjustment factors")
    dates = parser.add_mutually_exclusive_group(required=False)
    dates.add_argument("--date", help="single update date (YYYYMMDD or YYYY-MM-DD)")
    dates.add_argument("--start", default=DEFAULT_START, help=f"historical start (default {DEFAULT_START})")
    parser.add_argument("--end", default=DEFAULT_END, help=f"historical end (default {DEFAULT_END})")
    parser.add_argument("--fea-dir", default=str(DEFAULT_FEA_ROOT))
    parser.add_argument("--symbols", help="comma-separated Baostock or GM SZSE symbols, for a smoke test")
    parser.add_argument("--revision-days", type=int, default=DEFAULT_REVISION_DAYS,
                        help="calendar days re-queried on incremental runs")
    parser.add_argument("--sleep-seconds", type=float, default=DEFAULT_SLEEP_SECONDS,
                        help="optional delay between Baostock requests (default: 0)")
    parser.add_argument("--skip-existing", action="store_true", help="do not rewrite existing daily files")
    parser.add_argument("--force", action="store_true", help="explicitly rewrite existing requested files")
    args = parser.parse_args()
    if args.revision_days < 0:
        parser.error("--revision-days must be non-negative")
    if args.sleep_seconds < 0:
        parser.error("--sleep-seconds must be non-negative")
    try:
        raise SystemExit(run(args))
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
