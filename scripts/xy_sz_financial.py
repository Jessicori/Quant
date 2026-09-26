#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AmazingData (星耀数智) SZSE Layer-0 financial downloader.

Modes:
  backfill  full reporting-period window (default 2018-01-01 .. this year)
            -> data/raw_data/financial/fea/{table}/{code}.parquet
            --merge appends into existing parquets (use this to add 2018-2019)
  daily     near-window check + incremental merge; most days write nothing

One parquet per stock per table. Updating 000001.SZ does not rewrite
other names. Empty 预告/快报 are recorded in _meta/coverage.json.

begin_date/end_date are reporting periods for the three statements,
express and notice; CHANGE_DATE for equity. Not trade dates.

Credentials: AD_USERNAME / AD_PASSWORD / AD_HOST / AD_PORT, or
data/ad_credentials.txt, or --creds. Single-login account.

Example:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    scripts/xy_sz_financial.py backfill --symbols 000001.SZ,000333.SZ
  python3 scripts/xy_sz_financial.py backfill --start 2018-01-01 --end 2019-12-31 --merge
  python3 scripts/xy_sz_financial.py daily --date 2026-09-16
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from xy_sz_1d import (  # noqa: E402
    DEFAULT_AD_LOCAL,
    DEFAULT_CREDS,
    MAX_RETRIES,
    RETRY_BASE_SEC,
    date_int,
    date_tag,
    get_sz_symbols_for_period,
    is_transient,
    load_creds,
    parse_date,
    setup_logging,
    to_ad_code,
    _safe_ad_exit,
)

try:
    import AmazingData as ad
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "AmazingData is not installed in this Python. "
        "Use /home/wzw/Quant/fresearch/alphagen/.venv/bin/python"
    ) from exc

DEFAULT_START = "2018-01-01"
DEFAULT_END = date.today().isoformat()
DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data/financial/fea"
DEFAULT_BATCH_SIZE = 80
DEFAULT_DAILY_BATCH_SIZE = 1000
EQUITY_LOOKBACK_DAYS = 90
KEY_STR_COLS = (
    "MARKET_CODE",
    "SECURITY_NAME",
    "STATEMENT_TYPE",
    "REPORT_TYPE",
    "REPORTING_PERIOD",
    "ANN_DATE",
    "ACTUAL_ANN_DATE",
    "CHANGE_DATE",
    "EX_CHANGE_DATE",
    "FIRST_ANN_DATE",
    "P_TYPECODE",
    "CURRENCY_CODE",
    "COMP_TYPE_CODE",
)


@dataclass(frozen=True)
class TableSpec:
    name: str
    method: str
    kind: str  # "dict" or "df"
    keys: tuple[str, ...]
    window: str  # "report" or "equity"


TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        "income", "get_income", "dict",
        ("MARKET_CODE", "REPORTING_PERIOD", "STATEMENT_TYPE", "ACTUAL_ANN_DATE"),
        "report",
    ),
    TableSpec(
        "balance_sheet", "get_balance_sheet", "dict",
        ("MARKET_CODE", "REPORTING_PERIOD", "STATEMENT_TYPE", "ACTUAL_ANN_DATE"),
        "report",
    ),
    TableSpec(
        "cash_flow", "get_cash_flow", "dict",
        ("MARKET_CODE", "REPORTING_PERIOD", "STATEMENT_TYPE", "ACTUAL_ANN_DATE"),
        "report",
    ),
    TableSpec(
        "equity_structure", "get_equity_structure", "df",
        ("MARKET_CODE", "CHANGE_DATE", "ANN_DATE"),
        "equity",
    ),
    TableSpec(
        "profit_notice", "get_profit_notice", "df",
        ("MARKET_CODE", "REPORTING_PERIOD", "ANN_DATE"),
        "report",
    ),
    TableSpec(
        "profit_express", "get_profit_express", "df",
        ("MARKET_CODE", "REPORTING_PERIOD", "ANN_DATE"),
        "report",
    ),
)
TABLE_BY_NAME = {spec.name: spec for spec in TABLES}


@contextmanager
def quiet_sdk():
    """Drop AmazingData's per-batch '利润表数据 下载完成' / retry prints.

    logging.StreamHandler already holds the original stdout object, so our
    INFO lines still show. SDK print() follows sys.stdout.
    """
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old


def login_financial(creds: dict[str, str], logger: logging.Logger):
    ad.login(
        username=creds["AD_USERNAME"],
        password=creds["AD_PASSWORD"],
        host=creds["AD_HOST"],
        port=int(creds["AD_PORT"]),
    )
    logger.info(
        "login host=%s port=%s user=%s",
        creds["AD_HOST"], creds["AD_PORT"], creds["AD_USERNAME"],
    )
    return ad.BaseData(), ad.InfoData()


def year_end_int(day: str) -> int:
    return int(parse_date(day)[:4] + "1231")


def prev_year_end_int(day: str) -> int:
    return (int(parse_date(day)[:4]) - 1) * 10000 + 1231


def shift_days(day: str, delta: int) -> str:
    value = datetime.strptime(parse_date(day), "%Y-%m-%d").date() + timedelta(days=delta)
    return value.isoformat()


def report_window(start: str, end: str) -> tuple[int, int]:
    return date_int(start), year_end_int(end)


def equity_window(start: str, end: str) -> tuple[int, int]:
    return date_int(start), date_int(end)


def daily_window(spec: TableSpec, task_day: str) -> tuple[int, int]:
    if spec.window == "equity":
        return date_int(shift_days(task_day, -EQUITY_LOOKBACK_DAYS)), date_int(task_day)
    return prev_year_end_int(task_day), year_end_int(task_day)


def as_str_code(value) -> str:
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


def stringify_key_cols(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df
    out = df.copy()
    for col in KEY_STR_COLS:
        if col in out.columns:
            out[col] = out[col].map(as_str_code).astype(str)
    return out


def unwrap_info(raw) -> pd.DataFrame:
    if raw is None:
        return pd.DataFrame()
    if isinstance(raw, pd.DataFrame):
        return raw.copy()
    if not isinstance(raw, dict) or not raw:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for code, df in raw.items():
        if df is None or len(df) == 0:
            continue
        part = df.copy()
        if "MARKET_CODE" not in part.columns:
            part.insert(0, "MARKET_CODE", code)
        frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def normalize_market_code(value) -> str:
    text = as_str_code(value)
    if not text:
        return ""
    try:
        return to_ad_code(text)
    except ValueError:
        return text.upper()


def group_by_code(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if df is None or df.empty or "MARKET_CODE" not in df.columns:
        return {}
    out = stringify_key_cols(df)
    out["MARKET_CODE"] = out["MARKET_CODE"].map(normalize_market_code)
    out = out[out["MARKET_CODE"] != ""]
    grouped: dict[str, pd.DataFrame] = {}
    for code, part in out.groupby("MARKET_CODE", sort=False):
        grouped[str(code)] = part.reset_index(drop=True)
    return grouped


def present_keys(df: pd.DataFrame, key_cols: tuple[str, ...]) -> set[tuple[str, ...]]:
    if df is None or df.empty:
        return set()
    work = stringify_key_cols(df)
    cols = []
    for col in key_cols:
        if col not in work.columns:
            work[col] = ""
        cols.append(col)
    rows = work[cols].itertuples(index=False, name=None)
    return {tuple(as_str_code(v) for v in row) for row in rows}


def sort_for_write(df: pd.DataFrame, key_cols: tuple[str, ...]) -> pd.DataFrame:
    work = stringify_key_cols(df)
    sort_cols = [c for c in key_cols if c in work.columns]
    if sort_cols:
        work = work.sort_values(sort_cols, kind="mergesort")
    return work.reset_index(drop=True)


def stock_path(fea_root: Path, table: str, code: str) -> Path:
    return fea_root / table / f"{code}.parquet"


def load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def coverage_empty(coverage: dict, table: str, code: str) -> bool:
    rec = coverage.get(table, {}).get(code)
    return bool(isinstance(rec, dict) and rec.get("empty"))


def mark_coverage(coverage: dict, table: str, code: str, rows: int) -> None:
    coverage.setdefault(table, {})[code] = {"rows": int(rows), "empty": int(rows) == 0}


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_parquet(path)


def read_parquet_keys(path: Path, key_cols: tuple[str, ...]) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, columns=list(key_cols))
    except Exception:
        return pd.read_parquet(path)


def merge_stock(
    local: pd.DataFrame,
    incoming: pd.DataFrame,
    key_cols: tuple[str, ...],
) -> pd.DataFrame:
    incoming = sort_for_write(incoming, key_cols)
    if incoming.empty:
        return sort_for_write(local, key_cols) if local is not None else incoming
    if local is None or local.empty:
        return incoming.drop_duplicates(list(key_cols), keep="last").reset_index(drop=True)
    local_n = sort_for_write(local, key_cols)
    cols = list(dict.fromkeys(list(local_n.columns) + list(incoming.columns)))
    merged = pd.concat(
        [local_n.reindex(columns=cols), incoming.reindex(columns=cols)],
        ignore_index=True,
    )
    merged = stringify_key_cols(merged)
    keys = [c for c in key_cols if c in merged.columns]
    merged = merged.drop_duplicates(keys, keep="last")
    return sort_for_write(merged, key_cols)


def fetch_raw(info: ad.InfoData, spec: TableSpec, codes: list[str], begin: int, end: int):
    fn = getattr(info, spec.method)
    with quiet_sdk():
        return fn(codes, begin_date=begin, end_date=end)


def fetch_table(
    info: ad.InfoData,
    spec: TableSpec,
    codes: list[str],
    begin: int,
    end: int,
    logger: logging.Logger,
    stats: dict,
) -> pd.DataFrame:
    if not codes:
        return pd.DataFrame()
    last_error = None
    started = time.perf_counter()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            frame = stringify_key_cols(unwrap_info(fetch_raw(info, spec, codes, begin, end)))
            stats["per_batch_sec"].append(round(time.perf_counter() - started, 3))
            stats["batches_ok"] += 1
            return frame
        except Exception as exc:
            last_error = str(exc)
            if not is_transient(exc) or attempt == MAX_RETRIES:
                break
            stats["disconnects"] += 1
            stats["disconnect_reasons"].append(
                f"{spec.name} n={len(codes)} attempt={attempt}: {exc}"
            )
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning(
                "retry table=%s n=%d attempt=%d wait=%.1fs: %s",
                spec.name, len(codes), attempt, wait, exc,
            )
            time.sleep(wait)
    if len(codes) > 1:
        logger.warning(
            "split table=%s n=%d after error: %s", spec.name, len(codes), last_error,
        )
        mid = max(1, len(codes) // 2)
        left = fetch_table(info, spec, codes[:mid], begin, end, logger, stats)
        right = fetch_table(info, spec, codes[mid:], begin, end, logger, stats)
        if left.empty:
            return right
        if right.empty:
            return left
        return pd.concat([left, right], ignore_index=True)
    stats["batches_err"] += 1
    raise RuntimeError(f"{spec.name} failed n={len(codes)}: {last_error}")


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def parse_tables(value: str | None) -> list[TableSpec]:
    if not value:
        return list(TABLES)
    names = []
    for raw in value.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in TABLE_BY_NAME:
            raise ValueError(f"unknown table {name!r}; choose from {list(TABLE_BY_NAME)}")
        names.append(TABLE_BY_NAME[name])
    if not names:
        raise ValueError("empty --tables")
    return names


def resolve_daily_universe(
    base: ad.BaseData,
    fea_root: Path,
    coverage: dict,
    logger: logging.Logger,
    task_day: str,
    local_path: Path,
) -> list[str]:
    """Latest SZ_A plus already-backfilled names.

    get_code_list is the live master and has no date. If that query returns
    empty, use hist_code_list for the task day. One day is the same list the
    tick pull already uses.
    """
    symbols: set[str] = set()
    try:
        with quiet_sdk():
            latest = base.get_code_list(security_type="SZ_A") or []
        symbols = {str(code) for code in latest if str(code).upper().endswith(".SZ")}
        logger.info("latest SZ_A count=%d", len(symbols))
    except Exception as exc:
        logger.warning("code_list failed: %s", exc)
    if not symbols:
        logger.info("daily universe falls back to hist_code_list day=%s", task_day)
        with quiet_sdk():
            symbols.update(get_sz_symbols_for_period(base, task_day, task_day, local_path, logger))
    local = backfilled_codes(fea_root, coverage, "income")
    symbols.update(local)
    codes = sorted(symbols)
    if not codes:
        raise RuntimeError("AmazingData returned empty SZ_A universe")
    logger.info("daily universe latest+local=%d local_backfill=%d", len(codes), len(local))
    return codes


def resolve_codes(
    args,
    base: ad.BaseData,
    start: str,
    end: str,
    local_path: Path,
    fea_root: Path,
    coverage: dict,
    logger,
):
    if args.symbols:
        codes = sorted({to_ad_code(s) for s in args.symbols.split(",") if s.strip()})
    elif args.mode == "daily":
        codes = resolve_daily_universe(
            base, fea_root, coverage, logger, end, local_path,
        )
    else:
        logger.info("ad_local_data=%s", local_path)
        with quiet_sdk():
            codes = get_sz_symbols_for_period(base, start, end, local_path, logger)
    if args.test_symbols:
        codes = codes[: args.test_symbols]
    if not codes:
        raise RuntimeError("empty symbol list")
    return codes


def write_stock_table(
    spec: TableSpec,
    code: str,
    incoming: pd.DataFrame,
    fea_root: Path,
    coverage: dict,
    merge: bool,
) -> dict:
    path = stock_path(fea_root, spec.name, code)
    incoming = incoming.copy() if incoming is not None else pd.DataFrame()
    if not incoming.empty:
        incoming["MARKET_CODE"] = code
        incoming = stringify_key_cols(incoming)
    if incoming.empty:
        if merge:
            return {"status": "noop", "rows": 0, "new_keys": 0, "wrote": False}
        mark_coverage(coverage, spec.name, code, 0)
        return {"status": "empty", "rows": 0, "new_keys": 0, "wrote": False}
    if merge:
        local_keys = read_parquet_keys(path, spec.keys)
        new_keys = present_keys(incoming, spec.keys) - present_keys(local_keys, spec.keys)
        if not new_keys:
            return {
                "status": "noop",
                "rows": 0 if local_keys.empty else int(len(local_keys)),
                "new_keys": 0,
                "wrote": False,
            }
        local = read_parquet(path)
    else:
        local = pd.DataFrame()
        new_keys = present_keys(incoming, spec.keys)
    merged = merge_stock(local, incoming, spec.keys) if merge else sort_for_write(incoming, spec.keys)
    if merged.empty:
        if path.is_file():
            path.unlink()
        mark_coverage(coverage, spec.name, code, 0)
        return {"status": "empty", "rows": 0, "new_keys": 0, "wrote": False}
    write_parquet(merged, path)
    mark_coverage(coverage, spec.name, code, len(merged))
    return {
        "status": "ok",
        "rows": int(len(merged)),
        "new_keys": int(len(new_keys)),
        "wrote": True,
        "path": str(path),
    }


def pull_codes_table(
    info: ad.InfoData,
    spec: TableSpec,
    codes: list[str],
    begin: int,
    end: int,
    fea_root: Path,
    coverage: dict,
    merge: bool,
    skip_existing: bool,
    batch_size: int,
    logger: logging.Logger,
    stats: dict,
) -> dict:
    targets = []
    skipped = 0
    for code in codes:
        path = stock_path(fea_root, spec.name, code)
        if skip_existing and (path.is_file() or coverage_empty(coverage, spec.name, code)):
            skipped += 1
            continue
        targets.append(code)
    summary = {
        "table": spec.name,
        "requested": len(codes),
        "skipped": skipped,
        "targets": len(targets),
        "begin": begin,
        "end": end,
        "wrote": 0,
        "empty": 0,
        "noop": 0,
        "rows": 0,
        "new_keys": 0,
    }
    if not targets:
        logger.info(
            "SKIP table=%s requested=%d skipped=%d", spec.name, len(codes), skipped,
        )
        return summary
    logger.info(
        "PULL table=%s begin=%s end=%s targets=%d batch=%d merge=%s",
        spec.name, begin, end, len(targets), batch_size, merge,
    )
    batches = chunks(targets, batch_size)
    n_batches = len(batches)
    log_every = 1 if n_batches <= 8 else 5
    for batch_no, batch in enumerate(batches, 1):
        frame = fetch_table(info, spec, batch, begin, end, logger, stats)
        grouped = group_by_code(frame)
        stats["rows"] += 0 if frame is None else int(len(frame))
        for code in batch:
            result = write_stock_table(
                spec, code, grouped.get(code, pd.DataFrame()), fea_root, coverage, merge,
            )
            summary["new_keys"] += result["new_keys"]
            if result["wrote"]:
                summary["wrote"] += 1
                summary["rows"] += result["rows"]
            elif result["status"] == "empty":
                summary["empty"] += 1
            elif result["status"] == "noop":
                summary["noop"] += 1
        if batch_no % log_every == 0 or batch_no == n_batches:
            logger.info(
                "FETCH %s %d/%d wrote=%d empty=%d noop=%d",
                spec.name, batch_no, n_batches,
                summary["wrote"], summary["empty"], summary["noop"],
            )
    return summary


def existing_income_codes(fea_root: Path) -> set[str]:
    folder = fea_root / "income"
    if not folder.is_dir():
        return set()
    return {path.name[:-8] for path in folder.glob("*.parquet") if path.name.endswith(".parquet")}


def backfilled_codes(fea_root: Path, coverage: dict, table: str = "income") -> set[str]:
    have = existing_income_codes(fea_root)
    recs = coverage.get(table) if isinstance(coverage, dict) else None
    if isinstance(recs, dict):
        have.update(str(code) for code in recs)
    return have


def run(args: argparse.Namespace) -> int:
    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    log_path = meta_root / "xy_sz_financial.log"
    state_path = meta_root / "xy_sz_financial_state.json"
    coverage_path = meta_root / "coverage.json"
    local_path = Path(args.ad_local_dir).resolve()
    logger = setup_logging(log_path, name="xy_financial")
    specs = parse_tables(args.tables)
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
    base, info = login_financial(creds, logger)

    if args.mode == "daily":
        task_day = parse_date(args.date or DEFAULT_END)
        start = parse_date(args.start or DEFAULT_START)
        end = task_day
    else:
        task_day = parse_date(args.date) if args.date else parse_date(args.end or DEFAULT_END)
        start = parse_date(args.start or DEFAULT_START)
        end = parse_date(args.end or DEFAULT_END)
        if start > end:
            raise ValueError(f"start > end: {start} > {end}")

    fea_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)
    coverage = load_json(coverage_path, {})
    if not isinstance(coverage, dict):
        coverage = {}
    codes = resolve_codes(
        args, base, start, end, local_path, fea_root, coverage, logger,
    )
    logger.info(
        "START mode=%s start=%s end=%s task_day=%s symbols=%d tables=%s "
        "batch=%d merge=%s fea=%s",
        args.mode, start, end, task_day, len(codes),
        [spec.name for spec in specs], args.batch_size,
        bool(getattr(args, "merge", False)), fea_root,
    )

    table_stats = []
    wrote_files = 0
    try:
        if args.mode == "backfill":
            begin_r, end_r = report_window(start, end)
            begin_e, end_e = equity_window(start, end)
            for spec in specs:
                begin, stop = (begin_e, end_e) if spec.window == "equity" else (begin_r, end_r)
                summary = pull_codes_table(
                    info, spec, codes, begin, stop, fea_root, coverage,
                    merge=bool(args.merge), skip_existing=args.skip_existing,
                    batch_size=args.batch_size, logger=logger, stats=stats,
                )
                wrote_files += summary["wrote"]
                table_stats.append(summary)
                save_json(coverage_path, coverage)
        else:
            have_income = backfilled_codes(fea_root, coverage, "income")
            new_codes = [c for c in codes if c not in have_income]
            old_codes = [c for c in codes if c in have_income]
            logger.info("daily new_listings=%d near_window=%d", len(new_codes), len(old_codes))
            if new_codes:
                begin_r, end_r = report_window(start, task_day)
                begin_e, end_e = equity_window(start, task_day)
                for spec in specs:
                    begin, stop = (begin_e, end_e) if spec.window == "equity" else (begin_r, end_r)
                    summary = pull_codes_table(
                        info, spec, new_codes, begin, stop, fea_root, coverage,
                        merge=False, skip_existing=False,
                        batch_size=args.batch_size, logger=logger, stats=stats,
                    )
                    summary["pass"] = "new_listing"
                    wrote_files += summary["wrote"]
                    table_stats.append(summary)
                    save_json(coverage_path, coverage)
            if old_codes:
                for spec in specs:
                    begin, stop = daily_window(spec, task_day)
                    summary = pull_codes_table(
                        info, spec, old_codes, begin, stop, fea_root, coverage,
                        merge=True, skip_existing=False,
                        batch_size=args.batch_size, logger=logger, stats=stats,
                    )
                    summary["pass"] = "near_window"
                    wrote_files += summary["wrote"]
                    table_stats.append(summary)
                    save_json(coverage_path, coverage)
        status = "ok"
        if args.mode == "daily" and wrote_files == 0:
            status = "check_noop"
        payload = {
            "mode": args.mode,
            "status": status,
            "start": start,
            "end": end,
            "task_day": task_day,
            "symbols": len(codes),
            "tables": [spec.name for spec in specs],
            "wrote_files": wrote_files,
            "elapsed_sec": round(time.perf_counter() - started, 1),
            "stats": stats,
            "table_stats": table_stats,
        }
        save_json(coverage_path, coverage)
        save_json(state_path, payload)
        logger.info(
            "DONE status=%s elapsed=%.1fs wrote_files=%d",
            status, payload["elapsed_sec"], wrote_files,
        )
        return 0
    except Exception:
        save_json(coverage_path, coverage)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AmazingData SZSE financial Layer-0 downloader: backfill or daily incremental",
    )
    parser.add_argument("mode", choices=["backfill", "daily"],
                        help="backfill=full window; daily=near-window check + merge")
    parser.add_argument("--date", help="daily task date YYYYMMDD or YYYY-MM-DD (calendar day)")
    parser.add_argument("--start", default=None, help=f"history start (default {DEFAULT_START})")
    parser.add_argument("--end", default=None, help=f"history end (default {DEFAULT_END})")
    parser.add_argument("--fea-dir", default=DEFAULT_FEA_ROOT,
                        help="per-table per-stock parquet root")
    parser.add_argument("--ad-local-dir", default=DEFAULT_AD_LOCAL,
                        help="shared AmazingData hist_code_list cache (1d/5m/tick)")
    parser.add_argument("--symbols", help="comma-separated symbols, mainly for smoke tests")
    parser.add_argument("--test-symbols", type=int, default=None,
                        help="use only the first N universe symbols")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="symbols per InfoData call "
                             f"(default backfill {DEFAULT_BATCH_SIZE}, daily {DEFAULT_DAILY_BATCH_SIZE})")
    parser.add_argument("--tables", help="comma-separated table names (default: all six)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="backfill: skip stocks that already have a parquet or empty coverage")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="backfill: append into existing parquets instead of replacing them",
    )
    parser.add_argument("--creds", default=DEFAULT_CREDS,
                        help="AmazingData credentials file")
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = (
            DEFAULT_DAILY_BATCH_SIZE if args.mode == "daily" else DEFAULT_BATCH_SIZE
        )
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.mode == "daily" and args.skip_existing:
        parser.error("daily mode always re-checks; do not pass --skip-existing")
    if args.mode == "daily" and args.merge:
        parser.error("daily mode already merges; do not pass --merge")
    if args.mode == "backfill" and args.merge and args.skip_existing:
        parser.error("backfill --merge cannot be combined with --skip-existing")
    if args.mode == "backfill" and not args.merge:
        end = parse_date(args.end or DEFAULT_END)
        if end < "2020-01-01":
            parser.error(
                "backfill ending before 2020-01-01 requires --merge "
                "so existing 2020+ rows are kept"
            )
    try:
        _safe_ad_exit(run(args))
    except Exception:
        logging.exception("FAILED")
        _safe_ad_exit(1)


if __name__ == "__main__":
    main()
