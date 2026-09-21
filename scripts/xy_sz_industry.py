#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AmazingData (星耀数智) Shenwan L1 industry Layer-0 downloader.

Modes:
  backfill  trade-date window (default 2020-01-01 .. today)
            -> data/raw_data/industry/fea/{base,weight,daily}/
  daily     one session: refresh L1 base, overwrite that day's weight/k

Tables (L1 only; no constituent intervals):
  base    industry_base_l1.parquet     31 Shenwan 2021 L1 rows
  weight  {YYYYMMDD}.parquet           member weights; dual-industry keeps both rows
  daily   {YYYYMMDD}.parquet           industry index OHLCV / PE / PB / cap

Weight and daily k are day panels (like 1d), not per-stock files.
Pass Linux local_path so the SDK does not create Quant/D:/.
Pull L1 codes in batches of 8: all 31 at once hangs.

Credentials: AD_USERNAME / AD_PASSWORD / AD_HOST / AD_PORT, or
data/ad_credentials.txt, or --creds. Single-login account.

Example:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    scripts/xy_sz_industry.py backfill --start 2026-09-01 --end 2026-09-18
  python3 scripts/xy_sz_industry.py daily --date 2026-09-18
  python3 scripts/xy_sz_industry.py backfill --start 2020-01-01 --skip-existing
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
from datetime import date
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from xy_sz_1d import (  # noqa: E402
    DEFAULT_CREDS,
    MAX_RETRIES,
    RETRY_BASE_SEC,
    calendar_days,
    date_int,
    date_tag,
    is_transient,
    load_creds,
    parse_date,
    setup_logging,
    _safe_ad_exit,
)

try:
    import AmazingData as ad
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "AmazingData is not installed in this Python. "
        "Use /home/wzw/Quant/fresearch/alphagen/.venv/bin/python"
    ) from exc

DEFAULT_START = "2020-01-01"
DEFAULT_END = date.today().isoformat()
DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data/industry/fea"
DEFAULT_AD_LOCAL = "/home/wzw/Quant/data/raw_data/industry/_ad_local"
DEFAULT_BATCH_SIZE = 8
LEVEL_L1 = "1"

KEY_STR_COLS = (
    "INDEX_CODE",
    "INDUSTRY_CODE",
    "LEVEL_TYPE",
    "LEVEL1_NAME",
    "LEVEL2_NAME",
    "LEVEL3_NAME",
    "IS_PUB",
    "CHANGE_REASON",
    "CON_CODE",
    "TRADE_DATE",
)

BASE_COLS = (
    "INDEX_CODE",
    "INDUSTRY_CODE",
    "LEVEL_TYPE",
    "LEVEL1_NAME",
    "LEVEL2_NAME",
    "LEVEL3_NAME",
    "IS_PUB",
    "CHANGE_REASON",
)
WEIGHT_COLS = ("TRADE_DATE", "INDEX_CODE", "CON_CODE", "WEIGHT")
WEIGHT_KEYS = ("TRADE_DATE", "INDEX_CODE", "CON_CODE")
DAILY_COLS = (
    "TRADE_DATE",
    "INDEX_CODE",
    "OPEN",
    "HIGH",
    "LOW",
    "CLOSE",
    "PRE_CLOSE",
    "AMOUNT",
    "VOLUME",
    "PE",
    "PB",
    "TOTAL_CAP",
    "A_FLOAT_CAP",
)
DAILY_KEYS = ("TRADE_DATE", "INDEX_CODE")
TABLES = ("base", "weight", "daily")


@contextmanager
def quiet_sdk():
    """Drop AmazingData's per-batch prints. logging still uses the real stdout."""
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old


def login_industry(creds: dict[str, str], logger: logging.Logger):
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


def ad_local_arg(path: Path) -> str:
    return str(path.resolve()) + os.sep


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


JUNK_COLS = {"index", "level_0", "source_key"}


def reset_named_index(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    name = str(df.index.name or "").upper()
    if name in {"TRADE_DATE", "DATE"}:
        return df.reset_index()
    if "TRADE_DATE" not in df.columns and df.index.name:
        return df.reset_index()
    if not isinstance(df.index, pd.RangeIndex):
        return df.reset_index(drop=True)
    return df


def unwrap_info(raw) -> pd.DataFrame:
    if raw is None:
        return pd.DataFrame()
    if isinstance(raw, pd.DataFrame):
        return reset_named_index(raw.copy())
    if not isinstance(raw, dict) or not raw:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for code, df in raw.items():
        if df is None or len(df) == 0:
            continue
        part = reset_named_index(df.copy())
        if "INDEX_CODE" not in part.columns:
            part.insert(0, "INDEX_CODE", code)
        drop = [c for c in part.columns if c in JUNK_COLS]
        if drop:
            part = part.drop(columns=drop)
        frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def is_level1(series: pd.Series) -> pd.Series:
    return series.map(as_str_code).isin(["1"])


def filter_l1_base(df: pd.DataFrame) -> pd.DataFrame:
    work = stringify_key_cols(df)
    if work.empty:
        return work
    if "LEVEL_TYPE" in work.columns:
        work = work[is_level1(work["LEVEL_TYPE"])]
    keep = [c for c in BASE_COLS if c in work.columns]
    extra = [c for c in work.columns if c not in keep and c not in JUNK_COLS]
    work = work[keep + extra]
    if "INDEX_CODE" in work.columns:
        work = work[work["INDEX_CODE"] != ""]
        work = work.drop_duplicates(["INDEX_CODE"], keep="last")
        work = work.sort_values("INDEX_CODE", kind="mergesort")
    return work.reset_index(drop=True)


def l1_codes_from_base(base: pd.DataFrame) -> list[str]:
    if base is None or base.empty or "INDEX_CODE" not in base.columns:
        return []
    return [c for c in base["INDEX_CODE"].map(as_str_code).tolist() if c]


def trade_date_tag(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (ValueError, TypeError):
        pass
    if hasattr(value, "strftime") and not isinstance(value, str):
        try:
            return value.strftime("%Y%m%d")
        except Exception:
            pass
    digits = "".join(ch for ch in as_str_code(value) if ch.isdigit())
    return digits[:8]


def normalize_panel(df: pd.DataFrame, cols: tuple[str, ...], keys: tuple[str, ...]) -> pd.DataFrame:
    work = stringify_key_cols(unwrap_info(df) if not isinstance(df, pd.DataFrame) else df)
    if work.empty:
        return pd.DataFrame(columns=list(cols))
    if "TRADE_DATE" in work.columns:
        work["TRADE_DATE"] = work["TRADE_DATE"].map(trade_date_tag)
    keep = [c for c in cols if c in work.columns]
    extra = [c for c in work.columns if c not in keep and c not in JUNK_COLS]
    work = work[keep + extra]
    present_keys = [c for c in keys if c in work.columns]
    if present_keys:
        work = work.drop_duplicates(present_keys, keep="last")
        work = work.sort_values(present_keys, kind="mergesort")
    return work.reset_index(drop=True)


def year_windows(start: str, end: str) -> list[tuple[str, str]]:
    start_y = int(parse_date(start)[:4])
    end_y = int(parse_date(end)[:4])
    out: list[tuple[str, str]] = []
    for year in range(start_y, end_y + 1):
        lo = f"{year}-01-01"
        hi = f"{year}-12-31"
        if lo < start:
            lo = start
        if hi > end:
            hi = end
        if lo <= hi:
            out.append((lo, hi))
    return out


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def parse_tables(value: str | None) -> list[str]:
    if not value:
        return list(TABLES)
    names = []
    for raw in value.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in TABLES:
            raise ValueError(f"unknown table {name!r}; choose from {list(TABLES)}")
        names.append(name)
    if not names:
        raise ValueError("empty --tables")
    return names


def load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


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


def day_path(fea_root: Path, table: str, day: str) -> Path:
    return fea_root / table / f"{date_tag(day)}.parquet"


def base_path(fea_root: Path) -> Path:
    return fea_root / "base" / "industry_base_l1.parquet"


def existing_days(fea_root: Path, table: str) -> set[str]:
    folder = fea_root / table
    if not folder.is_dir():
        return set()
    out = set()
    for path in folder.glob("*.parquet"):
        stem = path.name[:-8]
        if len(stem) == 8 and stem.isdigit():
            out.add(f"{stem[:4]}-{stem[4:6]}-{stem[6:]}")
    return out


def frames_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if left is None or right is None:
        return False
    if left.empty and right.empty:
        return True
    if left.empty or right.empty:
        return False
    cols = [c for c in left.columns if c in right.columns]
    if not cols:
        return False
    a = stringify_key_cols(left[cols]).fillna("").astype(str)
    b = stringify_key_cols(right[cols]).fillna("").astype(str)
    a = a.sort_values(list(a.columns), kind="mergesort").reset_index(drop=True)
    b = b.sort_values(list(b.columns), kind="mergesort").reset_index(drop=True)
    return a.equals(b)


def merge_panel(
    local: pd.DataFrame,
    incoming: pd.DataFrame,
    keys: tuple[str, ...],
    cols: tuple[str, ...],
) -> pd.DataFrame:
    incoming = normalize_panel(incoming, cols, keys)
    if incoming.empty:
        return normalize_panel(local, cols, keys) if local is not None else incoming
    if local is None or local.empty:
        return incoming
    local_n = normalize_panel(local, cols, keys)
    all_cols = list(dict.fromkeys(list(local_n.columns) + list(incoming.columns)))
    merged = pd.concat(
        [local_n.reindex(columns=all_cols), incoming.reindex(columns=all_cols)],
        ignore_index=True,
    )
    return normalize_panel(merged, cols, keys)


def fetch_raw(
    info: ad.InfoData,
    method: str,
    local: str,
    codes: list[str] | None = None,
    begin: int | None = None,
    end: int | None = None,
):
    fn = getattr(info, method)
    kwargs: dict = {"local_path": local, "is_local": False}
    if begin is not None:
        kwargs["begin_date"] = begin
    if end is not None:
        kwargs["end_date"] = end
    with quiet_sdk():
        if codes is None:
            return fn(**kwargs)
        return fn(codes, **kwargs)


def fetch_with_retry(
    info: ad.InfoData,
    method: str,
    local: str,
    logger: logging.Logger,
    stats: dict,
    codes: list[str] | None = None,
    begin: int | None = None,
    end: int | None = None,
) -> pd.DataFrame:
    last_error = None
    started = time.perf_counter()
    n_codes = 0 if codes is None else len(codes)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = fetch_raw(info, method, local, codes=codes, begin=begin, end=end)
            frame = unwrap_info(raw)
            stats["per_batch_sec"].append(round(time.perf_counter() - started, 3))
            stats["batches_ok"] += 1
            return frame
        except Exception as exc:
            last_error = str(exc)
            if not is_transient(exc) or attempt == MAX_RETRIES:
                break
            stats["disconnects"] += 1
            stats["disconnect_reasons"].append(
                f"{method} n={n_codes} attempt={attempt}: {exc}"
            )
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning(
                "retry method=%s n=%d attempt=%d wait=%.1fs: %s",
                method, n_codes, attempt, wait, exc,
            )
            time.sleep(wait)
    if codes is not None and len(codes) > 1:
        logger.warning("split method=%s n=%d after error: %s", method, n_codes, last_error)
        mid = max(1, len(codes) // 2)
        left = fetch_with_retry(
            info, method, local, logger, stats, codes[:mid], begin, end,
        )
        right = fetch_with_retry(
            info, method, local, logger, stats, codes[mid:], begin, end,
        )
        if left.empty:
            return right
        if right.empty:
            return left
        return pd.concat([left, right], ignore_index=True)
    stats["batches_err"] += 1
    raise RuntimeError(f"{method} failed n={n_codes}: {last_error}")


def fetch_l1_base(
    info: ad.InfoData,
    local: str,
    logger: logging.Logger,
    stats: dict,
) -> pd.DataFrame:
    frame = fetch_with_retry(info, "get_industry_base_info", local, logger, stats)
    out = filter_l1_base(frame)
    if out.empty:
        raise RuntimeError("get_industry_base_info returned no L1 rows")
    logger.info("L1 base rows=%d codes=%s", len(out), ",".join(l1_codes_from_base(out)))
    return out


def fetch_index_table(
    info: ad.InfoData,
    method: str,
    codes: list[str],
    begin: int,
    end: int,
    local: str,
    batch_size: int,
    logger: logging.Logger,
    stats: dict,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    batches = chunks(codes, batch_size)
    n_batches = len(batches)
    for batch_no, batch in enumerate(batches, 1):
        part = fetch_with_retry(
            info, method, local, logger, stats, batch, begin, end,
        )
        stats["rows"] += 0 if part is None else int(len(part))
        frames.append(part)
        logger.info(
            "FETCH %s %d/%d n=%d rows=%d begin=%s end=%s",
            method, batch_no, n_batches, len(batch),
            0 if part is None else len(part), begin, end,
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def filter_codes(df: pd.DataFrame, codes: set[str]) -> pd.DataFrame:
    if df is None or df.empty or "INDEX_CODE" not in df.columns:
        return df if df is not None else pd.DataFrame()
    work = stringify_key_cols(df)
    return work[work["INDEX_CODE"].isin(codes)].reset_index(drop=True)


def write_base(fea_root: Path, incoming: pd.DataFrame, logger: logging.Logger) -> dict:
    path = base_path(fea_root)
    incoming = filter_l1_base(incoming)
    local = read_parquet(path)
    if path.is_file() and frames_equal(local, incoming):
        logger.info("SKIP base unchanged rows=%d -> %s", len(incoming), path)
        return {"status": "noop", "rows": int(len(incoming)), "wrote": False}
    write_parquet(incoming, path)
    logger.info("WRITE base rows=%d -> %s", len(incoming), path)
    return {"status": "ok", "rows": int(len(incoming)), "wrote": True, "path": str(path)}


def write_day_panel(
    fea_root: Path,
    table: str,
    day: str,
    incoming: pd.DataFrame,
    cols: tuple[str, ...],
    keys: tuple[str, ...],
    merge: bool,
    logger: logging.Logger,
) -> dict:
    path = day_path(fea_root, table, day)
    tag = date_tag(day)
    incoming = normalize_panel(incoming, cols, keys)
    if "TRADE_DATE" in incoming.columns:
        incoming = incoming[incoming["TRADE_DATE"] == tag].reset_index(drop=True)
    if incoming.empty:
        logger.warning("EMPTY %s day=%s (not writing)", table, tag)
        return {"status": "empty", "rows": 0, "wrote": False}
    if merge and path.is_file():
        incoming = merge_panel(read_parquet(path), incoming, keys, cols)
        if "TRADE_DATE" in incoming.columns:
            incoming = incoming[incoming["TRADE_DATE"] == tag].reset_index(drop=True)
    write_parquet(incoming, path)
    n_index = int(incoming["INDEX_CODE"].nunique()) if "INDEX_CODE" in incoming.columns else 0
    n_con = int(incoming["CON_CODE"].nunique()) if "CON_CODE" in incoming.columns else 0
    logger.info(
        "WRITE %s day=%s rows=%d indices=%d members=%d -> %s",
        table, tag, len(incoming), n_index, n_con, path,
    )
    return {
        "status": "ok",
        "rows": int(len(incoming)),
        "wrote": True,
        "indices": n_index,
        "members": n_con,
        "path": str(path),
    }


def split_and_write_days(
    fea_root: Path,
    table: str,
    days: list[str],
    frame: pd.DataFrame,
    cols: tuple[str, ...],
    keys: tuple[str, ...],
    merge: bool,
    logger: logging.Logger,
) -> dict:
    summary = {
        "table": table,
        "days": len(days),
        "wrote": 0,
        "empty": 0,
        "rows": 0,
    }
    panel = normalize_panel(frame, cols, keys)
    grouped = {}
    if not panel.empty and "TRADE_DATE" in panel.columns:
        grouped = {tag: part for tag, part in panel.groupby("TRADE_DATE", sort=False)}
    for day in days:
        result = write_day_panel(
            fea_root, table, day, grouped.get(date_tag(day), pd.DataFrame()),
            cols, keys, merge, logger,
        )
        if result["wrote"]:
            summary["wrote"] += 1
            summary["rows"] += result["rows"]
        elif result["status"] == "empty":
            summary["empty"] += 1
    return summary


def pull_day_tables(
    info: ad.InfoData,
    codes: list[str],
    days: list[str],
    local: str,
    fea_root: Path,
    tables: list[str],
    batch_size: int,
    merge: bool,
    skip_existing: bool,
    logger: logging.Logger,
    stats: dict,
) -> list[dict]:
    if not days:
        return []
    code_set = set(codes)
    start, end = days[0], days[-1]
    wanted = {date_tag(d) for d in days}
    summaries = []
    if "weight" in tables:
        targets = days
        skipped = 0
        if skip_existing:
            have = existing_days(fea_root, "weight")
            targets = [d for d in days if d not in have]
            skipped = len(days) - len(targets)
        summary = {
            "table": "weight",
            "requested": len(days),
            "skipped": skipped,
            "targets": len(targets),
            "wrote": 0,
            "empty": 0,
            "rows": 0,
        }
        if targets:
            logger.info(
                "PULL weight begin=%s end=%s days=%d batch=%d merge=%s",
                targets[0], targets[-1], len(targets), batch_size, merge,
            )
            frame = fetch_index_table(
                info, "get_industry_weight", codes,
                date_int(targets[0]), date_int(targets[-1]),
                local, batch_size, logger, stats,
            )
            frame = filter_codes(frame, code_set)
            part = split_and_write_days(
                fea_root, "weight", targets, frame,
                WEIGHT_COLS, WEIGHT_KEYS, merge, logger,
            )
            summary.update({k: part[k] for k in ("wrote", "empty", "rows")})
        else:
            logger.info("SKIP weight requested=%d skipped=%d", len(days), skipped)
        summaries.append(summary)
    if "daily" in tables:
        targets = days
        skipped = 0
        if skip_existing:
            have = existing_days(fea_root, "daily")
            targets = [d for d in days if d not in have]
            skipped = len(days) - len(targets)
        summary = {
            "table": "daily",
            "requested": len(days),
            "skipped": skipped,
            "targets": len(targets),
            "wrote": 0,
            "empty": 0,
            "rows": 0,
        }
        if targets:
            logger.info(
                "PULL daily begin=%s end=%s days=%d batch=%d merge=%s",
                targets[0], targets[-1], len(targets), batch_size, merge,
            )
            frame = fetch_index_table(
                info, "get_industry_daily", codes,
                date_int(targets[0]), date_int(targets[-1]),
                local, batch_size, logger, stats,
            )
            frame = filter_codes(frame, code_set)
            if "TRADE_DATE" not in frame.columns and not frame.empty:
                logger.warning("daily frame missing TRADE_DATE cols=%s", list(frame.columns))
            part = split_and_write_days(
                fea_root, "daily", targets, frame,
                DAILY_COLS, DAILY_KEYS, merge, logger,
            )
            summary.update({k: part[k] for k in ("wrote", "empty", "rows")})
        else:
            logger.info("SKIP daily requested=%d skipped=%d", len(days), skipped)
        summaries.append(summary)
    stats["wanted_days"] = sorted(wanted)
    stats["window"] = [start, end]
    return summaries


def run(args: argparse.Namespace) -> int:
    fea_root = Path(args.fea_dir).resolve()
    meta_root = fea_root / "_meta"
    log_path = meta_root / "xy_sz_industry.log"
    state_path = meta_root / "xy_sz_industry_state.json"
    local_path = Path(args.ad_local_dir).resolve()
    logger = setup_logging(log_path, name="xy_industry")
    tables = parse_tables(args.tables)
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
    base, info = login_industry(creds, logger)
    local = ad_local_arg(local_path)
    local_path.mkdir(parents=True, exist_ok=True)
    fea_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "daily":
        task_day = parse_date(args.date or DEFAULT_END)
        start = task_day
        end = task_day
    else:
        task_day = parse_date(args.date) if args.date else parse_date(args.end or DEFAULT_END)
        start = parse_date(args.start or DEFAULT_START)
        end = parse_date(args.end or DEFAULT_END)
        if start > end:
            raise ValueError(f"start > end: {start} > {end}")

    logger.info(
        "START mode=%s start=%s end=%s task_day=%s tables=%s batch=%d "
        "merge=%s skip_existing=%s fea=%s ad_local=%s",
        args.mode, start, end, task_day, tables, args.batch_size,
        bool(getattr(args, "merge", False)), bool(args.skip_existing),
        fea_root, local_path,
    )

    table_stats: list[dict] = []
    wrote_files = 0
    l1_base = fetch_l1_base(info, local, logger, stats)
    if args.indices:
        keep = {as_str_code(s).upper() for s in args.indices.split(",") if s.strip()}
        l1_base = l1_base[l1_base["INDEX_CODE"].isin(keep)].reset_index(drop=True)
        if l1_base.empty:
            raise RuntimeError(f"--indices matched no L1 codes: {sorted(keep)}")
        logger.info("filter --indices n=%d", len(l1_base))
    codes = l1_codes_from_base(l1_base)
    if "base" in tables:
        result = write_base(fea_root, l1_base, logger)
        table_stats.append({"table": "base", **result})
        if result["wrote"]:
            wrote_files += 1

    days = calendar_days(base, start, end)
    logger.info("calendar days=%d first=%s last=%s", len(days), days[0] if days else "", days[-1] if days else "")
    if args.mode == "daily" and not days:
        logger.info("SKIP daily non-trading day %s", task_day)
        payload = {
            "mode": args.mode,
            "status": "check_noop",
            "start": start,
            "end": end,
            "task_day": task_day,
            "l1": len(codes),
            "tables": tables,
            "wrote_files": 0,
            "elapsed_sec": round(time.perf_counter() - started, 1),
            "stats": stats,
            "table_stats": table_stats,
        }
        save_json(state_path, payload)
        return 0

    merge = bool(getattr(args, "merge", False))
    skip_existing = bool(args.skip_existing) and args.mode == "backfill"
    for win_start, win_end in year_windows(start, end):
        window_days = [d for d in days if win_start <= d <= win_end]
        if not window_days:
            continue
        summaries = pull_day_tables(
            info, codes, window_days, local, fea_root, tables,
            args.batch_size, merge, skip_existing, logger, stats,
        )
        for summary in summaries:
            wrote_files += int(summary.get("wrote", 0))
            table_stats.append(summary)

    status = "ok"
    if args.mode == "daily" and wrote_files == 0:
        status = "check_noop"
    payload = {
        "mode": args.mode,
        "status": status,
        "start": start,
        "end": end,
        "task_day": task_day,
        "l1": len(codes),
        "tables": tables,
        "wrote_files": wrote_files,
        "elapsed_sec": round(time.perf_counter() - started, 1),
        "stats": stats,
        "table_stats": table_stats,
    }
    save_json(state_path, payload)
    logger.info(
        "DONE status=%s elapsed=%.1fs wrote_files=%d",
        status, payload["elapsed_sec"], wrote_files,
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AmazingData Shenwan L1 industry Layer-0 downloader: backfill or daily",
    )
    parser.add_argument("mode", choices=["backfill", "daily"],
                        help="backfill=date window; daily=one session overwrite")
    parser.add_argument("--date", help="daily task date YYYYMMDD or YYYY-MM-DD")
    parser.add_argument("--start", default=None, help=f"history start (default {DEFAULT_START})")
    parser.add_argument("--end", default=None, help=f"history end (default {DEFAULT_END})")
    parser.add_argument("--fea-dir", default=DEFAULT_FEA_ROOT,
                        help="industry parquet root")
    parser.add_argument("--ad-local-dir", default=DEFAULT_AD_LOCAL,
                        help="AmazingData HDF5 cache (Linux path, not D:)")
    parser.add_argument("--indices", help="comma-separated L1 INDEX_CODE, mainly for smoke tests")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"L1 codes per InfoData call (default {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--tables", help="comma-separated table names (default: base,weight,daily)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="backfill: skip days that already have a parquet")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="backfill: append into existing day files instead of replacing them",
    )
    parser.add_argument("--creds", default=DEFAULT_CREDS,
                        help="AmazingData credentials file")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.mode == "daily" and args.skip_existing:
        parser.error("daily mode always rewrites the session; do not pass --skip-existing")
    if args.mode == "daily" and args.merge:
        parser.error("daily mode overwrites the session; do not pass --merge")
    if args.mode == "backfill" and args.merge and args.skip_existing:
        parser.error("backfill --merge cannot be combined with --skip-existing")
    try:
        _safe_ad_exit(run(args))
    except Exception:
        logging.exception("FAILED")
        _safe_ad_exit(1)


if __name__ == "__main__":
    main()
