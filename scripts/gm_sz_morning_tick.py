# -*- coding: utf-8 -*-
"""GM SZSE tick batch downloader via reverse tunnel.

Modes:
  morning  09:15-11:30  -> data/raw_data_old/tick/morning/{date}/{code}.csv
  daily    09:15-15:00  -> data/raw_data_old/tick/daily/{date}/{code}.csv
Merged feather -> data/raw_data_old/tick/fea/sz_{mode}_{YYYYMMDD}.fea
"""
from __future__ import annotations
import argparse, ast, glob, hashlib, json, logging, os, re, sys, time
from datetime import datetime
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
from gm.api import *

DEFAULT_DATE = "2026-08-11"
TICK_MORNING_ROOT = "/home/wzw/Quant/data/raw_data_old/tick/morning"
TICK_DAILY_ROOT = "/home/wzw/Quant/data/raw_data_old/tick/daily"
DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data_old/tick/fea"
DEFAULT_SERV_ADDR = "127.0.0.1:7001"
DEFAULT_TOKEN_FILES = (
    "/home/wzw/Quant/data/gm_token.txt",
    str(Path.home() / ".gm_token"),
)

MODES = {
    "morning": {
        "start": "09:15:00",
        "end": "11:30:00",
        "tick_root": TICK_MORNING_ROOT,
        "fea_prefix": "sz_morning",
    },
    "daily": {
        "start": "09:15:00",
        "end": "15:00:00",
        "tick_root": TICK_DAILY_ROOT,
        "fea_prefix": "sz_daily",
    },
}
ROW_LIMIT = 33000
FIELDS = "symbol,open,high,low,price,quotes,cum_volume,cum_amount,last_amount,last_volume,created_at,trade_type,flag"
MAX_RETRIES, RETRY_BASE_SEC, VERIFY_MAX_ROUNDS = 8, 2.0, 5
RECONNECT_ERRORS = ("1001","1010","1014","1100","1101","1200","1201","3001","timeout","Timeout")
# RQ-style book columns: a*=ask, b*=bid (same meaning as RQData)
BOOK_COLS = (
    [f"a{i}" for i in range(1, 6)] + [f"b{i}" for i in range(1, 6)] +
    [f"a{i}_v" for i in range(1, 6)] + [f"b{i}_v" for i in range(1, 6)]
)
FEA_FRONT_COLS = [
    "symbol", "open", "high", "low", "price",
    "cum_volume", "cum_amount", "last_amount", "last_volume",
    "trade_type", "created_at",
]
FEA_INT_COLS = {"cum_volume", "last_volume", "trade_type"}
FEATHER_COMPRESSION = "zstd"
# A-share lunch: keep 11:30:00 and 13:00:00, drop stale snapshots in between
LUNCH_START, LUNCH_END = "11:30:00", "13:00:00"

_LEVEL_RE = re.compile(
    r"\{'bid_p':\s*([-\d.eE+]+),\s*'bid_v':\s*([-\d.eE+]+),\s*'ask_p':\s*([-\d.eE+]+),\s*'ask_v':\s*([-\d.eE+]+)\}"
)

def setup_logging(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("gm_morning")
    lg.setLevel(logging.DEBUG)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    return lg

def load_token(explicit: str | None = None) -> str:
    """Resolve token for remote Linux (env/file) or local Windows (goldminer log)."""
    if explicit:
        return explicit.strip()
    env = (os.environ.get("GM_TOKEN") or "").strip()
    if env:
        return env
    for p in DEFAULT_TOKEN_FILES:
        path = Path(p)
        if path.is_file():
            tok = path.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    # Windows terminal local: parse latest goldminer login log
    logs = sorted(glob.glob(str(Path.home() / ".goldminer3/logs/*/main.log")))
    if logs:
        text = Path(logs[-1]).read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'Backend# login \{"token":"([a-f0-9]+)"\}', text)
        if m:
            return m.group(1)
    raise RuntimeError(
        "token not found: set GM_TOKEN, write data/gm_token.txt, "
        "pass --token, or run on Windows with goldminer logs"
    )

def ensure_auth(lg, stats, token: str | None = None, serv_addr: str | None = None):
    serv_addr = serv_addr or stats.get("serv_addr") or DEFAULT_SERV_ADDR
    # Prefer already-resolved token on reconnect; else resolve from CLI/env/file/log
    tok = token if token is not None else stats.get("token")
    tok = load_token(tok) if not tok else tok
    set_serv_addr(serv_addr)
    set_token(tok)
    stats["serv_addr"] = serv_addr
    stats["token"] = tok
    lg.info("serv_addr=%s", serv_addr)
    lg.info("ping price=%s", current(symbols="SZSE.000001")[0].get("price"))

def is_transient(e):
    s = str(e)
    return any(k in s for k in RECONNECT_ERRORS)

def get_sz_symbols():
    df = get_symbols(sec_type1=1010, sec_type2=101001, exchanges="SZSE",
                     skip_suspended=False, skip_st=False, df=True)
    return sorted(df["symbol"].astype(str).unique().tolist())

def csv_path(d, sym):
    return d / f"{sym.split('.')[-1]}.csv"

def empty_marker(d, sym):
    return d / f"{sym.split('.')[-1]}.empty"

def df_fp(df):
    if df is None or len(df) == 0:
        return "empty"
    cols = [c for c in ["created_at", "price", "cum_volume", "last_volume"] if c in df.columns]
    return hashlib.md5(df[cols].to_csv(index=False).encode()).hexdigest()

def note_verify_issue(stats, sym, round_i, kind, **detail):
    entry = {
        "symbol": sym,
        "round": round_i,
        "kind": kind,
        "at": datetime.now().isoformat(timespec="seconds"),
        **detail,
    }
    stats.setdefault("verify_issues", []).append(entry)
    counts = stats.setdefault("verify_issue_counts", {})
    counts[sym] = counts.get(sym, 0) + 1

def note_verify_repull(stats, sym, round_i, reason):
    stats.setdefault("verify_repull_counts", {})
    stats["verify_repull_counts"][sym] = stats["verify_repull_counts"].get(sym, 0) + 1
    note_verify_issue(stats, sym, round_i, "repull", reason=reason)

def fetch_tick(sym, date, start_time, end_time, lg, stats):
    t0 = time.perf_counter()
    last = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = history(symbol=sym, frequency="tick",
                         start_time=f"{date} {start_time}", end_time=f"{date} {end_time}",
                         fields=FIELDS, df=True)
            el = time.perf_counter() - t0
            if df is not None and len(df) > ROW_LIMIT:
                return None, el, f"rows>{ROW_LIMIT}"
            return df, el, None
        except Exception as e:
            last = str(e)
            if is_transient(e):
                stats["disconnects"] += 1
                stats["disconnect_reasons"].append(f"{sym} a{attempt}: {e}")
                wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
                lg.warning("retry %s #%d wait=%.1fs %s", sym, attempt, wait, e)
                time.sleep(wait)
                try:
                    ensure_auth(lg, stats)
                except Exception as ae:
                    lg.warning("reauth fail %s", ae)
            else:
                return None, time.perf_counter() - t0, last
    return None, time.perf_counter() - t0, last

def load_state(p):
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"symbols": {}, "started_at": None, "finished_at": None}

def save_state(p, st):
    p.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

def process_symbol(sym, date, csv_dir, start_time, end_time, st, lg, stats, force=False):
    path, marker = csv_path(csv_dir, sym), empty_marker(csv_dir, sym)
    rec = st["symbols"].get(sym, {})
    if not force and rec.get("status") == "empty":
        return "empty"
    if not force and rec.get("status") == "ok" and path.exists() and path.stat().st_size > 50:
        return "ok"
    df, el, err = fetch_tick(sym, date, start_time, end_time, lg, stats)
    stats["per_stock_sec"].append({"symbol": sym, "sec": round(el, 3)})
    if err:
        st["symbols"][sym] = {"status": "err", "error": err, "elapsed": round(el, 3),
                              "updated_at": datetime.now().isoformat(timespec="seconds")}
        lg.error("FAIL %s %s", sym, err)
        return "err"
    if df is None or len(df) == 0:
        if path.exists():
            path.unlink()
        marker.write_text(json.dumps({"symbol": sym}), encoding="utf-8")
        st["symbols"][sym] = {"status": "empty", "rows": 0, "elapsed": round(el, 3),
                              "updated_at": datetime.now().isoformat(timespec="seconds")}
        lg.info("EMPTY %s", sym)
        return "empty"
    if marker.exists():
        marker.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    st["symbols"][sym] = {
        "status": "ok", "rows": len(df), "fingerprint": df_fp(df),
        "first_ts": str(df.iloc[0]["created_at"]), "last_ts": str(df.iloc[-1]["created_at"]),
        "elapsed": round(el, 3), "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    lg.info("OK %s rows=%d %.2fs", sym, len(df), el)
    return "ok"

def verify_and_repair(symbols, date, csv_dir, start_time, end_time, st, lg, stats, round_i, force_verify=False):
    """Compare local CSV with remote GM history. Skips stocks already verified unless force_verify."""
    missing = []
    n = len(symbols)
    checked = skipped = 0
    lg.info("VERIFY round %d start: symbols=%d force_verify=%s", round_i, n, force_verify)
    for i, sym in enumerate(symbols, 1):
        if i % 50 == 0 or i == n:
            lg.info("VERIFY progress %d/%d checked=%d skipped=%d missing=%d",
                    i, n, checked, skipped, len(missing))
        rec = st["symbols"].get(sym, {})
        if rec.get("status") == "empty":
            continue
        path = csv_path(csv_dir, sym)
        if rec.get("status") != "ok" or not path.exists():
            missing.append(sym)
            note_verify_issue(
                stats, sym, round_i, "missing",
                status=rec.get("status"), has_csv=path.exists(),
            )
            continue
        # already verified in a previous run: skip costly remote re-fetch
        if (not force_verify) and rec.get("verified_at") and path.stat().st_size > 50:
            skipped += 1
            continue
        checked += 1
        local = pd.read_csv(path)
        if len(local) == 0:
            missing.append(sym)
            note_verify_issue(stats, sym, round_i, "empty_csv")
            continue
        df, _, err = fetch_tick(sym, date, start_time, end_time, lg, stats)
        if err or df is None or len(df) == 0:
            missing.append(sym)
            note_verify_issue(
                stats, sym, round_i, "verify_fetch_fail",
                error=err or "empty_remote",
            )
            continue
        if df_fp(df) != df_fp(local) or len(df) != len(local):
            lg.warning("mismatch %s %d->%d rewrite", sym, len(local), len(df))
            note_verify_issue(
                stats, sym, round_i, "mismatch",
                local_rows=len(local), remote_rows=len(df),
            )
            df.to_csv(path, index=False, encoding="utf-8-sig")
            rec.update({
                "rows": len(df), "fingerprint": df_fp(df),
                "verified_at": datetime.now().isoformat(timespec="seconds"),
                "verify_repairs": rec.get("verify_repairs", 0) + 1,
            })
            st["symbols"][sym] = rec
        else:
            rec["verified_at"] = datetime.now().isoformat(timespec="seconds")
            st["symbols"][sym] = rec
    lg.info("VERIFY round %d done: checked=%d skipped=%d missing=%d",
            round_i, checked, skipped, len(missing))
    return missing

def cleanup_empty_csv(csv_dir: Path, st: dict, lg: logging.Logger) -> dict:
    """After verify: remove empty csv and .empty markers; empty status remains in state.json."""
    removed_csv = 0
    removed_marker = 0
    for sym, rec in st.get("symbols", {}).items():
        path = csv_path(csv_dir, sym)
        marker = empty_marker(csv_dir, sym)
        if rec.get("status") == "empty":
            if path.exists():
                path.unlink()
                removed_csv += 1
            if marker.exists():
                marker.unlink()
                removed_marker += 1
    for f in csv_dir.glob("*.csv"):
        if f.stat().st_size < 80:
            f.unlink()
            removed_csv += 1
    for f in csv_dir.glob("*.empty"):
        f.unlink()
        removed_marker += 1
    lg.info("cleanup empty: removed_csv=%d removed_marker=%d", removed_csv, removed_marker)
    return {"removed_csv": removed_csv, "removed_marker": removed_marker}

def parse_quotes_cell(q):
    """Expand GM quotes to RQ-style columns.
    GM level: {ask_p, ask_v, bid_p, bid_v}
    RQ: a{i}=ask price, b{i}=bid price, a{i}_v=ask vol, b{i}_v=bid vol
    """
    out = {c: 0.0 for c in BOOK_COLS}
    if q is None or (isinstance(q, float) and pd.isna(q)):
        return out
    if isinstance(q, str):
        matches = _LEVEL_RE.findall(q)
        if matches:
            for i, (bid_p, bid_v, ask_p, ask_v) in enumerate(matches[:5], 1):
                out[f"a{i}"] = float(ask_p)
                out[f"b{i}"] = float(bid_p)
                out[f"a{i}_v"] = float(ask_v)
                out[f"b{i}_v"] = float(bid_v)
            return out
        try:
            levels = ast.literal_eval(q)
        except Exception:
            try:
                levels = json.loads(q.replace("'", '"'))
            except Exception:
                return out
    else:
        levels = q
    if not isinstance(levels, (list, tuple)):
        return out
    for i, lv in enumerate(levels[:5], 1):
        if not isinstance(lv, dict):
            continue
        out[f"a{i}"] = float(lv.get("ask_p", 0) or 0)
        out[f"b{i}"] = float(lv.get("bid_p", 0) or 0)
        out[f"a{i}_v"] = float(lv.get("ask_v", 0) or 0)
        out[f"b{i}_v"] = float(lv.get("bid_v", 0) or 0)
    return out

def expand_quotes(df: pd.DataFrame) -> pd.DataFrame:
    if "quotes" not in df.columns:
        for c in BOOK_COLS:
            if c not in df.columns:
                df[c] = 0.0
        return df
    book = pd.DataFrame(
        [parse_quotes_cell(q) for q in df["quotes"].tolist()],
        index=df.index,
        columns=BOOK_COLS,
    )
    return pd.concat([df.drop(columns=["quotes"]), book], axis=1)

def drop_lunch_break_rows(df: pd.DataFrame, lg=None) -> pd.DataFrame:
    """Drop ticks strictly between 11:30:00 and 13:00:00 (keep both endpoints)."""
    if df is None or len(df) == 0 or "created_at" not in df.columns:
        return df
    ts = pd.to_datetime(df["created_at"], utc=False)
    if getattr(ts.dt, "tz", None) is not None:
        clock = ts.dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M:%S")
    else:
        clock = ts.dt.strftime("%H:%M:%S")
    keep = ~((clock > LUNCH_START) & (clock < LUNCH_END))
    n_drop = int((~keep).sum())
    if n_drop and lg is not None:
        lg.info("drop lunch-break snapshots %d rows (%s, %s exclusive)",
                n_drop, LUNCH_START, LUNCH_END)
    return df.loc[keep].reset_index(drop=True)

def ensure_pyarrow():
    try:
        import pyarrow  # noqa: F401
        return
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyarrow"])
        import pyarrow  # noqa: F401

def write_tick_fea(df: pd.DataFrame, fea_path: Path) -> None:
    """Write fea with shared schema: symbol=large_string, created_at=us+08, zstd."""
    ensure_pyarrow()
    cols = [c for c in FEA_FRONT_COLS if c in df.columns] + [c for c in BOOK_COLS if c in df.columns]
    out = df[cols].copy()
    # normalize tz to +08:00 wall clock
    ts = pd.to_datetime(out["created_at"], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Shanghai")
    else:
        ts = ts.dt.tz_convert("Asia/Shanghai")
    out["created_at"] = ts

    arrays = {}
    fields = []
    for col in cols:
        if col == "symbol":
            arrays[col] = pa.array(out[col].astype(str).tolist(), type=pa.large_string())
            fields.append((col, pa.large_string()))
        elif col == "created_at":
            arrays[col] = pa.Array.from_pandas(out[col]).cast(pa.timestamp("us", tz="+08:00"))
            fields.append((col, pa.timestamp("us", tz="+08:00")))
        elif col in FEA_INT_COLS:
            arrays[col] = pa.array(pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64"),
                                   type=pa.int64())
            fields.append((col, pa.int64()))
        else:
            arrays[col] = pa.array(pd.to_numeric(out[col], errors="coerce").astype("float64"),
                                   type=pa.float64())
            fields.append((col, pa.float64()))
    table = pa.table(arrays, schema=pa.schema(fields))
    fea_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = fea_path.with_suffix(".fea.tmp")
    if tmp.exists():
        tmp.unlink()
    feather.write_feather(table, tmp, compression=FEATHER_COMPRESSION)
    if fea_path.exists():
        fea_path.unlink()
    tmp.replace(fea_path)

def merge_to_fea(csv_dir, fea_path, lg, drop_lunch=False):
    ensure_pyarrow()
    files = sorted(csv_dir.glob("*.csv"))
    n = len(files)
    lg.info("MERGE start: csv_files=%d -> %s", n, fea_path)
    frames = []
    t0 = time.perf_counter()
    for i, f in enumerate(files, 1):
        if i % 100 == 0 or i == n:
            lg.info("MERGE progress %d/%d elapsed=%.1fs", i, n, time.perf_counter() - t0)
        df = pd.read_csv(f)
        if len(df) == 0:
            continue
        if "symbol" not in df.columns:
            df.insert(0, "symbol", f"SZSE.{f.stem}")
        df = expand_quotes(df)
        if "flag" in df.columns:
            df = df.drop(columns=["flag"])
        frames.append(df)
    if not frames:
        raise RuntimeError("no csv to merge")
    lg.info("MERGE concat %d frames...", len(frames))
    merged = pd.concat(frames, ignore_index=True)
    if "flag" in merged.columns:
        merged = merged.drop(columns=["flag"])
    # pandas 1.5.x: no format="mixed"/"ISO8601"; infer handles +08:00
    merged["created_at"] = pd.to_datetime(merged["created_at"], utc=False)
    front = [c for c in FEA_FRONT_COLS if c in merged.columns]
    cols = front + [c for c in BOOK_COLS if c in merged.columns]
    other = [c for c in merged.columns if c not in cols]
    merged = merged[cols + other]
    lg.info("MERGE sort...")
    merged = merged.sort_values(["symbol", "created_at"]).reset_index(drop=True)
    if drop_lunch:
        merged = drop_lunch_break_rows(merged, lg)
    lg.info("MERGE write feather rows=%d schema=large_string+us+zstd...", len(merged))
    write_tick_fea(merged, fea_path)
    lg.info("merged %d stocks %d rows -> %s (quotes expanded, flag dropped) elapsed=%.1fs",
            len(frames), len(merged), fea_path, time.perf_counter() - t0)
    return {"stocks": len(frames), "rows": len(merged), "fea_path": str(fea_path),
            "size_mb": round(fea_path.stat().st_size / 1024 / 1024, 2),
            "book_cols": list(BOOK_COLS), "dropped_cols": ["flag"],
            "compression": FEATHER_COMPRESSION}

def delete_merged_csv(csv_dir: Path, lg: logging.Logger) -> dict:
    """Remove per-stock CSV after successful fea merge to free disk."""
    removed = 0
    bytes_freed = 0
    for f in csv_dir.glob("*.csv"):
        bytes_freed += f.stat().st_size
        f.unlink()
        removed += 1
    for f in csv_dir.glob("*.empty"):
        f.unlink()
    lg.info("deleted csv after merge: files=%d freed_mb=%.1f",
            removed, bytes_freed / 1024 / 1024)
    return {"removed_csv": removed, "freed_mb": round(bytes_freed / 1024 / 1024, 2)}


def remove_stale_morning_fea(
    fea_dir: Path, date_tag: str, mode: str, lg: logging.Logger
) -> None:
    """Remove the provisional morning panel once the full-day panel is valid."""
    if mode != "daily":
        return
    morning_path = fea_dir / f"sz_morning_{date_tag}.fea"
    if morning_path.exists():
        morning_path.unlink()
        lg.info("removed provisional morning fea after daily merge: %s", morning_path)


def verify_repair_summary(stats):
    issues = stats.get("verify_issues", [])
    repulls = stats.get("verify_repull_counts", {})
    issue_counts = stats.get("verify_issue_counts", {})
    mismatches = [x for x in issues if x["kind"] == "mismatch"]
    return {
        "symbols_with_issues": len(issue_counts),
        "total_issue_events": len(issues),
        "mismatch_count": len(mismatches),
        "repull_count": sum(repulls.values()),
        "repull_symbols": len(repulls),
        "by_symbol": {
            sym: {
                "issue_events": issue_counts.get(sym, 0),
                "repulls": repulls.get(sym, 0),
            }
            for sym in sorted(set(issue_counts) | set(repulls))
        },
        "issues": issues,
    }

def log_verify_summary(lg, stats):
    summary = verify_repair_summary(stats)
    lg.info(
        "VERIFY REPAIR SUMMARY: symbols=%d events=%d mismatch=%d repull=%d",
        summary["symbols_with_issues"], summary["total_issue_events"],
        summary["mismatch_count"], summary["repull_count"],
    )
    if not summary["issues"]:
        lg.info("VERIFY REPAIR: no issues")
        return
    for sym, info in sorted(summary["by_symbol"].items()):
        lg.info(
            "  %s: issue_events=%d repulls=%d",
            sym, info["issue_events"], info["repulls"],
        )
    for item in summary["issues"]:
        lg.info(
            "  [%s] round=%s kind=%s %s",
            item["symbol"], item["round"], item["kind"],
            " ".join(f"{k}={v}" for k, v in item.items()
                     if k not in ("symbol", "round", "kind", "at")),
        )

def build_report(st, stats, merge_info, total_sec, cleanup_info=None):
    syms = st["symbols"]
    per = [x["sec"] for x in stats.get("per_stock_sec", []) if x["sec"] > 0]
    return {
        "started_at": st.get("started_at"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "mode": st.get("mode"),
        "total_sec": round(total_sec, 1),
        "total_min": round(total_sec / 60, 1),
        "counts": {
            "ok": sum(1 for v in syms.values() if v.get("status") == "ok"),
            "empty": sum(1 for v in syms.values() if v.get("status") == "empty"),
            "err": sum(1 for v in syms.values() if v.get("status") == "err"),
            "total": len(syms),
        },
        "total_rows": sum(v.get("rows", 0) for v in syms.values() if v.get("status") == "ok"),
        "disconnects": stats.get("disconnects", 0),
        "disconnect_reasons": stats.get("disconnect_reasons", [])[-50:],
        "per_stock_sec": {
            "median": round(sorted(per)[len(per) // 2], 3) if per else 0,
            "mean": round(sum(per) / len(per), 3) if per else 0,
            "max": round(max(per), 3) if per else 0,
        },
        "verify_rounds": stats.get("verify_rounds", 0),
        "verify_repair": verify_repair_summary(stats),
        "cleanup_empty": cleanup_info,
        "merge": merge_info,
        "failed_symbols": [{"symbol": k, "error": v.get("error")}
                           for k, v in syms.items() if v.get("status") == "err"],
    }

def run(args):
    mode = MODES[args.mode]
    date_root = Path(mode["tick_root"]) / args.date
    csv_dir = date_root
    csv_dir.mkdir(parents=True, exist_ok=True)
    state_path = date_root / "state.json"
    log_path = date_root / "download.log"
    report_path = date_root / "quality_report.json"
    date_tag = args.date.replace("-", "")
    fea_path = Path(args.fea_dir) / f"{mode['fea_prefix']}_{date_tag}.fea"
    start_time, end_time = mode["start"], mode["end"]

    lg = setup_logging(log_path)
    lg.info("START mode=%s date=%s tick=%s fea=%s [%s-%s]",
            args.mode, args.date, date_root, fea_path, start_time, end_time)

    st = load_state(state_path)
    if not st.get("started_at"):
        st["started_at"] = datetime.now().isoformat(timespec="seconds")
    st["mode"] = args.mode

    stats = {
        "disconnects": 0, "disconnect_reasons": [], "per_stock_sec": [],
        "verify_rounds": 0, "verify_issues": [], "verify_issue_counts": {},
        "verify_repull_counts": {},
    }
    t0 = time.perf_counter()

    # --merge-only: skip download/verify, just cleanup + merge existing csv
    if args.merge_only:
        lg.info("MERGE-ONLY mode")
        cleanup_info = cleanup_empty_csv(csv_dir, st, lg)
        mi = merge_to_fea(csv_dir, fea_path, lg, drop_lunch=(args.mode == "daily"))
        remove_stale_morning_fea(Path(args.fea_dir), date_tag, args.mode, lg)
        mi["csv_deleted"] = delete_merged_csv(csv_dir, lg)
        st["finished_at"] = datetime.now().isoformat(timespec="seconds")
        save_state(state_path, st)
        rep = build_report(st, stats, mi, time.perf_counter() - t0, cleanup_info)
        report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        lg.info("DONE %.1f min | fea=%s", rep["total_min"], fea_path)
        return 0

    ensure_auth(lg, stats, token=args.token, serv_addr=args.serv_addr)
    symbols = get_sz_symbols()
    lg.info("symbol count=%d", len(symbols))

    lg.info("DOWNLOAD phase start")
    for i, sym in enumerate(symbols, 1):
        process_symbol(sym, args.date, csv_dir, start_time, end_time, st, lg, stats)
        if i % 100 == 0 or i == len(symbols):
            save_state(state_path, st)
            ok = sum(1 for v in st["symbols"].values() if v.get("status") == "ok")
            err = sum(1 for v in st["symbols"].values() if v.get("status") == "err")
            lg.info("progress %d/%d ok=%d err=%d", i, len(symbols), ok, err)

    skip_verify = args.skip_verify or (args.mode == "morning" and not args.force_verify)
    if skip_verify:
        reason = "--skip-verify" if args.skip_verify else "morning mode"
        lg.info("SKIP verify (%s)", reason)
    else:
        for r in range(1, VERIFY_MAX_ROUNDS + 1):
            miss = verify_and_repair(
                symbols, args.date, csv_dir, start_time, end_time, st, lg, stats, r,
                force_verify=args.force_verify,
            )
            stats["verify_rounds"] = r
            save_state(state_path, st)
            if miss:
                lg.warning("verify round %d retry %d symbols", r, len(miss))
                for sym in miss:
                    note_verify_repull(stats, sym, r, "verify_round_retry")
                    process_symbol(sym, args.date, csv_dir, start_time, end_time, st, lg, stats, force=True)
                save_state(state_path, st)
                if not verify_and_repair(
                    symbols, args.date, csv_dir, start_time, end_time, st, lg, stats, r,
                    force_verify=True,  # just-repaired must be rechecked remotely
                ):
                    lg.info("verify round %d passed", r)
                    break
            else:
                lg.info("verify round %d passed", r)
                break

    err = sum(1 for v in st["symbols"].values() if v.get("status") == "err")
    total_sec = time.perf_counter() - t0
    log_verify_summary(lg, stats)
    cleanup_info = cleanup_empty_csv(csv_dir, st, lg)
    save_state(state_path, st)
    if err:
        report_path.write_text(json.dumps(build_report(st, stats, None, total_sec, cleanup_info),
                                             ensure_ascii=False, indent=2), encoding="utf-8")
        lg.error("failed %d symbols, skip merge", err)
        return 1

    mi = merge_to_fea(csv_dir, fea_path, lg, drop_lunch=(args.mode == "daily"))
    remove_stale_morning_fea(Path(args.fea_dir), date_tag, args.mode, lg)
    mi["csv_deleted"] = delete_merged_csv(csv_dir, lg)
    st["finished_at"] = datetime.now().isoformat(timespec="seconds")
    save_state(state_path, st)
    rep = build_report(st, stats, mi, total_sec, cleanup_info)
    report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    lg.info("DONE %.1f min | fea=%s", rep["total_min"], fea_path)
    return 0

def main():
    p = argparse.ArgumentParser(description="GM SZSE tick batch download (morning or daily)")
    p.add_argument("mode", choices=["morning", "daily"],
                   help="morning=09:15-11:30, daily=09:15-15:00")
    p.add_argument("--date", default=DEFAULT_DATE)
    p.add_argument("--fea-dir", default=DEFAULT_FEA_ROOT,
                   help="merged feather output directory")
    p.add_argument("--token", default=None,
                   help="GM token; else GM_TOKEN / data/gm_token.txt / Windows goldminer log")
    p.add_argument("--serv-addr", default=DEFAULT_SERV_ADDR,
                   help="terminal gateway addr (remote tunnel: 127.0.0.1:7001)")
    p.add_argument("--force-verify", action="store_true",
                   help="re-fetch all symbols from GM during verify (slow)")
    p.add_argument("--skip-verify", action="store_true",
                   help="skip post-download re-fetch verify")
    p.add_argument("--merge-only", action="store_true",
                   help="skip download/verify; only cleanup + merge csv -> fea")
    sys.exit(run(p.parse_args()))

if __name__ == "__main__":
    main()