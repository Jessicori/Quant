# -*- coding: utf-8 -*-
"""GM SZSE 5min bar batch downloader via reverse tunnel.

Modes:
  morning  09:15-11:30  -> data/raw_data_old/5m/morning/{date}/{code}.csv
  daily    09:15-15:00  -> data/raw_data_old/5m/daily/{date}/{code}.csv
Merged feather -> data/raw_data_old/5m/fea/sz_{mode}_{YYYYMMDD}.fea

Schema is identical to existing BS/RQ 5m fea (via write_fea):
    symbol(large_string), open/high/low/close(float64),
    volume(int64), amount(float64), created_at=eob timestamp[us, tz=+08:00]
    sorted by (symbol, created_at), zstd.

GM omits no-trade 5m bars. Missing bars are forward-filled from the last
snapshot to match BS/RQ empty-bar layout (see fill_missing_bars).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from gm.api import *

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from build_bs5m_daily_fea import FEA_COLUMNS, verify_fea_file, write_fea  # noqa: E402

DEFAULT_DATE = "2026-08-13"
K5M_MORNING_ROOT = "/home/wzw/Quant/data/raw_data_old/5m/morning"
K5M_DAILY_ROOT = "/home/wzw/Quant/data/raw_data_old/5m/daily"
DEFAULT_FEA_ROOT = "/home/wzw/Quant/data/raw_data_old/5m/fea"
DEFAULT_SERV_ADDR = "127.0.0.1:7001"
DEFAULT_TOKEN_FILES = (
    "/home/wzw/Quant/data/gm_token.txt",
    str(Path.home() / ".gm_token"),
)

MODES = {
    "morning": {
        "start": "09:15:00",
        "end": "11:30:00",
        "csv_root": K5M_MORNING_ROOT,
        "fea_prefix": "sz_morning",
    },
    "daily": {
        "start": "09:15:00",
        "end": "15:00:00",
        "csv_root": K5M_DAILY_ROOT,
        "fea_prefix": "sz_daily",
    },
}
FREQUENCY = "300s"
FIELDS = "symbol,open,high,low,close,volume,amount,eob"
ROW_LIMIT = 80
MAX_RETRIES, RETRY_BASE_SEC, VERIFY_MAX_ROUNDS = 8, 2.0, 5
RECONNECT_ERRORS = ("1001", "1010", "1014", "1100", "1101", "1200", "1201", "3001",
                    "timeout", "Timeout")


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


def setup_logging(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("gm_5m")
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
    raise RuntimeError(
        "token not found: set GM_TOKEN, write data/gm_token.txt, or pass --token"
    )


def ensure_auth(lg, stats, token: str | None = None, serv_addr: str | None = None):
    serv_addr = serv_addr or stats.get("serv_addr") or DEFAULT_SERV_ADDR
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
    cols = [c for c in ["created_at", "close", "volume"] if c in df.columns]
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


def fill_missing_bars(df: pd.DataFrame, clock_grid: list[str]) -> pd.DataFrame:
    """Fill GM-omitted no-trade 5m bars to match BS/RQ empty-bar layout.

    Observed on data/raw_data_old/5m/fea:
      BS (2020-2025): after the first real bar, a no-trade slot is stored as
        open=high=low=close=previous close, volume=0, amount=0.
        Leading bars before the first trade are omitted (no pre_close bfill).
        Fully halted names (no bar all day) are not written.
      RQ (2026): same OHLCV fill from previous close; additionally writes
        all-zero halted names using pre_close. We do not invent those: GM
        sent no snapshot, same as BS.

    Only forward-fill from the last real snapshot; never bfill.
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=FEA_COLUMNS)
    clock_grid = list(clock_grid)
    if not clock_grid:
        return df.reset_index(drop=True)
    frames = []
    n_filled = 0
    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("created_at").drop_duplicates("created_at", keep="last")
        if g.empty:
            continue
        base = pd.Timestamp(g["created_at"].iloc[0])
        full_idx = pd.DatetimeIndex(
            [base.replace(hour=int(c[:2]), minute=int(c[3:5]), second=int(c[6:8]),
                          microsecond=0)
             for c in clock_grid],
            name="created_at",
        )
        aligned = g.set_index("created_at").reindex(full_idx)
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


def gm_bars_to_fea(df: pd.DataFrame, keep_clocks) -> pd.DataFrame:
    """GM 300s bars -> existing 5m fea columns. created_at = eob."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=FEA_COLUMNS)
    out = df.copy()
    if "symbol" not in out.columns:
        raise ValueError("missing symbol")
    ts_col = "eob" if "eob" in out.columns else "created_at"
    if ts_col not in out.columns:
        raise ValueError("missing eob/created_at")
    ts = pd.to_datetime(out[ts_col], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Shanghai")
    else:
        ts = ts.dt.tz_convert("Asia/Shanghai")
    clock = ts.dt.strftime("%H:%M:%S")
    mask = clock.isin(keep_clocks)
    out = out.loc[mask].copy()
    ts = ts.loc[mask]
    if out.empty:
        return pd.DataFrame(columns=FEA_COLUMNS)
    vol = pd.to_numeric(out["volume"], errors="coerce")
    result = pd.DataFrame({
        "symbol": out["symbol"].astype(str).to_numpy(),
        "open": pd.to_numeric(out["open"], errors="coerce").astype("float64").to_numpy(),
        "high": pd.to_numeric(out["high"], errors="coerce").astype("float64").to_numpy(),
        "low": pd.to_numeric(out["low"], errors="coerce").astype("float64").to_numpy(),
        "close": pd.to_numeric(out["close"], errors="coerce").astype("float64").to_numpy(),
        "volume": vol.round().fillna(0).astype("int64").to_numpy(),
        "amount": pd.to_numeric(out["amount"], errors="coerce").astype("float64").to_numpy(),
    })
    # keep +08:00 wall clock; Series.values would drop tz and become UTC naive
    result["created_at"] = pd.DatetimeIndex(ts).tz_convert("Asia/Shanghai")
    result = result.dropna(subset=["open", "high", "low", "close", "amount"])
    result = result.reset_index(drop=True)
    clocks = keep_clocks if isinstance(keep_clocks, list) else sorted(keep_clocks)
    return fill_missing_bars(result, clocks)


def fetch_bars(sym, date, start_time, end_time, keep_clocks, lg, stats):
    t0 = time.perf_counter()
    last = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = history(
                symbol=sym, frequency=FREQUENCY,
                start_time=f"{date} {start_time}", end_time=f"{date} {end_time}",
                fields=FIELDS, df=True,
            )
            el = time.perf_counter() - t0
            if raw is not None and len(raw) > ROW_LIMIT:
                return None, el, f"rows>{ROW_LIMIT}"
            df = gm_bars_to_fea(raw, keep_clocks)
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


def process_symbol(sym, date, csv_dir, start_time, end_time, keep_clocks,
                   st, lg, stats, force=False):
    path, marker = csv_path(csv_dir, sym), empty_marker(csv_dir, sym)
    rec = st["symbols"].get(sym, {})
    if not force and rec.get("status") == "empty":
        return "empty"
    if not force and rec.get("status") == "ok" and path.exists() and path.stat().st_size > 50:
        return "ok"
    df, el, err = fetch_bars(sym, date, start_time, end_time, keep_clocks, lg, stats)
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
        "filled": int(getattr(df, "attrs", {}).get("n_filled", 0)),
        "first_ts": str(df.iloc[0]["created_at"]), "last_ts": str(df.iloc[-1]["created_at"]),
        "elapsed": round(el, 3), "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    lg.info("OK %s rows=%d filled=%d %.2fs",
            sym, len(df), st["symbols"][sym]["filled"], el)
    return "ok"


def _symbol_done(sym, csv_dir, st, force=False):
    rec = st["symbols"].get(sym, {})
    path = csv_path(csv_dir, sym)
    if not force and rec.get("status") == "empty":
        return "empty"
    if not force and rec.get("status") == "ok" and path.exists() and path.stat().st_size > 50:
        return "ok"
    return None


def fetch_bars_batch(symbols, date, start_time, end_time, keep_clocks, lg, stats):
    if len(symbols) == 1:
        df, el, err = fetch_bars(symbols[0], date, start_time, end_time, keep_clocks, lg, stats)
        if err:
            return None, el, err
        return {symbols[0]: df}, el, None
    t0 = time.perf_counter()
    last = None
    joined = ",".join(symbols)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = history(
                symbol=joined, frequency=FREQUENCY,
                start_time=f"{date} {start_time}", end_time=f"{date} {end_time}",
                fields=FIELDS, df=True,
            )
            el = time.perf_counter() - t0
            df = gm_bars_to_fea(raw, keep_clocks)
            out = {}
            if df is not None and len(df):
                n_filled = int(getattr(df, "attrs", {}).get("n_filled", 0))
                for sym, g in df.groupby("symbol", sort=False):
                    part = g.reset_index(drop=True)
                    part.attrs["n_filled"] = 0
                    out[str(sym)] = part
                if n_filled and out:
                    # attribute fill count onto first part only; per-symbol filled
                    # is recomputed from volume==0 after first real bar if needed
                    pass
            return out, el, None
        except Exception as e:
            last = str(e)
            if is_transient(e):
                stats["disconnects"] += 1
                stats["disconnect_reasons"].append(f"batch a{attempt}: {e}")
                wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
                lg.warning("retry batch #%d n=%d wait=%.1fs %s", attempt, len(symbols), wait, e)
                time.sleep(wait)
                try:
                    ensure_auth(lg, stats)
                except Exception as ae:
                    lg.warning("reauth fail %s", ae)
            else:
                return None, time.perf_counter() - t0, last
    return None, time.perf_counter() - t0, last


def process_symbol_batch(symbols, date, csv_dir, start_time, end_time, keep_clocks,
                         st, lg, stats, state_path, force=False, batch_size=1):
    pending = [s for s in symbols if _symbol_done(s, csv_dir, st, force=force) is None]
    if not pending:
        return
    batch_size = max(1, int(batch_size))
    lg.info("DOWNLOAD pending=%d batch_size=%d", len(pending), batch_size)
    n = len(pending)
    done_n = 0
    for i in range(0, n, batch_size):
        chunk = pending[i:i + batch_size]
        grouped, el, err = fetch_bars_batch(
            chunk, date, start_time, end_time, keep_clocks, lg, stats,
        )
        per = el / max(len(chunk), 1)
        if err or grouped is None:
            lg.warning("batch fail n=%d %s; fallback one-by-one", len(chunk), err)
            for sym in chunk:
                process_symbol(sym, date, csv_dir, start_time, end_time, keep_clocks,
                               st, lg, stats, force=True)
        else:
            for sym in chunk:
                stats["per_stock_sec"].append({"symbol": sym, "sec": round(per, 3)})
                df = grouped.get(sym)
                path, marker = csv_path(csv_dir, sym), empty_marker(csv_dir, sym)
                if df is None or len(df) == 0:
                    if path.exists():
                        path.unlink()
                    marker.write_text(json.dumps({"symbol": sym}), encoding="utf-8")
                    st["symbols"][sym] = {
                        "status": "empty", "rows": 0, "elapsed": round(per, 3),
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                    }
                else:
                    if marker.exists():
                        marker.unlink()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    df.to_csv(path, index=False, encoding="utf-8-sig")
                    st["symbols"][sym] = {
                        "status": "ok", "rows": len(df), "fingerprint": df_fp(df),
                        "filled": int((df["volume"] == 0).sum()),
                        "first_ts": str(df.iloc[0]["created_at"]),
                        "last_ts": str(df.iloc[-1]["created_at"]),
                        "elapsed": round(per, 3),
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                    }
        done_n += len(chunk)
        if done_n % 200 == 0 or done_n >= n:
            save_state(state_path, st)
            ok = sum(1 for v in st["symbols"].values() if v.get("status") == "ok")
            err_n = sum(1 for v in st["symbols"].values() if v.get("status") == "err")
            lg.info("progress %d/%d ok=%d err=%d", done_n, n, ok, err_n)


def verify_and_repair(symbols, date, csv_dir, start_time, end_time, keep_clocks,
                      st, lg, stats, round_i, force_verify=False):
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
        if (not force_verify) and rec.get("verified_at") and path.stat().st_size > 50:
            skipped += 1
            continue
        checked += 1
        local = gm_bars_to_fea(pd.read_csv(path), keep_clocks)
        if len(local) == 0:
            missing.append(sym)
            note_verify_issue(stats, sym, round_i, "empty_csv")
            continue
        df, _, err = fetch_bars(sym, date, start_time, end_time, keep_clocks, lg, stats)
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


def merge_to_fea(csv_dir, fea_path, keep_clocks, lg):
    files = sorted(csv_dir.glob("*.csv"))
    n = len(files)
    lg.info("MERGE start: csv_files=%d -> %s", n, fea_path)
    frames = []
    t0 = time.perf_counter()
    for i, f in enumerate(files, 1):
        if i % 100 == 0 or i == n:
            lg.info("MERGE progress %d/%d elapsed=%.1fs", i, n, time.perf_counter() - t0)
        raw = pd.read_csv(f)
        if len(raw) == 0:
            continue
        if "symbol" not in raw.columns:
            raw.insert(0, "symbol", f"SZSE.{f.stem}")
        df = gm_bars_to_fea(raw, keep_clocks)
        if len(df) == 0:
            continue
        frames.append(df)
    if not frames:
        raise RuntimeError("no csv to merge")
    lg.info("MERGE concat %d frames...", len(frames))
    merged = pd.concat(frames, ignore_index=True)
    merged = merged[FEA_COLUMNS]
    n_by = merged.groupby("symbol").size()
    n_expect = len(keep_clocks)
    lg.info("MERGE bars: zero_vol=%d full=%d short=%d expected=%d",
            int((merged["volume"] == 0).sum()),
            int((n_by == n_expect).sum()), int((n_by < n_expect).sum()), n_expect)
    lg.info("MERGE write feather rows=%d schema=5m-fea...", len(merged))
    write_fea(merged, fea_path)
    verify_fea_file(fea_path)
    lg.info("merged %d stocks %d rows -> %s elapsed=%.1fs",
            len(frames), len(merged), fea_path, time.perf_counter() - t0)
    return {
        "stocks": len(frames),
        "rows": len(merged),
        "fea_path": str(fea_path),
        "size_mb": round(fea_path.stat().st_size / 1024 / 1024, 2),
        "columns": list(FEA_COLUMNS),
        "compression": "zstd",
    }


def delete_merged_csv(csv_dir: Path, lg: logging.Logger) -> dict:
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
        lg.info("  %s: issue_events=%d repulls=%d",
                sym, info["issue_events"], info["repulls"])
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
        "frequency": FREQUENCY,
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
    csv_root = Path(args.csv_root) if getattr(args, "csv_root", None) else Path(mode["csv_root"])
    date_root = csv_root / args.date
    csv_dir = date_root
    csv_dir.mkdir(parents=True, exist_ok=True)
    state_path = date_root / "state.json"
    log_path = date_root / "download.log"
    report_path = date_root / "quality_report.json"
    date_tag = args.date.replace("-", "")
    fea_path = Path(args.fea_dir) / f"{mode['fea_prefix']}_{date_tag}.fea"
    start_time, end_time = mode["start"], mode["end"]
    keep_clocks = bar_clocks(args.mode)

    lg = setup_logging(log_path)
    lg.info("START mode=%s date=%s csv=%s fea=%s [%s-%s] freq=%s clocks=%d",
            args.mode, args.date, date_root, fea_path, start_time, end_time,
            FREQUENCY, len(keep_clocks))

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

    if args.merge_only:
        lg.info("MERGE-ONLY mode")
        cleanup_info = cleanup_empty_csv(csv_dir, st, lg)
        mi = merge_to_fea(csv_dir, fea_path, keep_clocks, lg)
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

    lg.info("DOWNLOAD phase start batch_size=%d", getattr(args, "batch_size", 1))
    process_symbol_batch(
        symbols, args.date, csv_dir, start_time, end_time, keep_clocks,
        st, lg, stats, state_path, batch_size=getattr(args, "batch_size", 1),
    )
    save_state(state_path, st)

    skip_verify = getattr(args, "skip_verify", False) or (
        args.mode == "morning" and not args.force_verify
    )
    if skip_verify:
        reason = "--skip-verify" if getattr(args, "skip_verify", False) else "morning mode"
        lg.info("SKIP verify (%s)", reason)
    else:
        for r in range(1, VERIFY_MAX_ROUNDS + 1):
            miss = verify_and_repair(
                symbols, args.date, csv_dir, start_time, end_time, keep_clocks,
                st, lg, stats, r, force_verify=args.force_verify,
            )
            stats["verify_rounds"] = r
            save_state(state_path, st)
            if miss:
                lg.warning("verify round %d retry %d symbols", r, len(miss))
                for sym in miss:
                    note_verify_repull(stats, sym, r, "verify_round_retry")
                    process_symbol(sym, args.date, csv_dir, start_time, end_time, keep_clocks,
                                   st, lg, stats, force=True)
                save_state(state_path, st)
                if not verify_and_repair(
                    symbols, args.date, csv_dir, start_time, end_time, keep_clocks,
                    st, lg, stats, r, force_verify=True,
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

    mi = merge_to_fea(csv_dir, fea_path, keep_clocks, lg)
    remove_stale_morning_fea(Path(args.fea_dir), date_tag, args.mode, lg)
    mi["csv_deleted"] = delete_merged_csv(csv_dir, lg)
    st["finished_at"] = datetime.now().isoformat(timespec="seconds")
    save_state(state_path, st)
    rep = build_report(st, stats, mi, total_sec, cleanup_info)
    report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    lg.info("DONE %.1f min | fea=%s", rep["total_min"], fea_path)
    return 0


def main():
    p = argparse.ArgumentParser(description="GM SZSE 5min bar batch download (morning or daily)")
    p.add_argument("mode", choices=["morning", "daily"],
                   help="morning=09:15-11:30 (24 bars), daily=09:15-15:00 (48 bars)")
    p.add_argument("--date", default=DEFAULT_DATE)
    p.add_argument("--fea-dir", default=DEFAULT_FEA_ROOT,
                   help="merged feather output directory")
    p.add_argument("--csv-root", default=None,
                   help="override per-day csv/state root (default: data/raw_data_old/5m/daily or morning)")
    p.add_argument("--token", default=None,
                   help="GM token; else GM_TOKEN / data/gm_token.txt")
    p.add_argument("--serv-addr", default=DEFAULT_SERV_ADDR,
                   help="terminal gateway addr (remote tunnel: 127.0.0.1:7001)")
    p.add_argument("--force-verify", action="store_true",
                   help="re-fetch all symbols from GM during verify (slow)")
    p.add_argument("--merge-only", action="store_true",
                   help="skip download/verify; only cleanup + merge csv -> fea")
    p.add_argument("--skip-verify", action="store_true",
                   help="skip post-download re-fetch verify (faster historical backfill)")
    p.add_argument("--batch-size", type=int, default=1,
                   help="comma-join this many symbols per history() call (1=original)")
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()
