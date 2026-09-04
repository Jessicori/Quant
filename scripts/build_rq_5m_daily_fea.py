#!/usr/bin/env python3
"""从 RQData 拉深市 5 分钟 K，写成与 BS_5m 相同的每日 fea。

输出: data/raw_data_old/5m/fea/sz_daily_{YYYYMMDD}.fea
列: symbol(SZSE.xxxxxx), open/high/low/close, volume, amount, created_at(+08:00)
不复权 (adjust_type=none)。教育版日流量约 200MB，全深市一天约 5.5MB。

示例:
  python3 scripts/build_rq_5m_daily_fea.py --start 2026-01-01 --end 2026-05-31
  python3 scripts/build_rq_5m_daily_fea.py --start 2026-01-01 --end 2026-05-31 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd
import pytz
import rqdatac as rq
from tqdm import tqdm

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from build_bs5m_daily_fea import FEA_COLUMNS, TZ_SH, write_fea  # noqa: E402

OUT_DIR = _SCRIPT_DIR.parent / "data" / "raw_data_old" / "5m" / "fea"
META_DIR = OUT_DIR / "_meta"
FIELDS = ["open", "high", "low", "close", "volume", "total_turnover"]
QUOTA_RESERVE_BYTES = 8 * 1024 * 1024  # 留一天余量 + 余量


def _as_date(x) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return pd.Timestamp(x).date()


def xshe_to_gm(oid: str) -> str:
    code, mkt = str(oid).split(".")
    if mkt == "XSHE":
        return f"SZSE.{code}"
    if mkt == "XSHG":
        return f"SHSE.{code}"
    raise ValueError(f"unsupported order_book_id: {oid}")


def sz_universe(start: str, end: str) -> List[str]:
    ins = rq.all_instruments(type="CS")
    sz = ins[ins["exchange"] == "XSHE"].copy()
    start_d = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_d = pd.Timestamp(end).strftime("%Y-%m-%d")
    listed = sz["listed_date"].astype(str)
    delisted = sz["de_listed_date"].astype(str)
    keep = (listed <= end_d) & ((delisted == "0000-00-00") | (delisted >= start_d))
    ids = sorted(sz.loc[keep, "order_book_id"].astype(str).unique())
    if not ids:
        raise RuntimeError("empty SZ universe")
    return ids


def rq_bars_to_fea(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=FEA_COLUMNS)
    out = df.reset_index()
    ts = pd.to_datetime(out["datetime"], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize(TZ_SH)
    else:
        ts = ts.dt.tz_convert(TZ_SH)
    vol = pd.to_numeric(out["volume"], errors="coerce")
    amt = pd.to_numeric(out["total_turnover"], errors="coerce")
    result = pd.DataFrame({
        "symbol": out["order_book_id"].map(xshe_to_gm),
        "open": pd.to_numeric(out["open"], errors="coerce").astype("float64"),
        "high": pd.to_numeric(out["high"], errors="coerce").astype("float64"),
        "low": pd.to_numeric(out["low"], errors="coerce").astype("float64"),
        "close": pd.to_numeric(out["close"], errors="coerce").astype("float64"),
        "volume": vol.round().fillna(0).astype("int64"),
        "amount": amt.astype("float64"),
        "created_at": ts,
    })
    result = result.dropna(subset=["open", "high", "low", "close", "amount"])
    return result.reset_index(drop=True)


def quota_snapshot() -> dict:
    q = rq.user.get_quota()
    return {
        "bytes_used": int(q["bytes_used"]),
        "bytes_limit": float(q["bytes_limit"]),
        "remaining_bytes": int(q["bytes_limit"] - q["bytes_used"]),
        "remaining_days": q.get("remaining_days"),
        "license_type": q.get("license_type"),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pull RQData SZ 5m into daily fea")
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--end", default="2026-05-31")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--min-remaining-mb", type=float, default=8.0,
                   help="stop before a pull if remaining quota below this")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    rq.init()
    days = [_as_date(d) for d in rq.get_trading_dates(start_date=args.start, end_date=args.end)]
    if not days:
        raise SystemExit(f"no trading days in [{args.start}, {args.end}]")
    ids = sz_universe(args.start, args.end)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    log_path = META_DIR / "rq5m_pull.jsonl"

    q0 = quota_snapshot()
    print(
        f"RQ 5m SZ | {days[0]}~{days[-1]} n_days={len(days)} universe={len(ids)} "
        f"| quota {q0['bytes_used']/1e6:.1f}/{q0['bytes_limit']/1e6:.0f} MB "
        f"remain={q0['remaining_bytes']/1e6:.1f} MB",
        flush=True,
    )

    n_ok = n_skip = n_empty = n_stop = 0
    for day in tqdm(days, desc="RQ 5m", unit="day"):
        fea_path = out_dir / f"sz_daily_{day.strftime('%Y%m%d')}.fea"
        if args.skip_existing and fea_path.exists() and fea_path.stat().st_size > 0:
            n_skip += 1
            continue
        q = quota_snapshot()
        if q["remaining_bytes"] < args.min_remaining_mb * 1024 * 1024:
            print(
                f"\n[quota] remaining {q['remaining_bytes']/1e6:.1f} MB < "
                f"{args.min_remaining_mb} MB, stop at {day}",
                flush=True,
            )
            n_stop += 1
            break
        used0 = q["bytes_used"]
        df = rq.get_price(
            ids,
            start_date=day.strftime("%Y-%m-%d"),
            end_date=day.strftime("%Y-%m-%d"),
            frequency="5m",
            adjust_type="none",
            fields=FIELDS,
            skip_suspended=False,
            expect_df=True,
        )
        used1 = quota_snapshot()["bytes_used"]
        part = rq_bars_to_fea(df)
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "date": day.isoformat(),
            "bytes": int(used1 - used0),
            "n_rows": int(len(part)),
            "n_symbols": int(part["symbol"].nunique()) if len(part) else 0,
        }
        if part.empty:
            n_empty += 1
            rec["status"] = "empty"
            with open(log_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        write_fea(part, fea_path)
        rec["status"] = "ok"
        rec["fea"] = str(fea_path.name)
        rec["size"] = fea_path.stat().st_size
        with open(log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_ok += 1

    q1 = quota_snapshot()
    summary = {
        "ok": n_ok,
        "skip": n_skip,
        "empty": n_empty,
        "stopped_quota": bool(n_stop),
        "quota_used_mb": round((q1["bytes_used"] - q0["bytes_used"]) / 1e6, 3),
        "quota_remain_mb": round(q1["remaining_bytes"] / 1e6, 3),
    }
    (META_DIR / "rq5m_summary.json").write_text(json.dumps(summary, indent=2))
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
