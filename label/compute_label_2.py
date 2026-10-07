#!/usr/bin/env python3
"""
按执行日写 label_2：D 13:00 买入、D+1 13:00 卖出（与旧公式相同）。

  买：D 日 5m 的 13:00 价 = 13:05 bar open（缺则 hhmm>=13:00 第一根）
  卖：D+1 日 5m 同样取 13:05 open
  y(D) = p_sell(D+1) / p_buy(D) - 1

股票池 = 当日 5m ∪ 次日 5m，含退市票。不筛旧官方矩形。
默认用当日 adj_factor_bwd_acc 把买卖价复权后再比价；--skip-adjust 用未复权价。

  输入: data/raw_data/5m/fea/sz_daily_{D,D+1}.fea
        data/raw_data/adj_factor/fea/sz_daily_{D,D+1}.fea
  输出: label/label_2/{YYYYMMDD}.fea  列 code, y
        规格 label/meta/label_2_spec.json

不覆盖 label_1。默认不改 label_2.fea 长表；全量后可 --merge。

Usage:
  python3 /home/wzw/Quant/label/compute_label_2.py --smoke
  python3 /home/wzw/Quant/label/compute_label_2.py --date 20240102
  python3 /home/wzw/Quant/label/compute_label_2.py --start 2021-01-04 --end 2026-09-10
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
from tqdm import tqdm

QUANT_ROOT = Path("/home/wzw/Quant")
LABEL_ROOT = Path(__file__).resolve().parent
FIVE_M_DIR = QUANT_ROOT / "data" / "raw_data" / "5m" / "fea"
ADJ_DIR = QUANT_ROOT / "data" / "raw_data" / "adj_factor" / "fea"
OUT_DIR = LABEL_ROOT / "label_2"
SPEC_PATH = LABEL_ROOT / "meta" / "label_2_spec.json"
CALENDAR_PATH = LABEL_ROOT / "meta" / "trade_calendar.json"
LONG_TABLE = LABEL_ROOT / "label_2.fea"

ENTRY_HHMM = 1305
SMOKE_DATE = "20240102"

LABEL_SPEC_BASE = {
    "name": "ret_1300_buy_d1_1300",
    "execution_day": "D",
    "signal_day": "D-1",
    "entry": "D 13:05 bar open (proxy for 13:00 buy)",
    "exit": "D+1 13:05 bar open (proxy for 13:00 sell)",
    "formula": "y(D) = p_sell(D+1) / p_buy(D) - 1",
    "date_semantics": "date is the actual execution day",
    "column": "y",
    "holding_window": "D 13:00 → D+1 13:00 (one full trading day)",
    "universe": "union of D 5m codes and D+1 5m codes, including delisted",
}


def to_sz_code(symbol: object) -> str:
    text = str(symbol).strip()
    upper = text.upper()
    if upper.startswith("SZSE."):
        return "sz." + text.split(".", 1)[1]
    if text.lower().startswith("sz."):
        return "sz." + text.split(".", 1)[1]
    digits = "".join(ch for ch in text if ch.isdigit())[-6:]
    return f"sz.{digits}"


def _day_str(value: object) -> str:
    return str(value).replace("-", "").replace("/", "")[:8]


def five_m_path(date: str, five_m_dir: Path = FIVE_M_DIR) -> Optional[Path]:
    fp = five_m_dir / f"sz_daily_{_day_str(date)}.fea"
    return fp if fp.exists() else None


def adj_path(date: str, adj_dir: Path = ADJ_DIR) -> Optional[Path]:
    fp = adj_dir / f"sz_daily_{_day_str(date)}.fea"
    return fp if fp.exists() else None


def _read_table(path: Path, columns: Sequence[str] | None = None) -> pa.Table:
    with pa.memory_map(str(path), "r") as src:
        table = ipc.open_file(src).read_all()
    if columns is None:
        return table
    missing = [c for c in columns if c not in table.column_names]
    if missing:
        raise ValueError(f"{path} missing columns {missing}")
    return table.select(list(columns))


def extract_1300_observations(bars: pd.DataFrame) -> pd.DataFrame:
    """Keep the selected bar alongside its price; preserve legacy first-non-null rules."""
    if bars.empty:
        return pd.DataFrame(columns=["p_entry", "bar_hhmm", "fallback"],
                            index=pd.Index([], name="code"))
    df = bars.copy()
    if "hhmm" not in df.columns:
        if "created_at" not in df.columns:
            raise ValueError("need created_at or hhmm")
        hhmm = pd.to_datetime(df["created_at"], utc=True).dt.tz_convert(
            "Asia/Shanghai"
        ).dt.strftime("%H%M")
        df["hhmm"] = pd.to_numeric(hhmm, errors="coerce")
    if "code" not in df.columns:
        df["code"] = df["symbol"].map(to_sz_code)
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df = df.sort_values(["code", "hhmm"], kind="mergesort")
    pm = df.loc[df["hhmm"] >= 1300]
    # groupby.first() historically skipped null opens, but NOT zero/negative/inf.
    usable = pm.loc[pm["open"].notna()]
    first = usable.drop_duplicates("code").set_index("code")
    exact = usable.loc[usable["hhmm"] == ENTRY_HHMM].drop_duplicates("code").set_index("code")
    chosen = exact[["open", "hhmm"]].combine_first(first[["open", "hhmm"]])
    chosen = chosen.reindex(sorted(pm["code"].unique()))
    chosen.index.name = "code"
    chosen = chosen.rename(columns={"open": "p_entry", "hhmm": "bar_hhmm"})
    bad = ~np.isfinite(chosen["p_entry"]) | (chosen["p_entry"] <= 0)
    chosen.loc[bad, "p_entry"] = np.nan
    chosen["fallback"] = chosen["bar_hhmm"].notna() & chosen["bar_hhmm"].ne(ENTRY_HHMM)
    return chosen


def extract_1300_open_from_5m_day(bars: pd.DataFrame) -> pd.Series:
    return extract_1300_observations(bars)["p_entry"].astype(float).rename("p_entry")


def extract_1300_observations_from_path(path: Path) -> pd.DataFrame:
    table = _read_table(path, ["symbol", "open", "created_at"])
    # Keep the same Arrow timezone interpretation as the existing price loader.
    hhmm = pc.cast(pc.strftime(table["created_at"], format="%H%M"), pa.int32())
    table = (table.select(["symbol", "open"]).append_column("hhmm", hhmm)
             .filter(pc.greater_equal(hhmm, 1300)))
    return extract_1300_observations(table.to_pandas())


def extract_1300_open_from_5m_path(path: Path) -> pd.Series:
    return extract_1300_observations_from_path(path)["p_entry"].astype(float).rename("p_entry")


def load_adj(date: str, adj_dir: Path = ADJ_DIR) -> pd.Series:
    path = adj_path(date, adj_dir)
    if path is None:
        return pd.Series(dtype=float, name="adj")
    table = _read_table(path, ["symbol", "adj_factor_bwd_acc"])
    df = table.to_pandas()
    codes = df["symbol"].map(to_sz_code)
    adj = pd.to_numeric(df["adj_factor_bwd_acc"], errors="coerce")
    out = pd.Series(adj.to_numpy(), index=pd.Index(codes, name="code"), name="adj")
    out = out.groupby(level=0, sort=False).last()
    out[(~np.isfinite(out)) | (out <= 0)] = np.nan
    return out


def apply_adj(px: pd.Series, adj: pd.Series) -> pd.Series:
    if px.empty:
        return px
    if adj is None or adj.empty:
        return px.astype(float)
    factor = adj.reindex(px.index).fillna(1.0).astype(float)
    return px.astype(float) * factor


def build_y(p_buy: pd.Series, p_sell: pd.Series) -> pd.DataFrame:
    codes = sorted(set(p_buy.index) | set(p_sell.index))
    buy = pd.to_numeric(p_buy.reindex(codes), errors="coerce").to_numpy(dtype=float)
    sell = pd.to_numeric(p_sell.reindex(codes), errors="coerce").to_numpy(dtype=float)
    y = sell / buy - 1.0
    bad = (~np.isfinite(buy)) | (~np.isfinite(sell)) | (buy <= 0)
    y[bad] = np.nan
    return pd.DataFrame({"code": codes, "y": y})


def write_fea(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def load_calendar(start: str | None = None, end: str | None = None) -> list[str]:
    start = _day_str(start) if start else "00000000"
    end = _day_str(end) if end else "99999999"
    if CALENDAR_PATH.exists():
        obj = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
        dates = [_day_str(d) for d in (obj.get("dates") or [])]
        hit = [d for d in dates if start <= d <= end]
        if hit:
            return hit
    return []


def next_trade_day(day: str, calendar: Sequence[str]) -> Optional[str]:
    day = _day_str(day)
    try:
        i = list(calendar).index(day)
    except ValueError:
        return None
    if i + 1 >= len(calendar):
        return None
    return calendar[i + 1]


def list_5m_dates(five_m_dir: Path = FIVE_M_DIR) -> list[str]:
    return sorted(p.stem.split("_")[-1] for p in five_m_dir.glob("sz_daily_*.fea"))


def process_date(
    date: str,
    next_date: str,
    *,
    five_m_dir: Path = FIVE_M_DIR,
    adj_dir: Path = ADJ_DIR,
    out_dir: Path = OUT_DIR,
    skip_existing: bool = False,
    skip_adjust: bool = False,
) -> dict:
    date = _day_str(date)
    next_date = _day_str(next_date)
    out_path = out_dir / f"{date}.fea"
    if skip_existing and out_path.exists():
        return {
            "date": date,
            "next": next_date,
            "status": "skip",
            "n": None,
            "n_valid": None,
        }
    bpath = five_m_path(date, five_m_dir)
    spath = five_m_path(next_date, five_m_dir)
    if bpath is None or spath is None:
        return {
            "date": date,
            "next": next_date,
            "status": "missing_5m",
            "n": 0,
            "n_valid": 0,
        }

    p_buy = extract_1300_open_from_5m_path(bpath)
    p_sell = extract_1300_open_from_5m_path(spath)
    if not skip_adjust:
        p_buy = apply_adj(p_buy, load_adj(date, adj_dir))
        p_sell = apply_adj(p_sell, load_adj(next_date, adj_dir))
    labels = build_y(p_buy, p_sell)
    write_fea(labels, out_path)
    n_valid = int(np.isfinite(labels["y"].to_numpy(dtype=float)).sum()) if len(labels) else 0
    return {
        "date": date,
        "next": next_date,
        "status": "ok",
        "n": int(len(labels)),
        "n_valid": n_valid,
        "valid_rate": float(n_valid / len(labels)) if len(labels) else float("nan"),
    }


def resolve_pairs(
    dates: Sequence[str],
    calendar: Sequence[str],
    five_m_dir: Path,
) -> list[tuple[str, str]]:
    five_days = set(list_5m_dates(five_m_dir)) if five_m_dir.exists() else set()
    pairs: list[tuple[str, str]] = []
    for d in dates:
        nxt = next_trade_day(d, calendar)
        if nxt is None:
            continue
        if five_days and (d not in five_days or nxt not in five_days):
            continue
        pairs.append((d, nxt))
    return pairs


def refresh_spec(
    out_dir: Path,
    results: Sequence[dict],
    *,
    skip_adjust: bool,
) -> dict:
    files = sorted(out_dir.glob("*.fea"))
    n_ok = sum(1 for r in results if r.get("status") == "ok")
    n_skip = sum(1 for r in results if r.get("status") == "skip")
    n_miss_5m = sum(1 for r in results if r.get("status") == "missing_5m")

    codes: set[str] = set()
    n_rows = 0
    n_valid = 0
    for fp in files:
        table = _read_table(fp, ["code", "y"])
        codes.update(table["code"].to_pylist())
        y = np.asarray(table["y"].to_numpy(), dtype=float)
        n_rows += int(len(y))
        n_valid += int(np.isfinite(y).sum())

    meta = {
        **LABEL_SPEC_BASE,
        "adjust": (
            "raw; --skip-adjust"
            if skip_adjust
            else "raw * adj_factor_bwd_acc on buy day and sell day"
        ),
        "label_dir": str(out_dir),
        "five_m_dir": str(FIVE_M_DIR),
        "adj_dir": str(ADJ_DIR),
        "start": files[0].stem if files else None,
        "end": files[-1].stem if files else None,
        "n_label_days": len(files),
        "n_stocks": len(codes),
        "n_rows": n_rows,
        "valid_rate": float(n_valid / n_rows) if n_rows else float("nan"),
        "n_ok": n_ok,
        "n_skip": n_skip,
        "n_missing_5m": n_miss_5m,
    }
    SPEC_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPEC_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def merge_long_table(in_dir: Path, out_path: Path) -> Path:
    from merge_label_feature import merge_label_fea

    return merge_label_fea(in_dir, out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Daily label_2: D 5m 13:00 open → D+1 5m 13:00 open"
    )
    p.add_argument("--date", default=None, help="single execution day")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--year", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help=f"write {SMOKE_DATE} only")
    p.add_argument("--five-m-dir", default=str(FIVE_M_DIR))
    p.add_argument("--adj-dir", default=str(ADJ_DIR))
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-adjust", action="store_true")
    p.add_argument("--merge", action="store_true", help="merge daily fea → label_2.fea")
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


def resolve_dates(args: argparse.Namespace, five_m_dir: Path) -> list[str]:
    if args.smoke:
        return [SMOKE_DATE]
    if args.date:
        return [_day_str(args.date)]
    if args.year is not None:
        start, end = f"{args.year}0101", f"{args.year}1231"
    else:
        start = args.start or "20210104"
        end = args.end or "20991231"
    start, end = _day_str(start), _day_str(end)
    five_days = set(list_5m_dates(five_m_dir))
    cal = load_calendar(start, end)
    dates = [d for d in cal if start <= d <= end and d in five_days]
    if not dates:
        dates = sorted(d for d in five_days if start <= d <= end)
    return dates


def main() -> int:
    args = parse_args()
    five_m_dir = Path(args.five_m_dir)
    adj_dir = Path(args.adj_dir)
    out_dir = Path(args.out_dir)

    dates = resolve_dates(args, five_m_dir)
    if not dates:
        raise SystemExit("no execution dates in the requested window")
    calendar = load_calendar()
    if not calendar:
        calendar = list_5m_dates(five_m_dir)
    pairs = resolve_pairs(dates, calendar, five_m_dir)
    if not pairs:
        raise SystemExit("no (D, D+1) pairs with 5m on both days")

    print(
        f"[label_2] {len(pairs)} days {pairs[0][0]}–{pairs[-1][0]} "
        f"5m={five_m_dir} → {out_dir} "
        f"adjust={'off' if args.skip_adjust else 'bwd_acc'}",
        flush=True,
    )

    results: list[dict] = []
    workers = max(1, int(args.workers))

    def _one(pair: tuple[str, str]) -> dict:
        d, nxt = pair
        return process_date(
            d,
            nxt,
            five_m_dir=five_m_dir,
            adj_dir=adj_dir,
            out_dir=out_dir,
            skip_existing=args.skip_existing,
            skip_adjust=args.skip_adjust,
        )

    if workers == 1 or len(pairs) == 1:
        for pair in tqdm(pairs, desc="label_2"):
            results.append(_one(pair))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_one, pair): pair for pair in pairs}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="label_2"):
                results.append(fut.result())

    results.sort(key=lambda r: r["date"])
    meta = refresh_spec(out_dir, results, skip_adjust=args.skip_adjust)
    print(
        f"[done] ok={meta['n_ok']} skip={meta['n_skip']} "
        f"missing_5m={meta['n_missing_5m']} "
        f"days={meta['n_label_days']} stocks={meta['n_stocks']} "
        f"valid={meta['valid_rate']:.2%} → {out_dir}",
        flush=True,
    )
    if args.merge:
        merge_long_table(out_dir, LONG_TABLE)
    return 0 if meta["n_ok"] > 0 or meta["n_skip"] > 0 else (1 if meta["n_missing_5m"] else 0)


if __name__ == "__main__":
    sys.exit(main())
