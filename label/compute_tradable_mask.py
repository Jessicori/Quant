#!/usr/bin/env python3
"""
按执行日写早盘末一档盘口金额（无滑点可买/可卖上限）。

仿 label_2：单日文件只有 code 与属性，日期在文件名里。
  输入: data/raw_data/tick/fea/sz_daily_{YYYYMMDD}.fea
        若无 daily 则用 sz_morning_{YYYYMMDD}.fea
  输出: label/tradable_mask/{YYYYMMDD}.fea
        列 code, can_buy, can_sell

规则:
  每支股票取本地时钟 ≤ 11:30:00 的最后一张 tick（含 11:30 午休快照，
  与 mresearch/backtest._read_empty_ask 同一截点）。
  can_buy  = 卖一挂单金额 a1 * a1_v（无滑点可买上限，元）
  can_sell = 买一挂单金额 b1 * b1_v（无滑点可卖上限，元）
  价或量缺失、非有限、或 ≤ 0 → 该侧记 0。

不覆盖日频目录以外的文件，除非显式 --merge 把日文件拼进 label/tradable_mask.fea。

Usage:
  python3 /home/wzw/Quant/label/compute_tradable_mask.py --date 20240102
  python3 /home/wzw/Quant/label/compute_tradable_mask.py \\
    --start 2024-01-01 --end 2024-12-31 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
from tqdm import tqdm

QUANT_ROOT = Path("/home/wzw/Quant")
LABEL_ROOT = Path(__file__).resolve().parent
TICK_DIR = QUANT_ROOT / "data" / "raw_data" / "tick" / "fea"
OUT_DIR = LABEL_ROOT / "tradable_mask"
LONG_TABLE = LABEL_ROOT / "tradable_mask.fea"
SPEC_PATH = LABEL_ROOT / "meta" / "tradable_mask_book_spec.json"
CALENDAR_PATH = LABEL_ROOT / "meta" / "trade_calendar.json"

MORNING_LAST_SEC = 11 * 3600 + 30 * 60
BOOK_COLS = ("symbol", "created_at", "a1", "a1_v", "b1", "b1_v")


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


def tick_path(date: str, tick_dir: Path = TICK_DIR) -> Tuple[Optional[Path], Optional[str]]:
    daily = tick_dir / f"sz_daily_{date}.fea"
    if daily.exists():
        return daily, "daily"
    morning = tick_dir / f"sz_morning_{date}.fea"
    if morning.exists():
        return morning, "morning"
    return None, None


def _level_amount(px: np.ndarray, vol: np.ndarray) -> np.ndarray:
    px = np.asarray(px, dtype=float)
    vol = np.asarray(vol, dtype=float)
    ok = np.isfinite(px) & np.isfinite(vol) & (px > 0) & (vol > 0)
    out = np.zeros(px.shape, dtype=float)
    out[ok] = px[ok] * vol[ok]
    return out


def last_morning_book_from_table(table: pa.Table) -> pd.DataFrame:
    """早盘末快照：本地时 ≤ 11:30:00 每票最后一张。"""
    missing = [c for c in BOOK_COLS if c not in table.column_names]
    if missing:
        raise ValueError(f"tick missing columns {missing}")
    table = table.select(list(BOOK_COLS))
    us = table["created_at"].cast(pa.int64()).to_numpy()
    sec_local = ((us // 1_000_000) + 8 * 3600) % 86400
    table = table.filter(pa.array(sec_local <= MORNING_LAST_SEC))
    if table.num_rows == 0:
        return pd.DataFrame(columns=["code", "can_buy", "can_sell"])

    table = table.sort_by([("symbol", "ascending"), ("created_at", "ascending")])
    sym = table["symbol"].combine_chunks().to_numpy(zero_copy_only=False)
    last_idx = np.flatnonzero(np.append(sym[1:] != sym[:-1], True))
    last = table.take(pa.array(last_idx))

    codes = np.array(
        [to_sz_code(x) for x in last["symbol"].to_numpy(zero_copy_only=False)]
    )
    can_buy = _level_amount(
        last["a1"].to_numpy(zero_copy_only=False),
        last["a1_v"].to_numpy(zero_copy_only=False),
    )
    can_sell = _level_amount(
        last["b1"].to_numpy(zero_copy_only=False),
        last["b1_v"].to_numpy(zero_copy_only=False),
    )
    out = pd.DataFrame({"code": codes, "can_buy": can_buy, "can_sell": can_sell})
    out = (
        out.groupby("code", as_index=False, sort=True)
        .agg(can_buy=("can_buy", "last"), can_sell=("can_sell", "last"))
        .reset_index(drop=True)
    )
    return out


def last_morning_book_from_path(path: Path) -> pd.DataFrame:
    with pa.memory_map(str(path), "r") as src:
        table = ipc.open_file(src).read_all()
    return last_morning_book_from_table(table)


def write_fea(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def merge_long_table(in_dir: Path, out_path: Path = LONG_TABLE) -> Path:
    files = sorted(Path(in_dir).glob("*.fea"))
    if not files:
        raise FileNotFoundError(f"no *.fea under {in_dir}")
    frames = []
    for fp in tqdm(files, desc="merge_tradable_mask"):
        df = pd.read_feather(fp)
        missing = [c for c in ("code", "can_buy", "can_sell") if c not in df.columns]
        if missing:
            raise ValueError(f"{fp} need code,can_buy,can_sell; got {list(df.columns)}")
        part = df[["code", "can_buy", "can_sell"]].copy()
        part.insert(0, "date", fp.stem)
        frames.append(part)
    out = pd.concat(frames, axis=0, ignore_index=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_feather(out_path)
    print(
        f"[done] → {out_path}  rows={len(out)} "
        f"days={out['date'].nunique()} codes={out['code'].nunique()} "
        f"range={out['date'].min()}~{out['date'].max()} "
        f"buy>0={float((out['can_buy'] > 0).mean()):.2%}",
        flush=True,
    )
    return out_path


def process_date(
    date: str,
    *,
    tick_dir: Path = TICK_DIR,
    out_dir: Path = OUT_DIR,
    skip_existing: bool = False,
) -> dict:
    date = _day_str(date)
    out_path = out_dir / f"{date}.fea"
    if skip_existing and out_path.exists():
        return {"date": date, "status": "skip", "n": None, "source": None}
    path, source = tick_path(date, tick_dir)
    if path is None:
        return {"date": date, "status": "missing_tick", "n": 0, "source": None}
    book = last_morning_book_from_path(path)
    write_fea(book, out_path)
    return {
        "date": date,
        "status": "ok",
        "n": int(len(book)),
        "source": source,
        "buy_zero_rate": float((book["can_buy"] <= 0).mean()) if len(book) else float("nan"),
        "sell_zero_rate": float((book["can_sell"] <= 0).mean()) if len(book) else float("nan"),
    }


def list_tick_dates(tick_dir: Path = TICK_DIR) -> list[str]:
    days = set()
    for pat in ("sz_daily_*.fea", "sz_morning_*.fea"):
        for p in tick_dir.glob(pat):
            days.add(p.stem.split("_")[-1])
    return sorted(days)


def load_calendar(start: str, end: str) -> list[str]:
    start = _day_str(start)
    end = _day_str(end)
    if CALENDAR_PATH.exists():
        obj = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
        dates = [_day_str(d) for d in (obj.get("dates") or [])]
        hit = [d for d in dates if start <= d <= end]
        if hit:
            return hit
    return [d for d in list_tick_dates() if start <= d <= end]


def refresh_spec(out_dir: Path, dates: Sequence[str], results: Sequence[dict]) -> dict:
    files = sorted(out_dir.glob("*.fea"))
    n_ok = sum(1 for r in results if r.get("status") == "ok")
    n_skip = sum(1 for r in results if r.get("status") == "skip")
    n_miss = sum(1 for r in results if r.get("status") == "missing_tick")
    meta = {
        "name": "tradable_mask_book",
        "execution_day": "D",
        "snapshot": "last tick with local clock <= 11:30:00",
        "can_buy": "a1 * a1_v yuan (ask1 notional, max buy without walking the book)",
        "can_sell": "b1 * b1_v yuan (bid1 notional, max sell without walking the book)",
        "missing_book": "0",
        "tick_dir": str(TICK_DIR),
        "out_dir": str(out_dir),
        "n_files": len(files),
        "n_ok": n_ok,
        "n_skip": n_skip,
        "n_missing_tick": n_miss,
        "request_dates": [dates[0], dates[-1]] if dates else [],
        "file_range": [files[0].stem, files[-1].stem] if files else [],
        "note": "daily files; --merge writes label/tradable_mask.fea (date, code, can_buy, can_sell yuan)",
    }
    SPEC_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPEC_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Daily morning L1 book amounts → tradable_mask/")
    p.add_argument("--date", default=None, help="single execution day YYYYMMDD or YYYY-MM-DD")
    p.add_argument("--start", default=None, help="inclusive start")
    p.add_argument("--end", default=None, help="inclusive end")
    p.add_argument("--year", type=int, default=None)
    p.add_argument("--tick-dir", default=str(TICK_DIR))
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--merge", action="store_true", help="merge daily fea → label/tradable_mask.fea")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def resolve_dates(args: argparse.Namespace) -> list[str]:
    if args.date:
        return [_day_str(args.date)]
    if args.year is not None:
        start, end = f"{args.year}0101", f"{args.year}1231"
    else:
        start = args.start or "20200101"
        end = args.end or "20991231"
    start, end = _day_str(start), _day_str(end)
    tick_days = set(list_tick_dates(Path(args.tick_dir)))
    cal = load_calendar(start, end)
    dates = [d for d in cal if start <= d <= end and d in tick_days]
    if not dates:
        dates = sorted(d for d in tick_days if start <= d <= end)
    return dates


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if args.merge and not args.date and args.start is None and args.end is None and args.year is None:
        merge_long_table(out_dir, LONG_TABLE)
        return 0

    tick_dir = Path(args.tick_dir)
    dates = resolve_dates(args)
    if not dates:
        raise SystemExit("no tick dates in the requested window")
    print(
        f"[tradable_mask] {len(dates)} days {dates[0]}–{dates[-1]} "
        f"tick={tick_dir} → {out_dir}",
        flush=True,
    )

    results: list[dict] = []
    workers = max(1, int(args.workers))
    if workers == 1 or len(dates) == 1:
        for d in tqdm(dates, desc="tradable_mask"):
            results.append(
                process_date(
                    d,
                    tick_dir=tick_dir,
                    out_dir=out_dir,
                    skip_existing=args.skip_existing,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    process_date,
                    d,
                    tick_dir=tick_dir,
                    out_dir=out_dir,
                    skip_existing=args.skip_existing,
                ): d
                for d in dates
            }
            for fut in tqdm(as_completed(futs), total=len(futs), desc="tradable_mask"):
                results.append(fut.result())

    results.sort(key=lambda r: r["date"])
    meta = refresh_spec(out_dir, dates, results)
    n_ok = meta["n_ok"]
    n_miss = meta["n_missing_tick"]
    print(
        f"[done] ok={n_ok} skip={meta['n_skip']} missing_tick={n_miss} → {out_dir}",
        flush=True,
    )
    return 0 if n_miss == 0 or n_ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
