#!/usr/bin/env python3
"""
按执行日写 label_3：T 13:00 买入、T+21 13:00 卖出（价比，不是 label_2 连乘）。

  买：T 日 5m 的 13:00 价 = 13:05 bar open（缺则 hhmm>=13:00 第一根）
  卖：T+21 日同样取 13:05 open
  y(T) = p_sell / p_buy - 1

T+21 当天该股停牌 / 没有有效 13:00 卖价 → 卖出日往后顺延（T+22, T+23, …）。
持有期内中间停牌不影响：已经持仓，仍用 T 买价 vs 实际卖出价。
默认买卖价各乘当日 adj_factor_bwd_acc；--skip-adjust 用未复权价。

股票池 = T 日 5m ∪ 计划卖出日 T+21 日 5m，含退市票。
不覆盖 label_1 / label_2 / label_2_h21 / label_2_h63。

  输入: data/raw_data/5m/fea/sz_daily_{T,…}.fea
        data/raw_data/adj_factor/fea/sz_daily_{T,…}.fea
  输出: label/label_3/{YYYYMMDD}.fea  列 code, y
        规格 label/meta/label_3_spec.json

默认不改 label_3.fea 长表；全量后可 --merge。

Usage:
  python3 /home/wzw/Quant/label/compute_label_3.py --smoke
  python3 /home/wzw/Quant/label/compute_label_3.py --date 20240102
  python3 /home/wzw/Quant/label/compute_label_3.py --start 2021-01-04 --end 2026-08-20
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
from tqdm import tqdm

LABEL_ROOT = Path(__file__).resolve().parent
if str(LABEL_ROOT) not in sys.path:
    sys.path.insert(0, str(LABEL_ROOT))

import compute_label_2 as cl2  # noqa: E402

QUANT_ROOT = cl2.QUANT_ROOT
FIVE_M_DIR = cl2.FIVE_M_DIR
ADJ_DIR = cl2.ADJ_DIR
OUT_DIR = LABEL_ROOT / "label_3"
SPEC_PATH = LABEL_ROOT / "meta" / "label_3_spec.json"
LONG_TABLE = LABEL_ROOT / "label_3.fea"

HORIZON = 21
SMOKE_DATE = "20240102"

LABEL_SPEC_BASE = {
    "name": "ret_1300_buy_d21_1300",
    "execution_day": "T",
    "signal_day": "T-1",
    "entry": "T 13:05 bar open (proxy for 13:00 buy)",
    "exit": "T+21 13:05 bar open (proxy for 13:00 sell); postpone if halted",
    "formula": "y(T) = p_sell / p_buy - 1",
    "date_semantics": "date is the actual execution day",
    "column": "y",
    "holding_window": "T 13:00 → T+21 13:00 (21 trading days); sell date +1 if halted",
    "horizon_trading_days": HORIZON,
    "universe": "union of T 5m codes and planned T+21 5m codes, including delisted",
    "halt_rule": (
        "T+21 missing valid 13:00 price (not in that day's 5m, or open missing/"
        "non-finite/<=0) → sell on the next trading day with a valid 13:00 price; "
        "intermediate halt does not change the window; never resumes → NaN"
    ),
}


def load_adj_px(
    date: str,
    *,
    five_m_dir: Path,
    adj_dir: Path,
    skip_adjust: bool,
) -> Optional[pd.Series]:
    path = cl2.five_m_path(date, five_m_dir)
    if path is None:
        return None
    px = cl2.extract_1300_open_from_5m_path(path)
    if not skip_adjust:
        px = cl2.apply_adj(px, cl2.load_adj(date, adj_dir))
    return px.rename("p_entry")


def planned_sell_date(date: str, calendar: Sequence[str], horizon: int = HORIZON) -> Optional[str]:
    date = cl2._day_str(date)
    cal = [cl2._day_str(d) for d in calendar]
    try:
        i = cal.index(date)
    except ValueError:
        return None
    j = i + int(horizon)
    if j >= len(cal):
        return None
    return cal[j]


def find_sell_prices(
    px_by_date: dict[str, Optional[pd.Series]],
    calendar: Sequence[str],
    buy_date: str,
    codes: Sequence[str],
    horizon: int = HORIZON,
    get_px=None,
    *,
    return_dates: bool = False,
) -> pd.Series | pd.DataFrame:
    """First valid 13:00 price on or after T+horizon. Halted days are skipped."""
    buy_date = cl2._day_str(buy_date)
    cal = [cl2._day_str(d) for d in calendar]
    codes = list(codes)
    out = pd.Series(np.nan, index=pd.Index(codes, name="code"), dtype=float)
    exit_dates = pd.Series(None, index=out.index, dtype=object, name="actual_exit_date")

    def result():
        prices = out.rename("p_sell")
        return pd.concat([prices, exit_dates], axis=1) if return_dates else prices

    start = planned_sell_date(buy_date, cal, horizon)
    if start is None:
        return result()
    try:
        begin = cal.index(start)
    except ValueError:
        return result()
    remaining = set(codes)
    for d in cal[begin:]:
        if not remaining:
            break
        if d not in px_by_date and get_px is not None:
            px_by_date[d] = get_px(d)
        px = px_by_date.get(d)
        if px is None or px.empty:
            continue
        hit = pd.to_numeric(px.reindex(list(remaining)), errors="coerce")
        ok = hit.index[np.isfinite(hit.to_numpy(dtype=float)) & (hit.to_numpy(dtype=float) > 0)]
        if len(ok) == 0:
            continue
        out.loc[ok] = hit.loc[ok].astype(float)
        exit_dates.loc[ok] = d
        remaining -= set(ok)
    return result()


def process_date(
    date: str,
    calendar: Sequence[str],
    *,
    five_m_dir: Path = FIVE_M_DIR,
    adj_dir: Path = ADJ_DIR,
    out_dir: Path = OUT_DIR,
    skip_existing: bool = False,
    skip_adjust: bool = False,
    horizon: int = HORIZON,
    px_cache: dict[str, Optional[pd.Series]] | None = None,
) -> dict:
    date = cl2._day_str(date)
    sell_plan = planned_sell_date(date, calendar, horizon)
    out_path = out_dir / f"{date}.fea"
    if skip_existing and out_path.exists():
        return {
            "date": date,
            "next": sell_plan,
            "status": "skip",
            "n": None,
            "n_valid": None,
            "n_extended": None,
        }
    if sell_plan is None:
        return {
            "date": date,
            "next": None,
            "status": "short_calendar",
            "n": 0,
            "n_valid": 0,
            "n_extended": 0,
        }

    def _px(day: str) -> Optional[pd.Series]:
        if px_cache is not None and day in px_cache:
            return px_cache[day]
        px = load_adj_px(
            day, five_m_dir=five_m_dir, adj_dir=adj_dir, skip_adjust=skip_adjust
        )
        if px_cache is not None:
            px_cache[day] = px
        return px

    p_buy = _px(date)
    p_plan = _px(sell_plan)
    if p_buy is None or p_plan is None:
        return {
            "date": date,
            "next": sell_plan,
            "status": "missing_5m",
            "n": 0,
            "n_valid": 0,
            "n_extended": 0,
        }

    codes = sorted(set(p_buy.index) | set(p_plan.index))
    buy_ok = pd.to_numeric(p_buy.reindex(codes), errors="coerce")
    need_sell = [
        c
        for c in codes
        if np.isfinite(buy_ok.loc[c]) and float(buy_ok.loc[c]) > 0
    ]
    if px_cache is None:
        px_by_date: dict[str, Optional[pd.Series]] = {date: p_buy, sell_plan: p_plan}
        get_px = _px
    else:
        px_by_date = px_cache
        get_px = None

    p_sell = find_sell_prices(
        px_by_date, calendar, date, need_sell, horizon, get_px=get_px
    ).reindex(codes)
    labels = cl2.build_y(p_buy, p_sell)
    cl2.write_fea(labels, out_path)

    y = labels["y"].to_numpy(dtype=float)
    n_valid = int(np.isfinite(y).sum()) if len(labels) else 0
    plan_px = pd.to_numeric(p_plan.reindex(labels["code"]), errors="coerce").to_numpy(
        dtype=float
    )
    n_extended = (
        int(
            (
                np.isfinite(y)
                & ((~np.isfinite(plan_px)) | (plan_px <= 0))
            ).sum()
        )
        if len(labels)
        else 0
    )
    return {
        "date": date,
        "next": sell_plan,
        "status": "ok",
        "n": int(len(labels)),
        "n_valid": n_valid,
        "n_extended": n_extended,
        "valid_rate": float(n_valid / len(labels)) if len(labels) else float("nan"),
    }


def resolve_exec_dates(
    dates: Sequence[str],
    calendar: Sequence[str],
    five_m_dir: Path,
    horizon: int = HORIZON,
) -> list[str]:
    five_days = set(cl2.list_5m_dates(five_m_dir)) if five_m_dir.exists() else set()
    out: list[str] = []
    for d in dates:
        nxt = planned_sell_date(d, calendar, horizon)
        if nxt is None:
            continue
        if five_days and (d not in five_days or nxt not in five_days):
            continue
        out.append(cl2._day_str(d))
    return out


def preload_px(
    dates: Sequence[str],
    *,
    five_m_dir: Path,
    adj_dir: Path,
    skip_adjust: bool,
    workers: int,
) -> dict[str, Optional[pd.Series]]:
    uniq = sorted({cl2._day_str(d) for d in dates})
    cache: dict[str, pd.Series] = {}

    def _one(day: str) -> tuple[str, Optional[pd.Series]]:
        return day, load_adj_px(
            day, five_m_dir=five_m_dir, adj_dir=adj_dir, skip_adjust=skip_adjust
        )

    workers = max(1, int(workers))
    if workers == 1 or len(uniq) <= 1:
        for day in tqdm(uniq, desc="label_3_px"):
            k, v = _one(day)
            cache[k] = v
        return cache
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, day) for day in uniq]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="label_3_px"):
            k, v = fut.result()
            cache[k] = v
    return cache


def refresh_spec(
    out_dir: Path,
    results: Sequence[dict],
    *,
    skip_adjust: bool,
    horizon: int,
) -> dict:
    files = sorted(out_dir.glob("*.fea"))
    n_ok = sum(1 for r in results if r.get("status") == "ok")
    n_skip = sum(1 for r in results if r.get("status") == "skip")
    n_miss_5m = sum(1 for r in results if r.get("status") == "missing_5m")
    n_short = sum(1 for r in results if r.get("status") == "short_calendar")
    n_extended = int(
        sum(r.get("n_extended") or 0 for r in results if r.get("status") == "ok")
    )

    codes: set[str] = set()
    n_rows = 0
    n_valid = 0
    for fp in files:
        table = cl2._read_table(fp, ["code", "y"])
        codes.update(table["code"].to_pylist())
        y = np.asarray(table["y"].to_numpy(), dtype=float)
        n_rows += int(len(y))
        n_valid += int(np.isfinite(y).sum())

    meta = {
        **LABEL_SPEC_BASE,
        "horizon_trading_days": int(horizon),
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
        "n_short_calendar": n_short,
        "n_extended": n_extended,
    }
    SPEC_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPEC_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Daily label_3: T 5m 13:00 open → T+21 5m 13:00 open (postpone if halt)"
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
    p.add_argument("--merge", action="store_true", help="merge daily fea → label_3.fea")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--horizon", type=int, default=HORIZON, help="trading days to planned sell")
    return p.parse_args()


def resolve_dates(args: argparse.Namespace, five_m_dir: Path) -> list[str]:
    if args.smoke:
        return [SMOKE_DATE]
    if args.date:
        return [cl2._day_str(args.date)]
    if args.year is not None:
        start, end = f"{args.year}0101", f"{args.year}1231"
    else:
        start = args.start or "20210104"
        end = args.end or "20991231"
    start, end = cl2._day_str(start), cl2._day_str(end)
    five_days = set(cl2.list_5m_dates(five_m_dir))
    cal = cl2.load_calendar(start, end)
    dates = [d for d in cal if start <= d <= end and d in five_days]
    if not dates:
        dates = sorted(d for d in five_days if start <= d <= end)
    return dates


def main() -> int:
    args = parse_args()
    five_m_dir = Path(args.five_m_dir)
    adj_dir = Path(args.adj_dir)
    out_dir = Path(args.out_dir)
    horizon = int(args.horizon)
    if horizon < 1:
        raise SystemExit("--horizon must be >= 1")

    dates = resolve_dates(args, five_m_dir)
    if not dates:
        raise SystemExit("no execution dates in the requested window")
    calendar = cl2.load_calendar()
    if not calendar:
        calendar = cl2.list_5m_dates(five_m_dir)
    exec_dates = resolve_exec_dates(dates, calendar, five_m_dir, horizon)
    if not exec_dates:
        raise SystemExit(f"no T with T+{horizon} 5m in calendar")

    print(
        f"[label_3] {len(exec_dates)} days {exec_dates[0]}–{exec_dates[-1]} "
        f"H={horizon} 5m={five_m_dir} → {out_dir} "
        f"adjust={'off' if args.skip_adjust else 'bwd_acc'}",
        flush=True,
    )
    px_cache: dict[str, Optional[pd.Series]] | None
    if args.smoke or args.date:
        px_cache = None
    else:
        five_days = cl2.list_5m_dates(five_m_dir)
        load_from = exec_dates[0]
        load_to = five_days[-1] if five_days else exec_dates[-1]
        px_dates = [d for d in calendar if load_from <= d <= load_to]
        if not px_dates:
            px_dates = [d for d in five_days if load_from <= d <= load_to]
        px_cache = preload_px(
            px_dates,
            five_m_dir=five_m_dir,
            adj_dir=adj_dir,
            skip_adjust=args.skip_adjust,
            workers=args.workers,
        )

    results: list[dict] = []
    for d in tqdm(exec_dates, desc="label_3"):
        results.append(
            process_date(
                d,
                calendar,
                five_m_dir=five_m_dir,
                adj_dir=adj_dir,
                out_dir=out_dir,
                skip_existing=args.skip_existing,
                skip_adjust=args.skip_adjust,
                horizon=horizon,
                px_cache=px_cache,
            )
        )

    results.sort(key=lambda r: r["date"])
    meta = refresh_spec(out_dir, results, skip_adjust=args.skip_adjust, horizon=horizon)
    print(
        f"[done] ok={meta['n_ok']} skip={meta['n_skip']} "
        f"missing_5m={meta['n_missing_5m']} short={meta['n_short_calendar']} "
        f"extended={meta['n_extended']} "
        f"days={meta['n_label_days']} stocks={meta['n_stocks']} "
        f"valid={meta['valid_rate']:.2%} → {out_dir}",
        flush=True,
    )
    if args.merge:
        cl2.merge_long_table(out_dir, LONG_TABLE)
    return 0 if meta["n_ok"] > 0 or meta["n_skip"] > 0 else (1 if meta["n_missing_5m"] else 0)


if __name__ == "__main__":
    sys.exit(main())
