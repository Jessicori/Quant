"""
滞留调仓回测。对齐聚宽 13:00：10 槽、掉出 Top keep_n 才卖，
空位按（卖出前现金 + 卖出名义）均分，再乘 0.99 取整手。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/trade/backtest.py --model ResXGB_328_22_neu

  ... --k-grid 10,50,100,500
  ... --board oos
  ... --zero-cost

不调用 mresearch.backtest.backtest_one / run。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import spec as tr  # noqa: E402

QUANT_ROOT = tr.QUANT_ROOT
MRESEARCH = tr.MRESEARCH_ROOT


def round_to_fen(value: float) -> float:
    if value is None or not np.isfinite(value):
        return float("nan")
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def limit_down_price(pre_close: float, ratio: float) -> float:
    if pre_close is None or not np.isfinite(pre_close) or pre_close <= 0:
        return float("nan")
    if ratio is None or not np.isfinite(ratio) or ratio <= 0:
        return float("nan")
    raw = Decimal(str(pre_close)) * (Decimal("1") - Decimal(str(ratio)))
    return float(raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def limit_ratio(code: str) -> float:
    c = str(code).lower()
    if c.startswith("sz.300") or c.startswith("sz.301"):
        return 0.20
    return 0.10


def is_limit_down_price(px: float, pre_close: float, ratio: float) -> bool:
    floor = limit_down_price(pre_close, ratio)
    if not np.isfinite(px) or not np.isfinite(floor):
        return False
    return round_to_fen(px) - 1e-12 <= floor


def limit_up_price(pre_close: float, ratio: float) -> float:
    if pre_close is None or not np.isfinite(pre_close) or pre_close <= 0:
        return float("nan")
    if ratio is None or not np.isfinite(ratio) or ratio <= 0:
        return float("nan")
    raw = Decimal(str(pre_close)) * (Decimal("1") + Decimal(str(ratio)))
    return float(raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def is_limit_up_price(px: float, pre_close: float, ratio: float) -> bool:
    cap = limit_up_price(pre_close, ratio)
    if not np.isfinite(px) or not np.isfinite(cap):
        return False
    return round_to_fen(px) + 1e-12 >= cap


def ask_amount_ok(value: object, min_can_buy: float) -> bool:
    """布尔 True/False 与金额门槛无关；金额则要求严格大于 min_can_buy。"""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(amount) and amount > float(min_can_buy))


def order_cost(notional: float, *, side: str, zero_cost: bool) -> float:
    if zero_cost or notional <= 0 or not np.isfinite(notional):
        return 0.0
    rate = tr.OPEN_COMMISSION if side == "buy" else tr.CLOSE_COMMISSION
    comm = max(notional * rate, tr.MIN_COMMISSION)
    tax = notional * tr.CLOSE_TAX if side == "sell" else 0.0
    return float(comm + tax)


def _shares_from_use(
    cash: float,
    use: float,
    px: float,
    *,
    zero_cost: bool,
    lot_size: int,
) -> int:
    """按聚宽先取 use/价 的整手，仅当名义加费用超过可用现金时再减一手。"""
    if px is None or not np.isfinite(px) or px <= 0 or lot_size <= 0:
        return 0
    if use is None or not np.isfinite(use) or use <= 0 or cash <= 0:
        return 0
    shares = int(float(use) / px / lot_size) * lot_size
    while shares >= lot_size:
        notional = shares * px
        fee = order_cost(notional, side="buy", zero_cost=zero_cost)
        if notional + fee <= cash + 1e-9:
            return shares
        shares -= lot_size
    return 0


def max_lots(
    cash: float,
    budget: float,
    px: float,
    *,
    zero_cost: bool,
    lot_size: int,
) -> int:
    if px is None or not np.isfinite(px) or px <= 0 or lot_size <= 0:
        return 0
    cap = min(float(cash), float(budget))
    if cap <= 0:
        return 0
    max_n = int(cap / px / lot_size)
    while max_n > 0:
        shares = max_n * lot_size
        notional = shares * px
        fee = order_cost(notional, side="buy", zero_cost=zero_cost)
        if notional + fee <= cap + 1e-9:
            return shares
        max_n -= 1
    return 0


def _finite(x: object) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _row_get(row: pd.Series, code: str, default: float = float("nan")) -> float:
    if code not in row.index:
        return default
    v = row[code]
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _bool_get(row: pd.Series, code: str) -> bool:
    if code not in row.index:
        return False
    v = row[code]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return False
    return bool(v)


def ranked_codes(score_row: pd.Series) -> List[str]:
    sc = pd.to_numeric(score_row, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if sc.empty:
        return []
    return [str(c) for c in sc.sort_values(ascending=False, kind="mergesort").index]


def _cell(row: pd.Series, code: str) -> object:
    if code not in row.index:
        return None
    value = row[code]
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return None
    return value


def tradable_ranked(
    ranked: Sequence[str],
    can_buy_row: pd.Series,
    *,
    min_can_buy: float = 0.0,
    px_row: Optional[pd.Series] = None,
    pre_row: Optional[pd.Series] = None,
) -> List[str]:
    """可买名单：卖一金额过门槛，且 13:05 未涨停。停牌 / ST 无本地面板，不做。"""
    out = []
    for code in ranked:
        if not ask_amount_ok(_cell(can_buy_row, code), min_can_buy):
            continue
        if px_row is not None:
            px = _row_get(px_row, code)
            pre = _row_get(pre_row, code) if pre_row is not None else float("nan")
            if not _finite(px) or is_limit_up_price(px, pre, limit_ratio(code)):
                continue
        out.append(code)
    return out


def pick_new_buys(
    ranked: Sequence[str],
    exclude: Iterable[str],
    n: int,
    *,
    start_rank: int = 1,
) -> List[str]:
    start = max(int(start_rank) - 1, 0)
    held = set(exclude)
    picked: List[str] = []
    for code in ranked[start:]:
        if len(picked) >= n:
            break
        if code in held:
            continue
        picked.append(code)
        held.add(code)
    return picked


def _can_sell(
    code: str,
    y: float,
    px: float,
    pre_close: float,
) -> bool:
    if not _finite(y):
        return False
    if not _finite(px):
        return False
    if is_limit_down_price(px, pre_close, limit_ratio(code)):
        return False
    return True


def backtest_sticky(
    scores: pd.DataFrame,
    label: pd.DataFrame,
    can_buy: pd.DataFrame,
    prices: pd.DataFrame,
    pre_close: Optional[pd.DataFrame] = None,
    *,
    capital: float = tr.CAPITAL,
    top_n: int = tr.TOP_N,
    keep_n: int = tr.KEEP_N,
    buy_start_rank: int = tr.BUY_START_RANK,
    zero_cost: bool = False,
    lot_size: int = tr.LOT_SIZE,
    min_can_buy: float = tr.MIN_CAN_BUY,
    buy_cash_ratio: float = tr.BUY_CASH_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    每天 13:00：仍在 Top keep_n 则留；掉出且能卖则卖；
    空位从可买名单第 buy_start_rank 名起买。
    单只预算 = (卖出前现金 + 卖出名义) / 空位数，下单金额再乘 buy_cash_ratio。
    留仓名义本金随 y 漂，不打回等权。
    """
    dates = sorted(
        set(scores.index.astype(str))
        & set(label.index.astype(str))
        & set(can_buy.index.astype(str))
        & set(prices.index.astype(str))
    )
    if pre_close is None:
        pre_close = pd.DataFrame(index=dates, columns=prices.columns, dtype=float)

    cash = float(capital)
    # code -> {shares, value}  value 已标到「当前 13:00」
    positions: Dict[str, Dict[str, float]] = {}

    daily_rows: List[dict] = []
    holding_rows: List[dict] = []
    trade_rows: List[dict] = []
    turn_rows: List[dict] = []

    for date in dates:
        sc = scores.loc[date]
        y_row = label.loc[date]
        elig = can_buy.loc[date]
        px_row = prices.loc[date]
        pre_row = pre_close.loc[date] if date in pre_close.index else pd.Series(dtype=float)

        ranked = ranked_codes(sc)
        top_keep = set(ranked[: int(keep_n)])
        rank_of = {c: i + 1 for i, c in enumerate(ranked)}

        held = list(positions.keys())
        to_sell: List[str] = []
        n_unsellable = 0
        for code in held:
            if code in top_keep:
                continue
            yv = _row_get(y_row, code)
            px = _row_get(px_row, code)
            pre = _row_get(pre_row, code)
            if not _can_sell(code, yv, px, pre):
                n_unsellable += 1
                continue
            to_sell.append(code)

        cash_before = cash
        sell_gross = 0.0
        for code in to_sell:
            pos = positions.pop(code)
            notional = float(pos["value"])
            sell_gross += notional
            fee = order_cost(notional, side="sell", zero_cost=zero_cost)
            cash += notional - fee
            trade_rows.append(
                {
                    "date": date,
                    "side": "sell",
                    "code": code,
                    "shares": int(pos["shares"]),
                    "price": notional / pos["shares"] if pos["shares"] else np.nan,
                    "notional": notional,
                    "fee": fee,
                    "rank": rank_of.get(code, np.nan),
                    "score": _row_get(sc, code),
                    "reason": "drop_keep_n",
                }
            )

        still_held = list(positions.keys())
        n_buy = int(top_n) - len(still_held)
        tradable = tradable_ranked(
            ranked,
            elig,
            min_can_buy=min_can_buy,
            px_row=px_row,
            pre_row=pre_row,
        )
        to_buy = pick_new_buys(
            tradable,
            held,
            max(n_buy, 0),
            start_rank=buy_start_rank,
        )
        if n_buy <= 0:
            to_buy = []

        # 聚宽：value_each = (cash_before + 卖出名义) / n，use = min(value_each, 可用现金) * 0.99
        value_each = ((cash_before + sell_gross) / len(to_buy)) if to_buy else 0.0
        n_bought = 0
        for code in to_buy:
            px = _row_get(px_row, code)
            use = min(value_each, cash) * float(buy_cash_ratio)
            shares = _shares_from_use(
                cash,
                use,
                px,
                zero_cost=zero_cost,
                lot_size=lot_size,
            )
            if shares < lot_size:
                continue
            notional = shares * px
            fee = order_cost(notional, side="buy", zero_cost=zero_cost)
            if notional + fee > cash + 1e-9:
                continue
            cash -= notional + fee
            positions[code] = {"shares": float(shares), "value": float(notional)}
            n_bought += 1
            trade_rows.append(
                {
                    "date": date,
                    "side": "buy",
                    "code": code,
                    "shares": int(shares),
                    "price": px,
                    "notional": notional,
                    "fee": fee,
                    "rank": rank_of.get(code, np.nan),
                    "score": _row_get(sc, code),
                    "reason": "fill_slot",
                }
            )

        nav_after = cash + sum(p["value"] for p in positions.values())
        n_keep = len(still_held)
        n_held_open = len(held)
        overlap = (n_keep / n_held_open) if n_held_open else float("nan")

        slot = 0
        for code, pos in positions.items():
            slot += 1
            holding_rows.append(
                {
                    "date": date,
                    "slot": slot,
                    "code": code,
                    "shares": int(pos["shares"]),
                    "value": float(pos["value"]),
                    "rank": rank_of.get(code, np.nan),
                    "score": _row_get(sc, code),
                    "in_keep": code in top_keep,
                }
            )

        # D 13:00 → D+1 13:00：有限 y 则漂市值，缺失则冻结
        nav_fwd = cash
        for code, pos in positions.items():
            yv = _row_get(y_row, code)
            if _finite(yv):
                pos["value"] = float(pos["value"]) * (1.0 + yv)
            nav_fwd += pos["value"]

        ic = float("nan")
        df_ic = pd.concat(
            [sc.rename("score"), y_row.rename("ret"), elig.rename("can_buy")],
            axis=1,
        ).dropna(subset=["score", "ret"])
        df_ic = df_ic[df_ic["can_buy"].fillna(False).astype(bool)]
        if len(df_ic) > 2:
            ic = float(df_ic["score"].corr(df_ic["ret"]))

        day_ret = (nav_fwd / nav_after - 1.0) if nav_after > 0 else 0.0
        daily_rows.append(
            {
                "date": date,
                "daily_return": day_ret,
                "stk_num": len(positions),
                "ic": ic,
                "cash": cash,
                "nav_after": nav_after,
                "Nav": nav_fwd,
                "n_sell": len(to_sell),
                "n_buy": n_bought,
                "n_keep": n_keep,
                "n_unsellable": n_unsellable,
            }
        )
        turn_rows.append(
            {
                "date": date,
                "n_held_open": n_held_open,
                "n_sell": len(to_sell),
                "n_keep": n_keep,
                "n_buy": n_bought,
                "n_held_close": len(positions),
                "n_unsellable": n_unsellable,
                "overlap": overlap,
                "cash": cash,
                "nav_after": nav_after,
                "nav_fwd": nav_fwd,
            }
        )

    daily = pd.DataFrame(daily_rows)
    holdings = pd.DataFrame(holding_rows)
    trades = pd.DataFrame(trade_rows)
    turnover = pd.DataFrame(turn_rows)
    if daily.empty:
        metrics = {
            "capital": capital,
            "top_n": top_n,
            "keep_n": keep_n,
        "buy_start_rank": buy_start_rank,
        "zero_cost": zero_cost,
        "min_can_buy": min_can_buy,
        "buy_cash_ratio": buy_cash_ratio,
        "n_days": 0,
    }
        return daily, holdings, trades, turnover, metrics

    daily = daily.set_index("date")
    daily["Nav_compound"] = daily["Nav"]
    daily["Max_Nav"] = daily["Nav"].cummax()
    daily["drawdown"] = daily["Max_Nav"] - daily["Nav"]
    daily["pnl"] = daily["Nav"] - capital

    ann_ret = float(daily["daily_return"].mean() * 250)
    ann_vol = float(daily["daily_return"].std(ddof=0) * math.sqrt(250))
    max_dd = float(daily["drawdown"].max())
    sharpe = (ann_ret - 0.04) / ann_vol if ann_vol > 0 else float("nan")
    ov = turnover["overlap"].replace([np.inf, -np.inf], np.nan)
    metrics = {
        "capital": capital,
        "top_n": int(top_n),
        "keep_n": int(keep_n),
        "buy_start_rank": int(buy_start_rank),
        "zero_cost": bool(zero_cost),
        "min_can_buy": float(min_can_buy),
        "buy_cash_ratio": float(buy_cash_ratio),
        "lot_size": int(lot_size),
        "n_days": int(len(daily)),
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "max_drawdown": max_dd,
        "sharpe_rf4pct": sharpe,
        "mean_ic": float(daily["ic"].mean()),
        "mean_stk_num": float(daily["stk_num"].mean()),
        "mean_overlap": float(ov.mean()) if ov.notna().any() else float("nan"),
        "mean_n_sell": float(daily["n_sell"].mean()),
        "mean_n_buy": float(daily["n_buy"].mean()),
        "final_nav": float(daily["Nav"].iloc[-1]),
        "final_cash": float(daily["cash"].iloc[-1]),
        "n_trades": int(len(trades)),
    }
    return daily, holdings, trades, turnover, metrics


def _mask_amount_panel(mask: pd.DataFrame) -> pd.DataFrame:
    """can_buy 金额宽表。缺失为 NaN，不把 0 当成可买。"""
    tmp = mask[["date", "code"]].copy()
    tmp["can_buy"] = pd.to_numeric(mask["can_buy"], errors="coerce")
    return tmp.pivot(index="date", columns="code", values="can_buy").sort_index()


def _load_mresearch_py(module_name: str, filename: str) -> Any:
    path = MRESEARCH / filename
    loaded = importlib.util.spec_from_file_location(module_name, path)
    if loaded is None or loaded.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(loaded)
    sys.modules[module_name] = mod
    loaded.loader.exec_module(mod)
    return mod


def bind_board(bt: Any, board: str) -> dict:
    if board not in tr.BOARDS:
        raise SystemExit(f"unknown board {board!r}; use is|oos")
    cfg = tr.BOARDS[board]
    bt.MODEL_ROOT = cfg["model_root"]
    bt.TEST_START = cfg["test_start"]
    bt.TEST_END = cfg["test_end"]
    bt.DEFAULT_LABEL_PATH = tr.LABEL_PATH
    bt.LABEL_PATH = tr.LABEL_PATH
    bt.MASK_PATH = tr.MASK_PATH
    bt.MASK_META_PATH = tr.MASK_META_PATH
    start = cfg["test_start"]
    end = cfg["test_end"]
    orig = bt.load_label_panel

    def load_label_panel(start=start, end=end, label_path=None):
        return orig(start=start, end=end, label_path=label_path)

    bt.load_label_panel = load_label_panel
    return cfg


ENTRY_SEC_LOCAL = 13 * 3600 + 5 * 60


def _read_entry_open_fast(path: Path, to_sz_code) -> pd.Series:
    """只读 symbol/open/created_at，用本地 13:05 过滤。口径同 mresearch._read_entry_open。"""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    with pa.memory_map(str(path), "r") as src:
        table = ipc.open_file(src).read_all().select(["symbol", "open", "created_at"])
    us = table["created_at"].cast(pa.int64()).to_numpy()
    sec_local = ((us // 1_000_000) + 8 * 3600) % 86400
    table = table.filter(pa.array(sec_local == ENTRY_SEC_LOCAL))
    if table.num_rows == 0:
        return pd.Series(dtype=float, name="p_entry")
    codes = np.array([to_sz_code(x) for x in table["symbol"].to_numpy(zero_copy_only=False)])
    px = pd.to_numeric(
        pd.Series(table["open"].to_numpy(zero_copy_only=False), index=codes),
        errors="coerce",
    )
    return px.groupby(level=0).last().rename("p_entry")


def _load_entry_one(bt: Any, date: str) -> Tuple[str, pd.Series]:
    path = bt.RAW_5M_DIR / f"sz_daily_{date}.fea"
    if not path.exists():
        return date, pd.Series(dtype=float, name="p_entry")
    return date, _read_entry_open_fast(path, bt.to_sz_code)


def _load_close_one(bt: Any, date: str) -> Tuple[str, pd.Series]:
    path = bt.RAW_1D_DIR / f"sz_daily_{date}.fea"
    if not path.exists():
        return date, pd.Series(dtype=float, name="pre_close")
    return date, bt._read_1d_close(path)


def _price_cache_path(start: str, end: str) -> Path:
    d = tr.TRADE_ROOT / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"px_{start}_{end}.pkl"


def load_price_panels(
    bt: Any,
    dates: Sequence[str],
    codes: Sequence[str],
    *,
    workers: int = 16,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """13:05 open（执行价）与前收（跌停判断）。"""
    dates = [str(d) for d in dates]
    codes = [str(c) for c in codes]
    cache = _price_cache_path(dates[0], dates[-1]) if dates else None
    if cache is not None and cache.exists():
        blob = pd.read_pickle(cache)
        prices = blob["prices"].reindex(index=dates, columns=codes)
        pre_close = blob["pre_close"].reindex(index=dates, columns=codes)
        print(f"[load] price cache={cache}", flush=True)
        return prices, pre_close

    days_1d = sorted(
        p.stem.replace("sz_daily_", "") for p in bt.RAW_1D_DIR.glob("sz_daily_*.fea")
    )
    prev_day = {days_1d[i]: days_1d[i - 1] for i in range(1, len(days_1d))}
    prev_needed = sorted({prev_day[d] for d in dates if d in prev_day})

    entry_map: Dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_load_entry_one, bt, d) for d in dates]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="load_13:05"):
            date, ser = fut.result()
            entry_map[date] = ser

    close_map: Dict[str, pd.Series] = {}
    if prev_needed:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_load_close_one, bt, d) for d in prev_needed]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="load_pre_close"):
                date, ser = fut.result()
                close_map[date] = ser

    prices = pd.DataFrame({d: entry_map.get(d, pd.Series(dtype=float)) for d in dates}).T
    prices.index = [str(x) for x in prices.index]
    prices = prices.reindex(index=list(dates), columns=list(codes))

    pre_map = {
        d: close_map.get(prev_day[d], pd.Series(dtype=float))
        if d in prev_day
        else pd.Series(dtype=float)
        for d in dates
    }
    pre_close = pd.DataFrame(pre_map).T
    pre_close.index = [str(x) for x in pre_close.index]
    pre_close = pre_close.reindex(index=list(dates), columns=list(codes))
    if cache is not None:
        pd.to_pickle({"prices": prices, "pre_close": pre_close}, cache)
        print(f"[save] price cache={cache}", flush=True)
    return prices, pre_close


def _parse_k_grid(k_grid: Optional[str], keep_n: int) -> List[int]:
    if not k_grid:
        return [int(keep_n)]
    vals = [int(x.strip()) for x in str(k_grid).split(",") if x.strip()]
    if not vals:
        raise SystemExit("--k-grid 为空")
    return vals


def _result_dir(board: str, model_name: str, keep_n: int) -> Path:
    return tr.BOARDS[board]["result_root"] / model_name / f"k{keep_n}"


def save_outputs(
    bt: Any,
    out_dir: Path,
    *,
    model_name: str,
    board: str,
    daily: pd.DataFrame,
    holdings: pd.DataFrame,
    trades: pd.DataFrame,
    turnover: pd.DataFrame,
    metrics: dict,
    extra_meta: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    daily.to_pickle(out_dir / "daily.pkl")
    summary = pd.DataFrame([{**metrics, "model": model_name, "board": board}])
    summary.to_csv(out_dir / "summary.csv", index=False)
    if not holdings.empty:
        holdings.to_csv(out_dir / "holdings.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "holdings.csv", index=False)
    if not trades.empty:
        trades.to_csv(out_dir / "trades.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "trades.csv", index=False)
    if not turnover.empty:
        turnover.to_csv(out_dir / "turnover.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "turnover.csv", index=False)
    png = out_dir / "nav.png"
    bt.save_nav_png(
        daily,
        png,
        title=(
            f"{model_name} | {board} sticky "
            f"keep_n={metrics.get('keep_n')} top_n={metrics.get('top_n')}"
        ),
        capital=float(metrics["capital"]),
    )
    meta = {
        "model": model_name,
        "board": board,
        **metrics,
        **extra_meta,
        "note_st": (
            "no name/pause panel, so JoinQuant is_st and paused checks are not applied; "
            "buys require can_buy > min_can_buy and 13:05 price below the limit-up; "
            "sells blocked by missing y or 13:05 limit-down"
        ),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(
        f"[save] {out_dir} days={metrics.get('n_days')} "
        f"ann_ret={metrics.get('ann_ret', float('nan')):.4f} "
        f"overlap={metrics.get('mean_overlap', float('nan')):.3f} "
        f"nav={metrics.get('final_nav', float('nan')):.0f}",
        flush=True,
    )


def run(
    model_name: str,
    *,
    board: str = "is",
    keep_n: int = tr.KEEP_N,
    k_grid: Optional[str] = None,
    buy_start_rank: int = tr.BUY_START_RANK,
    top_n: int = tr.TOP_N,
    capital: float = tr.CAPITAL,
    zero_cost: bool = False,
    lot_size: int = tr.LOT_SIZE,
    min_can_buy: float = tr.MIN_CAN_BUY,
    buy_cash_ratio: float = tr.BUY_CASH_RATIO,
) -> List[Path]:
    bt = _load_mresearch_py("mresearch_backtest", "backtest.py")
    cfg = bind_board(bt, board)
    keep_ns = _parse_k_grid(k_grid, keep_n)

    scores = bt.load_scores(model_name)
    label = bt.load_label_panel(label_path=tr.LABEL_PATH)
    codes = sorted(set(scores.columns.astype(str)) & set(label.columns.astype(str)))
    scores = scores.reindex(columns=codes)
    label = label.reindex(columns=codes)

    mask_long = bt.overlay_has_label(
        bt.build_tradable_mask(label, force=False),
        label,
    )
    mask_long = mask_long[
        (mask_long["date"] >= bt.TEST_START) & (mask_long["date"] <= bt.TEST_END)
    ]
    can_buy = _mask_amount_panel(mask_long).reindex(index=label.index, columns=codes)
    dates = sorted(
        set(scores.index.astype(str))
        & set(label.index.astype(str))
        & set(can_buy.index.astype(str))
    )
    print(f"[trade] load 13:05 / pre_close for {len(dates)} days", flush=True)
    prices, pre_close = load_price_panels(bt, dates, codes)

    saved: List[Path] = []
    extra = {
        "pred": str(bt.resolve_pred_path(model_name)),
        "label": str(tr.LABEL_PATH),
        "tradable_mask": str(tr.MASK_PATH),
        "test_start": bt.TEST_START,
        "test_end": bt.TEST_END,
        "model_root": str(cfg["model_root"]),
        "entry": "5m 13:05 open",
        "buy_start_rank": buy_start_rank,
        "min_can_buy": min_can_buy,
        "buy_cash_ratio": buy_cash_ratio,
    }
    for k in keep_ns:
        print(
            f"[trade] {board} {model_name} keep_n={k} top_n={top_n} "
            f"buy_start_rank={buy_start_rank} min_can_buy={min_can_buy:g} "
            f"buy_cash_ratio={buy_cash_ratio:g} zero_cost={zero_cost} "
            f"{bt.TEST_START}–{bt.TEST_END}",
            flush=True,
        )
        daily, holdings, trades, turnover, metrics = backtest_sticky(
            scores,
            label,
            can_buy,
            prices,
            pre_close,
            capital=capital,
            top_n=top_n,
            keep_n=k,
            buy_start_rank=buy_start_rank,
            zero_cost=zero_cost,
            lot_size=lot_size,
            min_can_buy=min_can_buy,
            buy_cash_ratio=buy_cash_ratio,
        )
        out_dir = _result_dir(board, model_name, k)
        save_outputs(
            bt,
            out_dir,
            model_name=model_name,
            board=board,
            daily=daily,
            holdings=holdings,
            trades=trades,
            turnover=turnover,
            metrics=metrics,
            extra_meta=extra,
        )
        saved.append(out_dir)
    return saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sticky 13:00 backtest (JoinQuant-style)")
    p.add_argument(
        "--model",
        required=True,
        help="模型目录名。默认读 mresearch/model/{name}，与 mresearch/backtest.py 相同",
    )
    p.add_argument(
        "--board",
        choices=("is", "oos"),
        default="is",
        help="默认 is：mresearch/model，窗 20240101–20251231。oos：改读 OOS/model，窗 20260101–20260831",
    )
    p.add_argument("--keep-n", type=int, default=tr.KEEP_N, help="drop out of Top k then sell")
    p.add_argument("--k-grid", default=None, help="comma-separated keep_n, e.g. 10,50,100,500")
    p.add_argument(
        "--buy-start-rank",
        type=int,
        default=tr.BUY_START_RANK,
        help="JoinQuant BUY_START_RANK; 0 和 1 都从可买名单第 1 名开始，5 从第 5 名开始",
    )
    p.add_argument("--top-n", type=int, default=tr.TOP_N)
    p.add_argument("--capital", type=float, default=tr.CAPITAL)
    p.add_argument("--min-can-buy", type=float, default=tr.MIN_CAN_BUY)
    p.add_argument("--buy-cash-ratio", type=float, default=tr.BUY_CASH_RATIO)
    p.add_argument(
        "--zero-cost",
        action="store_true",
        help="no commission/stamp tax (compare with official backtest_one)",
    )
    p.add_argument("--lot-size", type=int, default=tr.LOT_SIZE)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run(
        args.model,
        board=args.board,
        keep_n=args.keep_n,
        k_grid=args.k_grid,
        buy_start_rank=args.buy_start_rank,
        top_n=args.top_n,
        capital=args.capital,
        zero_cost=args.zero_cost,
        lot_size=args.lot_size,
        min_can_buy=args.min_can_buy,
        buy_cash_ratio=args.buy_cash_ratio,
    )


if __name__ == "__main__":
    main()
