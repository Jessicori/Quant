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
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import spec as tr  # noqa: E402

QUANT_ROOT = tr.QUANT_ROOT
MRESEARCH = tr.MRESEARCH_ROOT
_SCRIPTS = MRESEARCH / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from execution import ExecutionPriceStore, execution_reason, execution_reasons  # noqa: E402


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


def _normalize_panel(panel: Optional[pd.DataFrame]) -> pd.DataFrame:
    out = pd.DataFrame() if panel is None else panel.copy()
    out.index = out.index.astype(str)
    out.columns = out.columns.astype(str)
    if out.index.has_duplicates or out.columns.has_duplicates:
        raise ValueError("duplicate date/code in trade input panel")
    return out.sort_index()


def _synthetic_snapshot(
    date: str, prices: pd.DataFrame, pre_close: pd.DataFrame
) -> pd.DataFrame:
    """Compatibility for explicitly supplied price/pre-close test panels.

    This path has no real order book and is never used by run(). Missing pre-close
    stays unknown, rather than authorizing execution from a guessed limit.
    """
    px = prices.loc[date] if date in prices.index else pd.Series(dtype=float)
    pre = pre_close.loc[date] if date in pre_close.index else pd.Series(dtype=float)
    snap = pd.DataFrame(index=px.index)
    snap["price"] = pd.to_numeric(px, errors="coerce")
    snap["adjusted_price"] = snap["price"]
    snap["adj_factor"] = 1.0
    snap["pre_close"] = pd.to_numeric(pre.reindex(px.index), errors="coerce")
    snap["high_limit"] = [limit_up_price(v, limit_ratio(c)) for c, v in snap["pre_close"].items()]
    snap["low_limit"] = [limit_down_price(v, limit_ratio(c)) for c, v in snap["pre_close"].items()]
    snap["ask_amount"] = 1.0
    snap["bid_amount"] = 1.0
    snap["quote_known"] = True
    snap["quote_time"] = "synthetic_price_panel"
    return snap


def backtest_sticky(
    scores: pd.DataFrame,
    label: Optional[pd.DataFrame],
    can_buy: pd.DataFrame,
    prices: Optional[pd.DataFrame] = None,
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
    get_snapshot: Optional[Callable[[str], pd.DataFrame]] = None,
    calendar: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Price-driven whole-share account; labels are used only for IC.

    Keep ranked positions inside Top keep_n. Missing signals pause rebalancing;
    missing individual scores do not establish that a position dropped out.
    Delayed exits occupy cash/slots until an execution snapshot permits selling.
    Only the next trading day marks the last period; it does not rebalance.
    """
    scores, label, can_buy = map(_normalize_panel, (scores, label, can_buy))
    prices, pre_close = map(_normalize_panel, (prices, pre_close))
    synthetic = get_snapshot is None
    if get_snapshot is None:
        get_snapshot = lambda d: _synthetic_snapshot(d, prices, pre_close)
    dates: List[str] = []
    terminal_date: Optional[str] = None
    if not scores.empty:
        first, last = str(scores.index.min()), str(scores.index.max())
        all_days = sorted(set(str(d) for d in (calendar if calendar is not None else prices.index)))
        if not all_days:
            all_days = sorted(set(scores.index))
        dates = [d for d in all_days if first <= d <= last]
        if not set(scores.index).issubset(set(dates)):
            raise ValueError("score dates are outside the supplied trading calendar")
        following = [d for d in all_days if d > last]
        terminal_date = following[0] if following else None
        if calendar is not None and terminal_date is None:
            raise ValueError("trade account requires the next trading day for terminal valuation")

    cash = float(capital)
    positions: Dict[str, Dict[str, Any]] = {}
    daily_rows: List[dict] = []
    holding_rows: List[dict] = []
    trade_rows: List[dict] = []
    turn_rows: List[dict] = []
    blocked_exits: List[dict] = []
    corporate_events: List[dict] = []
    corporate_unverified = False

    for date in dates + ([terminal_date] if terminal_date is not None else []):
        snapshot = get_snapshot(date).copy()
        snapshot.index = snapshot.index.astype(str)
        if snapshot.index.has_duplicates or "price" not in snapshot.columns:
            raise ValueError(f"invalid execution snapshot for {date}")
        valid_prices = pd.to_numeric(snapshot["price"], errors="coerce")
        if not synthetic and not ((valid_prices > 0) & np.isfinite(valid_prices)).any():
            raise ValueError(f"execution prices missing for the entire trading day {date}")

        n_estimated = 0
        for code, pos in positions.items():
            obs = snapshot.loc[code] if code in snapshot.index else pd.Series(dtype=object)
            px = obs.get("price", np.nan)
            if _finite(px) and float(px) > 0:
                pos["mark"] = float(px)
                pos["mark_date"] = date
                pos["price_estimated"] = False
            else:
                pos["price_estimated"] = True
                n_estimated += 1
            factor = obs.get("adj_factor", np.nan)
            if _finite(factor) and float(factor) > 0:
                previous_factor = pos.get("adj_factor", np.nan)
                if _finite(previous_factor) and not np.isclose(float(factor), float(previous_factor), rtol=1e-10, atol=0):
                    corporate_unverified = True
                    corporate_events.append({
                        'date': date,
                        'code': code,
                        'entry_date': pos['entry_date'],
                        'previous_adj_factor': float(previous_factor),
                        'adj_factor': float(factor),
                    })
                pos["adj_factor"] = float(factor)
            else:
                corporate_unverified = True
            pos["value"] = int(pos["shares"]) * float(pos["mark"])

        nav_before = cash + sum(float(p["value"]) for p in positions.values())
        if daily_rows:
            previous = daily_rows[-1]
            previous["next_valuation_nav"] = nav_before
            previous["next_valuation_date"] = date
            previous["Nav"] = nav_before
            previous["daily_return"] = nav_before / previous["nav_after"] - 1.0 if previous["nav_after"] > 0 else 0.0
            previous["return_estimated"] = bool(n_estimated or previous["n_estimated_positions"] or corporate_unverified)
            previous["valuation_verified"] = not previous["return_estimated"]
            previous["return_complete"] = True
            turn_rows[-1]["nav_fwd"] = nav_before
            turn_rows[-1]["next_valuation_nav"] = nav_before
        if date == terminal_date:
            break

        sc = scores.loc[date] if date in scores.index else pd.Series(dtype=float)
        y_row = label.loc[date] if date in label.index else pd.Series(dtype=float)
        elig = can_buy.loc[date] if date in can_buy.index else pd.Series(dtype=float)
        ranked = ranked_codes(sc)
        has_signal = bool(ranked)
        if has_signal and date not in can_buy.index:
            raise ValueError(f"research mask missing for signal date {date}")
        if has_signal:
            scored_amounts = pd.to_numeric(elig.reindex(ranked), errors="coerce")
            if not np.isfinite(scored_amounts.to_numpy(dtype=float)).any():
                raise ValueError(f"research mask missing for all scored codes on {date}")
        top_keep = set(ranked[:int(keep_n)])
        rank_of = {c: i + 1 for i, c in enumerate(ranked)}
        held = list(positions)
        cash_before = cash
        sell_gross = fee_sell = fee_buy = 0.0
        n_sell = n_unsellable = n_missing_score = 0
        for code in held:
            pos = positions[code]
            pos["exit_block_reason"] = None
            if not has_signal or code in top_keep:
                continue
            if not _finite(_row_get(sc, code)):
                pos["exit_block_reason"] = "missing_score"
                n_missing_score += 1
                continue
            obs = snapshot.loc[code] if code in snapshot.index else pd.Series(dtype=object)
            reason = execution_reason(obs, "sell", date=date, entry_date=pos["entry_date"])
            if reason != "ok":
                pos["exit_block_reason"] = reason
                n_unsellable += 1
                blocked_exits.append({
                    'date': date,
                    'code': code,
                    'entry_date': pos['entry_date'],
                    'reason': reason,
                })
                continue
            px = float(obs["price"])
            notional = int(pos["shares"]) * px
            fee = order_cost(notional, side="sell", zero_cost=zero_cost)
            sell_gross += notional
            fee_sell += fee
            cash += notional - fee
            positions.pop(code)
            n_sell += 1
            trade_rows.append({
                'date': date,
                'side': 'sell',
                'code': code,
                'shares': int(pos['shares']),
                'price': px,
                'notional': notional,
                'fee': fee,
                'rank': rank_of.get(code, np.nan),
                'score': _row_get(sc, code),
                'reason': 'drop_keep_n',
                'entry_date': pos['entry_date'],
                'quote_time': obs.get('quote_time'),
            })

        still_held = list(positions)
        free_slots = max(int(top_n) - len(still_held), 0)
        eligible_ranked = []
        if has_signal:
            buy_reasons = (
                snapshot["buy_reason"] if "buy_reason" in snapshot.columns
                else execution_reasons(snapshot, "buy")
            )
            execution_allowed = set(buy_reasons.index[buy_reasons.eq("ok")])
            eligible_ranked = [
                code for code in ranked
                if code in execution_allowed and ask_amount_ok(_cell(elig, code), min_can_buy)
            ]
        to_buy = pick_new_buys(eligible_ranked, held, free_slots, start_rank=buy_start_rank)
        value_each = (cash_before + sell_gross) / len(to_buy) if to_buy else 0.0
        n_bought = 0
        for code in to_buy:
            obs = snapshot.loc[code]
            px = float(obs["price"])
            shares = _shares_from_use(cash, min(value_each, cash) * float(buy_cash_ratio), px, zero_cost=zero_cost, lot_size=lot_size)
            if shares < lot_size:
                continue
            notional = shares * px
            fee = order_cost(notional, side="buy", zero_cost=zero_cost)
            if notional + fee > cash + 1e-9:
                continue
            cash -= notional + fee
            fee_buy += fee
            factor = obs.get("adj_factor", np.nan)
            if not _finite(factor) or float(factor) <= 0:
                corporate_unverified = True
            positions[code] = {
                'shares': int(shares),
                'mark': px,
                'value': notional,
                'entry_date': date,
                'adj_factor': float(factor) if _finite(factor) else np.nan,
                'exit_block_reason': None,
                'mark_date': date,
                'price_estimated': False,
            }
            n_bought += 1
            trade_rows.append({
                'date': date,
                'side': 'buy',
                'code': code,
                'shares': shares,
                'price': px,
                'notional': notional,
                'fee': fee,
                'rank': rank_of.get(code, np.nan),
                'score': _row_get(sc, code),
                'reason': 'fill_slot',
                'entry_date': date,
                'quote_time': obs.get('quote_time'),
            })

        nav_after = cash + sum(float(p["value"]) for p in positions.values())
        if not np.isclose(nav_after, nav_before - fee_buy - fee_sell, rtol=1e-10, atol=1e-7):
            raise AssertionError(f"cash/position account does not reconcile on {date}")
        if cash < -1e-7 or len(positions) > int(top_n):
            raise AssertionError(f"cash or position-slot constraint violated on {date}")
        n_keep = len(still_held)
        n_held_open = len(held)
        overlap = n_keep / n_held_open if n_held_open else np.nan
        for slot, (code, pos) in enumerate(positions.items(), 1):
            holding_rows.append({
                'date': date,
                'slot': slot,
                'code': code,
                'shares': int(pos['shares']),
                'price': float(pos['mark']),
                'value': float(pos['value']),
                'entry_date': pos['entry_date'],
                'rank': rank_of.get(code, np.nan),
                'score': _row_get(sc, code),
                'in_keep': code in top_keep,
                'exit_block_reason': pos.get('exit_block_reason'),
                'corporate_action_unverified': corporate_unverified,
            })

        ic = np.nan
        df_ic = pd.concat([sc.rename("score"), y_row.rename("ret"), elig.rename("can_buy")], axis=1).dropna(subset=["score", "ret"])
        df_ic = df_ic[df_ic["can_buy"].map(lambda v: ask_amount_ok(v, min_can_buy))]
        if len(df_ic) > 2:
            ic = float(df_ic["score"].corr(df_ic["ret"]))
        daily_rows.append({
            'date': date,
            'daily_return': np.nan,
            'stk_num': len(positions),
            'ic': ic,
            'cash': cash,
            'nav_before': nav_before,
            'fee_buy': fee_buy,
            'fee_sell': fee_sell,
            'nav_after': nav_after,
            'next_valuation_nav': np.nan,
            'next_valuation_date': None,
            'Nav': np.nan,
            'n_sell': n_sell,
            'n_buy': n_bought,
            'n_keep': n_keep,
            'n_unsellable': n_unsellable,
            'n_missing_score': n_missing_score,
            'n_estimated_positions': n_estimated,
            'corporate_action_unverified': corporate_unverified,
            'return_estimated': bool(n_estimated or corporate_unverified),
            'valuation_verified': not bool(n_estimated or corporate_unverified),
            'return_complete': False,
            'has_signal': has_signal,
        })
        turn_rows.append({
            'date': date,
            'n_held_open': n_held_open,
            'n_sell': n_sell,
            'n_keep': n_keep,
            'n_buy': n_bought,
            'n_held_close': len(positions),
            'n_unsellable': n_unsellable,
            'n_missing_score': n_missing_score,
            'overlap': overlap,
            'cash': cash,
            'nav_before': nav_before,
            'fee_buy': fee_buy,
            'fee_sell': fee_sell,
            'nav_after': nav_after,
            'nav_fwd': np.nan,
            'next_valuation_nav': np.nan,
        })

    daily, holdings, trades, turnover = map(pd.DataFrame, (daily_rows, holding_rows, trade_rows, turn_rows))
    metrics = {
        'capital': capital,
        'top_n': int(top_n),
        'keep_n': int(keep_n),
        'buy_start_rank': int(buy_start_rank),
        'zero_cost': bool(zero_cost),
        'min_can_buy': float(min_can_buy),
        'buy_cash_ratio': float(buy_cash_ratio),
        'lot_size': int(lot_size),
        'n_days': int(len(daily)),
        'return_protocol': 'sticky_price_account_v1',
        'account_basis': 'whole raw shares; raw execution price; no inferred dividend/share adjustment',
        'corporate_action_unverified': corporate_unverified,
        'corporate_action_events': corporate_events,
        'execution_source': 'synthetic_price_panels' if synthetic else 'strict_1305_open_and_at_or_before_1300_tick',
        'blocked_exits': blocked_exits,
        'n_sell_blocked_attempts': len(blocked_exits),
        'valuation_end': terminal_date,
        'fee_return_attribution': 'daily_return remains next valuation / nav_after; fee-return attribution and annual/drawdown convention await step 6',
    }
    if daily.empty:
        metrics.update({"valuation_verified": True, "evaluation_complete": True})
        return daily, holdings, trades, turnover, metrics
    daily = daily.set_index("date")
    daily["Nav_compound"] = daily["Nav"]
    daily["Max_Nav"] = daily["Nav"].cummax()
    daily["drawdown"] = daily["Max_Nav"] - daily["Nav"]
    daily["pnl"] = daily["Nav"] - capital
    ann_ret = float(daily["daily_return"].mean() * 250)
    ann_vol = float(daily["daily_return"].std(ddof=0) * math.sqrt(250))
    ov = turnover["overlap"].replace([np.inf, -np.inf], np.nan)
    verified = bool(daily["valuation_verified"].all() and not synthetic)
    complete = bool(daily["return_complete"].all())
    metrics.update({
        'ann_ret': ann_ret,
        'ann_vol': ann_vol,
        'max_drawdown': float(daily['drawdown'].max()),
        'sharpe_rf4pct': (ann_ret - 0.04) / ann_vol if ann_vol > 0 else np.nan,
        'mean_ic': float(daily['ic'].mean()),
        'mean_stk_num': float(daily['stk_num'].mean()),
        'mean_overlap': float(ov.mean()) if ov.notna().any() else np.nan,
        'mean_n_sell': float(daily['n_sell'].mean()),
        'mean_n_buy': float(daily['n_buy'].mean()),
        'final_nav': float(daily['Nav'].iloc[-1]),
        'final_cash': float(cash),
        'n_trades': int(len(trades)),
        'n_estimated_days': int(daily['return_estimated'].sum()),
        'valuation_verified': verified,
        'evaluation_complete': bool(complete and verified),
        'evaluation_status': 'complete' if complete and verified else 'unverified_valuation',
        'pending_positions': [{
            'code': code,
            'entry_date': p['entry_date'],
            'shares': int(p['shares']),
            'last_price': float(p['mark']),
            'value': float(p['value']),
            'exit_block_reason': p.get('exit_block_reason'),
            'exit_block_reason_date': dates[-1] if dates else None,
        } for (code, p) in positions.items() if p.get('exit_block_reason') and p.get('exit_block_reason') != 'missing_score'],
    })
    metrics["final_positions"] = [
        {"code": code, "entry_date": p["entry_date"], "shares": int(p["shares"]),
         "valuation_date": terminal_date or (dates[-1] if dates else None),
         "last_price_date": p["mark_date"], "price": float(p["mark"]),
         "value": float(p["value"]), "price_estimated": p["price_estimated"],
         "last_decision_exit_block_reason": p.get("exit_block_reason"),
         "last_decision_date": dates[-1] if dates else None}
        for code, p in positions.items()
    ]
    daily.attrs["blocked_exits"] = blocked_exits
    daily.attrs["corporate_action_events"] = corporate_events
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
            "labels are diagnostic only; buys require the existing can_buy amount gate "
            "plus a fresh pre-13:00 execution quote and actual limit fields; "
            "missing execution data, limit-down or empty bid block sells. "
            "Corporate actions without event details are marked unverified."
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

    scores = _normalize_panel(bt.load_scores(model_name))
    if scores.empty:
        raise ValueError("no score dates for trade backtest")
    label = bt.load_label_panel(label_path=tr.LABEL_PATH) if tr.LABEL_PATH.exists() else pd.DataFrame()
    codes = list(scores.columns)
    mask_long = bt.load_research_mask()
    mask_long = mask_long[(mask_long["date"] >= bt.TEST_START) & (mask_long["date"] <= bt.TEST_END)]
    can_buy = _mask_amount_panel(mask_long).reindex(columns=codes)
    store = ExecutionPriceStore()
    calendar = sorted(set(str(d) for d in store.calendar))
    first, last = str(scores.index.min()), str(scores.index.max())
    dates = [d for d in calendar if first <= d <= last]
    following = [d for d in calendar if d > last]
    if not set(scores.index).issubset(set(dates)) or not following:
        raise ValueError("score dates or next valuation day missing from execution calendar")
    # Validate every day before writing any result; do not use date-only legacy caches.
    print(f"[trade] validate execution snapshots for {len(dates) + 1} days", flush=True)
    if hasattr(store, "prefetch"):
        store.prefetch(dates + following[:1])
    for date in dates + following[:1]:
        snapshot = store.get_snapshot(date)
        px = pd.to_numeric(snapshot["price"], errors="coerce")
        if not ((px > 0) & np.isfinite(px)).any():
            raise ValueError(f"execution prices missing for the entire trading day {date}")

    saved: List[Path] = []
    extra = {
        "pred": str(bt.resolve_pred_path(model_name)),
        "label": str(tr.LABEL_PATH),
        "tradable_mask": str(tr.MASK_PATH),
        "test_start": bt.TEST_START,
        "test_end": bt.TEST_END,
        "model_root": str(cfg["model_root"]),
        "entry": "strict 5m 13:05 open; tick snapshot at or before 13:00, age <= 60 seconds",
        "execution_price_cache": "in-memory ExecutionPriceStore; legacy date-only cache is not used",
        "price_source_limits": getattr(store, "source_limits", {}),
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
            capital=capital,
            get_snapshot=store.get_snapshot,
            calendar=calendar,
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
