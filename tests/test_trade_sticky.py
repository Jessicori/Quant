"""滞留调仓：留 / 卖 / 空位均分 / 买起点。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trade.backtest import (  # noqa: E402
    backtest_sticky,
    is_limit_down_price,
    limit_down_price,
    max_lots,
    order_cost,
    pick_new_buys,
    ranked_codes,
    tradable_ranked,
)

CODES = [f"sz.00000{i}" for i in range(1, 6)]
DATES = ["20240102", "20240103", "20240104"]


def _panel(values: dict, dates=DATES, codes=CODES) -> pd.DataFrame:
    """values[(date, code)] = number. Missing → NaN."""
    df = pd.DataFrame(index=dates, columns=codes, dtype=float)
    for (d, c), v in values.items():
        df.loc[d, c] = v
    return df


def _base(
    scores: pd.DataFrame,
    y: pd.DataFrame,
    *,
    can_buy: pd.DataFrame | None = None,
    prices: pd.DataFrame | None = None,
    pre_close: pd.DataFrame | None = None,
    **kwargs,
):
    if can_buy is None:
        can_buy = pd.DataFrame(True, index=scores.index, columns=scores.columns)
    if prices is None:
        prices = pd.DataFrame(10.0, index=scores.index, columns=scores.columns)
    if pre_close is None:
        pre_close = pd.DataFrame(10.0, index=prices.index, columns=prices.columns)
    terminal = "20240105"
    if terminal not in prices.index:
        prices = pd.concat([prices, prices.iloc[[-1]].set_axis([terminal])])
        pre_close = pd.concat([pre_close, pre_close.iloc[[-1]].set_axis([terminal])])
    params = dict(
        capital=20_000,
        top_n=2,
        keep_n=3,
        buy_start_rank=1,
        zero_cost=True,
        lot_size=100,
        buy_cash_ratio=1.0,
    )
    params.update(kwargs)
    return backtest_sticky(scores, y, can_buy, prices, pre_close, **params)


def test_ranked_and_tradable() -> None:
    row = pd.Series({"sz.000002": 0.2, "sz.000001": 0.9, "sz.000003": np.nan})
    assert ranked_codes(row) == ["sz.000001", "sz.000002"]
    can = pd.Series({"sz.000001": False, "sz.000002": True})
    assert tradable_ranked(ranked_codes(row), can) == ["sz.000002"]


def test_pick_new_buys_skips_held_and_start_rank() -> None:
    ranked = ["A", "B", "C", "D"]
    assert pick_new_buys(ranked, exclude=["A"], n=2, start_rank=1) == ["B", "C"]
    assert pick_new_buys(ranked, exclude=[], n=2, start_rank=2) == ["B", "C"]
    assert pick_new_buys(ranked, exclude=["B"], n=1, start_rank=2) == ["C"]


def test_order_cost_jq() -> None:
    assert order_cost(100_000, side="buy", zero_cost=True) == 0.0
    assert order_cost(100_000, side="buy", zero_cost=False) == 10.0  # 万一
    sell = order_cost(100_000, side="sell", zero_cost=False)
    assert abs(sell - (10.0 + 50.0)) < 1e-9  # 万一 + 印花税万五
    assert order_cost(1_000, side="buy", zero_cost=False) == 5.0  # 最低 5 元


def test_max_lots_skip_under_100() -> None:
    assert max_lots(50.0, 50.0, 10.0, zero_cost=True, lot_size=100) == 0
    assert max_lots(10_000, 10_000, 10.0, zero_cost=True, lot_size=100) == 1000


def test_keep_inside_band() -> None:
    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240102", "sz.000003"): 3,
            ("20240103", "sz.000001"): 5,
            ("20240103", "sz.000002"): 4,
            ("20240103", "sz.000003"): 3,
            ("20240104", "sz.000001"): 5,
            ("20240104", "sz.000002"): 4,
            ("20240104", "sz.000003"): 3,
        }
    )
    y = pd.DataFrame(0.0, index=DATES, columns=CODES)
    daily, holdings, trades, turnover, _ = _base(scores, y)
    buys = trades[trades["side"] == "buy"]
    sells = trades[trades["side"] == "sell"]
    assert set(buys.loc[buys["date"] == "20240102", "code"]) == {"sz.000001", "sz.000002"}
    assert sells.empty
    d2 = holdings[holdings["date"] == "20240103"]
    assert set(d2["code"]) == {"sz.000001", "sz.000002"}
    assert float(turnover.loc[turnover["date"] == "20240103", "overlap"].iloc[0]) == 1.0


def test_sell_when_drop_out_and_fill() -> None:
    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240102", "sz.000003"): 3,
            ("20240102", "sz.000004"): 2,
            ("20240103", "sz.000001"): 5,
            ("20240103", "sz.000003"): 4,
            ("20240103", "sz.000004"): 3,
            ("20240103", "sz.000002"): 0,
            ("20240104", "sz.000001"): 5,
            ("20240104", "sz.000003"): 4,
            ("20240104", "sz.000004"): 3,
            ("20240104", "sz.000002"): 0,
        }
    )
    y = pd.DataFrame(0.0, index=DATES, columns=CODES)
    daily, holdings, trades, _, _ = _base(scores, y, keep_n=3, top_n=2)
    sells = trades[(trades["side"] == "sell") & (trades["date"] == "20240103")]
    buys = trades[(trades["side"] == "buy") & (trades["date"] == "20240103")]
    assert list(sells["code"]) == ["sz.000002"]
    assert list(buys["code"]) == ["sz.000003"]
    held = set(holdings.loc[holdings["date"] == "20240103", "code"])
    assert held == {"sz.000001", "sz.000003"}


def test_budget_splits_remaining_cash() -> None:
    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240102", "sz.000003"): 3,
            ("20240103", "sz.000001"): 5,
            ("20240103", "sz.000003"): 4,
            ("20240103", "sz.000004"): 3,
            ("20240103", "sz.000002"): 0,
            ("20240104", "sz.000001"): 5,
            ("20240104", "sz.000003"): 4,
            ("20240104", "sz.000002"): 0,
        }
    )
    y = pd.DataFrame(0.0, index=DATES, columns=CODES)
    y.loc["20240102", "sz.000002"] = 0.10
    prices = pd.DataFrame(10.0, index=DATES, columns=CODES)
    prices.loc["20240103":, "sz.000002"] = 11.0
    _, _, trades, _, _ = _base(scores, y, prices=prices, capital=20_000, keep_n=3, top_n=2)
    buy2 = trades[(trades["side"] == "buy") & (trades["date"] == "20240103")].iloc[0]
    # B 买 1 万，隔夜 ×1.1 → 卖出 1.1 万，唯一空位拿全部剩余资金
    assert abs(float(buy2["notional"]) - 11_000) < 1e-6
    assert int(buy2["shares"]) == 1100


def test_buy_start_rank_skips_top() -> None:
    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240102", "sz.000003"): 3,
        }
    )
    y = pd.DataFrame(0.0, index=["20240102"], columns=CODES)
    prices = pd.DataFrame(10.0, index=["20240102"], columns=CODES)
    can = pd.DataFrame(True, index=["20240102"], columns=CODES)
    _, holdings, trades, _, _ = backtest_sticky(
        scores.loc[["20240102"]],
        y,
        can,
        prices,
        pd.DataFrame(10.0, index=prices.index, columns=CODES),
        capital=10_000,
        top_n=1,
        keep_n=10,
        buy_start_rank=2,
        zero_cost=True,
        lot_size=100,
    )
    assert list(trades.loc[trades["side"] == "buy", "code"]) == ["sz.000002"]
    assert list(holdings["code"]) == ["sz.000002"]


def test_missing_y_does_not_block_sell() -> None:
    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240103", "sz.000002"): 9,
            ("20240103", "sz.000001"): 1,
            ("20240104", "sz.000002"): 9,
            ("20240104", "sz.000001"): 1,
        }
    )
    y = pd.DataFrame(0.0, index=DATES, columns=CODES)
    y.loc["20240103", "sz.000001"] = np.nan
    daily, holdings, trades, turnover, _ = _base(scores, y, top_n=1, keep_n=1)
    sells = trades[trades["side"] == "sell"]
    assert list(sells.loc[sells["date"] == "20240103", "code"]) == ["sz.000001"]
    assert set(holdings.loc[holdings["date"] == "20240103", "code"]) == {"sz.000002"}
    assert int(turnover.loc[turnover["date"] == "20240103", "n_unsellable"].iloc[0]) == 0
    assert sells.loc[sells["date"] == "20240104"].empty


def test_limit_down_cannot_sell() -> None:
    assert limit_down_price(10.0, 0.10) == 9.0
    assert is_limit_down_price(9.0, 10.0, 0.10)
    assert not is_limit_down_price(9.01, 10.0, 0.10)

    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240103", "sz.000002"): 9,
            ("20240103", "sz.000001"): 1,
            ("20240104", "sz.000002"): 9,
            ("20240104", "sz.000001"): 1,
        }
    )
    y = pd.DataFrame(0.0, index=DATES, columns=CODES)
    prices = pd.DataFrame(10.0, index=DATES, columns=CODES)
    prices.loc["20240103", "sz.000001"] = 9.0
    pre = pd.DataFrame(10.0, index=DATES, columns=CODES)
    _, holdings, trades, turnover, _ = backtest_sticky(
        scores,
        y,
        pd.DataFrame(True, index=DATES, columns=CODES),
        prices,
        pre,
        capital=10_000,
        top_n=1,
        keep_n=1,
        buy_start_rank=1,
        zero_cost=True,
        lot_size=100,
    )
    assert trades[(trades["side"] == "sell") & (trades["date"] == "20240103")].empty
    assert set(holdings.loc[holdings["date"] == "20240103", "code"]) == {"sz.000001"}
    assert int(turnover.loc[turnover["date"] == "20240103", "n_unsellable"].iloc[0]) == 1
    assert list(trades.loc[(trades["side"] == "sell") & (trades["date"] == "20240104"), "code"]) == [
        "sz.000001"
    ]


def test_prices_mark_kept_shares() -> None:
    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240103", "sz.000001"): 5,
            ("20240103", "sz.000002"): 4,
            ("20240104", "sz.000001"): 5,
            ("20240104", "sz.000002"): 4,
        }
    )
    y = pd.DataFrame(0.0, index=DATES, columns=CODES)
    y.loc["20240102", "sz.000001"] = 0.10
    prices = pd.DataFrame(10.0, index=DATES, columns=CODES)
    prices.loc["20240103":, "sz.000001"] = 11.0
    daily, _, _, _, metrics = _base(scores, y, prices=prices, capital=20_000)
    # 2 万等权，仅 A 赚 10% → 组合 +5%
    assert abs(float(daily.loc["20240102", "daily_return"]) - 0.05) < 1e-9
    assert abs(float(daily.loc["20240102", "Nav"]) - 21_000) < 1e-6
    assert metrics["n_days"] == 3


def test_min_ask_and_limit_up_block_buy() -> None:
    scores = _panel(
        {
            ("20240102", "sz.000001"): 5,
            ("20240102", "sz.000002"): 4,
            ("20240102", "sz.000003"): 3,
        }
    )
    y = pd.DataFrame(0.0, index=["20240102"], columns=CODES)
    prices = pd.DataFrame(10.0, index=["20240102"], columns=CODES)
    prices.loc["20240102", "sz.000001"] = 11.0  # 前收 10，主板涨停 11
    can = pd.DataFrame(100_000.0, index=["20240102"], columns=CODES)
    can.loc["20240102", "sz.000002"] = 50_000.0  # 门槛是严格大于
    pre = pd.DataFrame(10.0, index=["20240102"], columns=CODES)
    _, _, trades, _, _ = backtest_sticky(
        scores.loc[["20240102"]],
        y,
        can,
        prices,
        pre,
        capital=20_000,
        top_n=2,
        keep_n=10,
        buy_start_rank=0,
        zero_cost=True,
        lot_size=100,
        min_can_buy=50_000.0,
        buy_cash_ratio=1.0,
    )
    assert list(trades.loc[trades["side"] == "buy", "code"]) == ["sz.000003"]


def test_buy_cash_ratio_floors_lots() -> None:
    scores = _panel({("20240102", "sz.000001"): 5, ("20240102", "sz.000002"): 4})
    y = pd.DataFrame(0.0, index=["20240102"], columns=CODES)
    prices = pd.DataFrame(10.0, index=["20240102"], columns=CODES)
    _, _, trades, _, _ = backtest_sticky(
        scores.loc[["20240102"]],
        y,
        pd.DataFrame(True, index=["20240102"], columns=CODES),
        prices,
        pd.DataFrame(10.0, index=prices.index, columns=CODES),
        capital=20_000,
        top_n=2,
        keep_n=10,
        buy_start_rank=0,
        zero_cost=True,
        lot_size=100,
        min_can_buy=0.0,
        buy_cash_ratio=0.99,
    )
    # 单只预算 1 万 × 0.99 = 9900 → 900 股
    assert set(trades.loc[trades["side"] == "buy", "shares"]) == {900}
