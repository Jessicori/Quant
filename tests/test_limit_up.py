"""交易所涨停价：前收 × 幅度后四舍五入到分。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mresearch"))
from backtest import (  # noqa: E402
    is_empty_sell_book,
    is_limit_up_price,
    limit_up_price,
    limit_up_ratio,
    round_to_fen,
    to_jq_code,
    to_sz_code,
)


def test_to_sz_code() -> None:
    assert to_sz_code("SZSE.000001") == "sz.000001"
    assert to_sz_code("sz.300001") == "sz.300001"


def test_to_jq_code() -> None:
    assert to_jq_code("sz.000001") == "000001.XSHE"
    assert to_jq_code("sz.300001") == "300001.XSHE"
    assert to_jq_code("sh.600000") == "600000.XSHG"


def test_limit_up_ratio_by_board() -> None:
    assert limit_up_ratio("sz.000001") == 0.10
    assert limit_up_ratio("sz.002001") == 0.10
    assert limit_up_ratio("sz.300001") == 0.20
    assert limit_up_ratio("sz.301001") == 0.20


def test_cheap_stock_limit_is_below_ten_percent() -> None:
    # 1.53 × 1.10 = 1.683 → 1.68，实际涨幅约 9.80%，不是 9.9%/10%
    cap = limit_up_price(1.53, 0.10)
    assert cap == 1.68
    assert math.isclose(cap / 1.53 - 1.0, 0.098039215686, rel_tol=1e-9)
    assert is_limit_up_price(1.68, 1.53, 0.10)
    assert not is_limit_up_price(1.67, 1.53, 0.10)


def test_percent_threshold_would_miss_cheap_limit() -> None:
    """旧逻辑 gap>=9.9% 会漏掉已涨停的低价股。"""
    cap = limit_up_price(1.53, 0.10)
    actual_ret = cap / 1.53 - 1.0
    assert actual_ret < 0.099
    assert is_limit_up_price(cap, 1.53, 0.10)


def test_round_half_up_to_fen() -> None:
    assert round_to_fen(5.511) == 5.51
    assert limit_up_price(5.01, 0.10) == 5.51
    assert limit_up_price(10.00, 0.10) == 11.00
    assert limit_up_price(10.00, 0.20) == 12.00


def test_empty_sell_book() -> None:
    zeros = [0.0] * 5
    assert is_empty_sell_book(zeros, zeros)
    assert is_empty_sell_book([0, 0, 0, 0, 0], [0, 0, 0, 0, 0])
    assert not is_empty_sell_book([9.28, 0, 0, 0, 0], [100, 0, 0, 0, 0])
    assert not is_empty_sell_book([float("nan")] * 5, [float("nan")] * 5)
