"""mresearch 简单回测：金额 can_buy=0 不买，仍等权零成本。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

QUANT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUANT_ROOT / "mresearch"))
import backtest as bt  # noqa: E402


def test_can_buy_eligible_amount_and_bool():
    amt = pd.Series([1200.0, 0.0, np.nan, 0.01])
    got = bt.can_buy_eligible(amt)
    assert list(got) == [True, False, False, True]

    flag = pd.Series([True, False, pd.NA], dtype="boolean")
    got_b = bt.can_buy_eligible(flag)
    assert list(got_b.astype(bool)) == [True, False, False]


def test_overlay_leaves_amount_mask():
    mask = pd.DataFrame(
        {
            "date": ["20240102", "20240102"],
            "code": ["sz.000001", "sz.000002"],
            "can_buy": [1000.0, 0.0],
            "can_sell": [800.0, 50.0],
        }
    )
    label = pd.DataFrame({"sz.000001": [0.01], "sz.000002": [0.02]}, index=["20240102"])
    out = bt.overlay_has_label(mask, label)
    assert list(out["can_buy"]) == [1000.0, 0.0]
    assert "not_limit_up" not in out.columns


def test_mask_to_panel_amount_gt_zero():
    mask = pd.DataFrame(
        {
            "date": ["20240102", "20240102", "20240102"],
            "code": ["sz.000001", "sz.000002", "sz.000003"],
            "can_buy": [5000.0, 0.0, 1.0],
        }
    )
    panel = bt.mask_to_panel(mask)
    assert bool(panel.loc["20240102", "sz.000001"]) is True
    assert bool(panel.loc["20240102", "sz.000002"]) is False
    assert bool(panel.loc["20240102", "sz.000003"]) is True


def test_backtest_one_skips_zero_amount_keeps_equal_weight():
    scores = pd.DataFrame(
        {
            "sz.000001": [3.0],
            "sz.000002": [2.0],
            "sz.000003": [1.0],
        },
        index=["20240102"],
    )
    label = pd.DataFrame(
        {
            "sz.000001": [0.10],
            "sz.000002": [0.02],
            "sz.000003": [0.04],
        },
        index=["20240102"],
    )
    can_buy = pd.DataFrame(
        {
            "sz.000001": [0.0],
            "sz.000002": [8000.0],
            "sz.000003": [9000.0],
        },
        index=["20240102"],
    )
    daily, metrics = bt.backtest_one(scores, label, can_buy, capital=100_000, top_n=2)
    assert metrics["n_days"] == 1
    assert metrics["mean_stk_num"] == 2.0
    # 最高分 000001 因 can_buy=0 被跳过；等权 000002/000003，无费无滑点
    assert daily.iloc[0]["daily_return"] == pytest.approx(0.03)
    assert daily.iloc[0]["pnl"] == pytest.approx(100_000 * 0.03)


def test_rebuild_mask_refuses_v4(monkeypatch, tmp_path):
    monkeypatch.setattr(bt, "MASK_PATH", tmp_path / "tradable_mask.fea")
    monkeypatch.setattr(bt, "MASK_META_PATH", tmp_path / "tradable_mask_meta.json")
    (tmp_path / "tradable_mask.fea").write_bytes(b"x")
    (tmp_path / "tradable_mask_meta.json").write_text(
        '{"version": 4, "columns": ["date", "code", "can_buy", "can_sell"]}',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="禁止 --rebuild-mask"):
        bt.build_tradable_mask(pd.DataFrame(), force=True)
