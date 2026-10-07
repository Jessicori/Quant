"""label_3 early stopping uses Rank IC and ignores the top-return term."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mresearch"))
from scripts.metrics import valid_criterion


def _frame():
    pred = pd.Series(range(20), index=[f"c{i:02d}" for i in range(20)], dtype=float)
    real = pred.astype(float)
    real.iloc[-2:] += 100  # inflates the top-bucket return without changing rank order
    return pred, real


def test_rank_ic_score_ignores_top_return():
    pred, real = _frame()
    rank_score, ic, top = valid_criterion(pred, real, criterion="rank_ic", top_weight=10)
    mixed, _, _ = valid_criterion(pred, real, criterion="ic_top", top_weight=10)
    expected = float(pred.rank().corr(real.rank()))
    assert rank_score == expected == 1.0
    assert top > 50
    assert mixed == ic + 10 * top
    assert mixed > rank_score + 100


def test_default_criterion_still_adds_top_return():
    pred, real = _frame()
    score, ic, top = valid_criterion(pred, real, ic_weight=1, top_weight=10)
    assert score == ic + 10 * top
