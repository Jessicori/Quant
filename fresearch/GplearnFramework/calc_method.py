"""Fitness: original score shape on daily fea (IC + group hedge; style ignored)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from alphagen.data.expression import Expression
from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr
from alphagen.utils.pytorch_utils import normalize_by_day
from alphagen_qlib.fea_calculator import FeaStockDataCalculator

from basic_functions import calc_formula_length
from expr_bridge import tree_to_expression


def _cs_group_long_short(
    factor: Tensor,
    ret: Tensor,
    group_num: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Per-day: rank factor into `group_num` buckets, mean ret of top - bottom.
    Returns (hedge_series, long_series, short_series), each shape (T,).
    """
    t, s = factor.shape
    hedge = factor.new_zeros(t)
    long = factor.new_zeros(t)
    short = factor.new_zeros(t)
    # valid mask
    for i in range(t):
        f = factor[i]
        r = ret[i]
        mask = torch.isfinite(f) & torch.isfinite(r)
        n = int(mask.sum().item())
        if n < group_num * 2:
            hedge[i] = float("nan")
            long[i] = float("nan")
            short[i] = float("nan")
            continue
        fv = f[mask]
        rv = r[mask]
        # rank 0..n-1
        order = torch.argsort(fv)
        gsize = max(n // group_num, 1)
        bottom = order[:gsize]
        top = order[-gsize:]
        long_ret = rv[top].mean()
        short_ret = rv[bottom].mean()
        hedge[i] = (long_ret - short_ret) / 2.0
        long[i] = long_ret
        short[i] = short_ret
    return hedge, long, short


def eval_expr_metrics(
    calc: FeaStockDataCalculator,
    expr: Expression,
    *,
    group_num: int = 50,
) -> Tuple[float, float, float, float, float]:
    """
    Returns ic, abs_hedgeret, longret, abs_ic, rank_ic.

    Note: original ``x * (2*sign(x)-1)`` is NOT |x| when x<0
    (factor becomes -3, so result is 3*|x|). Use built-in abs().
    """
    value = calc.evaluate_alpha(expr)  # (T, S) day-normalized
    target = calc.target
    ic_series = batch_pearsonr(value, target)
    ic = float(ic_series.nanmean().item())
    if not np.isfinite(ic):
        ic = 0.0

    rank_ic_series = batch_spearmanr(value, target)
    rank_ic = float(rank_ic_series.nanmean().item())
    if not np.isfinite(rank_ic):
        rank_ic = 0.0

    hedge_s, long_s, short_s = _cs_group_long_short(value, target, group_num)
    hedgeret_raw = float(hedge_s.nanmean().item()) if torch.isfinite(hedge_s).any() else 0.0
    if not np.isfinite(hedgeret_raw):
        hedgeret_raw = 0.0

    # Long leg in the IC-predicted direction (top if IC>0 else bottom).
    if ic < 0:
        longret = float(short_s.nanmean().item()) if torch.isfinite(short_s).any() else 0.0
    else:
        longret = float(long_s.nanmean().item()) if torch.isfinite(long_s).any() else 0.0
    if not np.isfinite(longret):
        longret = 0.0

    abs_ic = abs(ic)
    abs_hedgeret = abs(hedgeret_raw)
    return ic, abs_hedgeret, longret, abs_ic, rank_ic


def fit_evaluation(
    args,
    context: dict,
    individual,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Score:
        score = max(|IC|, |RankIC|) - length * parsimony
    style_location ignored → zeros.
    indicators = [score, abs_ic, abs_hedgeret, ic, longret, rank_ic]
    """
    style_dummy = np.zeros((5, 5), dtype=np.float64)
    try:
        expr = tree_to_expression(individual, context["feature_enum"])
        fac_exp = str(expr)
        length = calc_formula_length(fac_exp)
        if length < 2 or length > 15:
            return np.zeros(6, dtype=np.float64), style_dummy

        ic, abs_hedgeret, longret, abs_ic, rank_ic = eval_expr_metrics(
            context["calc"],
            expr,
            group_num=int(args.group_num),
        )
        score = max(abs_ic, abs(rank_ic)) - length * float(args.parsimony_coef)
        # stash for export
        individual._gp_expr = expr
        individual._gp_expr_str = fac_exp
        return (
            np.array(
                [score, abs_ic, abs_hedgeret, ic, longret, rank_ic],
                dtype=np.float64,
            ),
            style_dummy,
        )
    except Exception as exc:
        # Keep search alive; surface first failures lightly
        if not getattr(fit_evaluation, "_err_once", False):
            fit_evaluation._err_once = True  # type: ignore[attr-defined]
            print(f"[fit_evaluation] example failure: {type(exc).__name__}: {exc}")
        return np.zeros(6, dtype=np.float64), style_dummy
