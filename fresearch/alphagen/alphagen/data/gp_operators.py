"""Extra operators for GplearnFramework (ts_*/cs_*) + parser aliases.

These extend AlphaGen Expression so GP formulas can be evaluated by
FeaStockData / factor_filter / prepare_factor_features.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Type, Union

import torch
from torch import Tensor

from alphagen.data.expression import (
    Abs,
    Add,
    Constant,
    Corr,
    Cov,
    CSRank,
    Delta,
    DeltaTime,
    Div,
    Expression,
    Greater,
    Kurt,
    Less,
    Log,
    Max,
    Mean,
    Min,
    Mul,
    Operator,
    PairRollingOperator,
    Pow,
    Ref,
    RollingOperator,
    Sign,
    Skew,
    Std,
    Sub,
    Sum,
    UnaryOperator,
    BinaryOperator,
    WMA,
    Operators as BaseOperators,
    _ExprOrFloat,
    _DTimeOrInt,
    _into_expr,
    _into_delta_time,
)
from alphagen.utils.maybe import Maybe, none, some


# ---------------------------------------------------------------------------
# Unary extras
# ---------------------------------------------------------------------------

class Neg(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return -operand


class Inv(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return 1.0 / operand


class Sqrt(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return operand.clamp(min=0.0).sqrt()


class Sigmoid(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return torch.sigmoid(operand)


class GreaterThan(BinaryOperator):
    """Elementwise strict greater-than mask represented as 0/1."""

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return (lhs > rhs).to(dtype=lhs.dtype)


class LessThan(BinaryOperator):
    """Elementwise strict less-than mask represented as 0/1."""

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return (lhs < rhs).to(dtype=lhs.dtype)


class GreaterEqual(BinaryOperator):
    """Elementwise greater-than-or-equal mask represented as 0/1."""

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return (lhs >= rhs).to(dtype=lhs.dtype)


class EqualTo(BinaryOperator):
    """Elementwise equality mask represented as 0/1."""

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return (lhs == rhs).to(dtype=lhs.dtype)


class IfThenElse(Operator):
    """Elementwise conditional expression: IfThenElse(condition, yes, no)."""

    def __init__(
        self,
        condition: _ExprOrFloat,
        yes: _ExprOrFloat,
        no: _ExprOrFloat,
    ) -> None:
        self._condition = _into_expr(condition)
        self._yes = _into_expr(yes)
        self._no = _into_expr(no)

    @classmethod
    def n_args(cls) -> int:
        return 3

    @classmethod
    def category_type(cls):
        return IfThenElse

    @classmethod
    def validate_parameters(cls, *args) -> Maybe[str]:
        return cls._check_arity(*args).or_else(
            lambda: cls._check_exprs_featured(list(args))
        )

    def evaluate(self, data, period=slice(0, 1)) -> Tensor:
        condition = self._condition.evaluate(data, period)
        yes = self._yes.evaluate(data, period)
        no = self._no.evaluate(data, period)
        return torch.where(condition > 0, yes, no)

    @property
    def operands(self) -> Tuple[Expression, Expression, Expression]:
        return self._condition, self._yes, self._no

    @property
    def is_featured(self):
        return any(operand.is_featured for operand in self.operands)


# ---------------------------------------------------------------------------
# Rolling extras (expr, delta_time)
# ---------------------------------------------------------------------------

class TsProduct(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return operand.nan_to_num(nan=1.0).prod(dim=-1)


class TsDemean(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return operand[..., -1] - operand.nanmean(dim=-1)


class TsZscore(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        mu = operand.nanmean(dim=-1)
        sigma = operand.std(dim=-1).clamp(min=1e-8)
        return (operand[..., -1] - mu) / sigma


class TsArgmax(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return operand.nan_to_num(-1e30).argmax(dim=-1).float()


class TsArgmin(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return operand.nan_to_num(1e30).argmin(dim=-1).float()


class TsReturn(RollingOperator):
    """x_t / x_{t-dt} - 1 (uses endpoints of the window)."""

    def _apply(self, operand: Tensor) -> Tensor:
        first = operand[..., 0]
        last = operand[..., -1]
        return last / first.clamp(min=1e-12) - 1.0


class TsMeanReturn(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        # mean of 1-step returns inside the window
        prev = operand[..., :-1]
        nxt = operand[..., 1:]
        rets = nxt / prev.clamp(min=1e-12) - 1.0
        return rets.nanmean(dim=-1)


class TsDecayLinear(RollingOperator):
    """Linear decay weights (oldest→newest), same spirit as original ts_decay_linear."""

    def _apply(self, operand: Tensor) -> Tensor:
        n = operand.shape[-1]
        weights = torch.arange(1, n + 1, dtype=operand.dtype, device=operand.device)
        weights = weights / weights.sum()
        return (weights * operand.nan_to_num(0.0)).sum(dim=-1)


class TsDiffAbsSum(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        return operand.diff(dim=-1).abs().nansum(dim=-1)


class TsRank(RollingOperator):
    """Percentile rank of the last value within the rolling window."""

    def _apply(self, operand: Tensor) -> Tensor:
        n = operand.shape[-1]
        last = operand[..., -1]
        # broadcast compare
        left = (operand < last.unsqueeze(-1)).float().sum(dim=-1)
        return left / float(n)


# ---------------------------------------------------------------------------
# Quantile rolling: (expr, quantile_const, delta_time)
# ---------------------------------------------------------------------------

class QuantileRollingOperator(Operator):
    # Hint for ExpressionParser: coerce last Constant → DeltaTime
    last_arg_is_delta_time = True

    def __init__(
        self,
        operand: _ExprOrFloat,
        quantile: Union[float, Constant],
        delta_time: _DTimeOrInt,
    ) -> None:
        self._operand = _into_expr(operand)
        if isinstance(quantile, Constant):
            self._quantile = float(quantile.value)
        else:
            self._quantile = float(quantile)
        self._delta_time = _into_delta_time(delta_time)._delta_time

    @classmethod
    def n_args(cls) -> int:
        return 3

    @classmethod
    def category_type(cls):
        return QuantileRollingOperator

    @classmethod
    def validate_parameters(cls, *args) -> Maybe[str]:
        err = cls._check_arity(*args)
        if err.is_some:
            return err
        err = cls._check_exprs_featured([args[0]])
        if err.is_some:
            return err
        q = args[1]
        if not isinstance(q, (Constant, float, int)):
            return some(f"{cls.__name__} expects a Constant quantile, got {q}")
        return cls._check_delta_time(args[2])

    def evaluate(self, data, period: slice = slice(0, 1)) -> Tensor:
        start = period.start - self._delta_time + 1
        stop = period.stop
        values = self._operand.evaluate(data, slice(start, stop))
        values = values.unfold(0, self._delta_time, 1)
        return self._apply(values)

    def _apply(self, operand: Tensor) -> Tensor:
        q = min(max(self._quantile, 0.0), 1.0)
        # nanquantile over window dim
        flat = operand.reshape(-1, operand.shape[-1])
        try:
            out = torch.nanquantile(flat, q, dim=-1)
        except RuntimeError:
            out = flat.nanmean(dim=-1)
        return out.reshape(operand.shape[0], operand.shape[1])

    @property
    def operands(self):
        return self._operand, Constant(self._quantile), DeltaTime(self._delta_time)

    @property
    def is_featured(self):
        return self._operand.is_featured

    def __str__(self) -> str:
        return (
            f"{type(self).__name__}({self._operand},"
            f"{self._quantile},{DeltaTime(self._delta_time)})"
        )


class TsQuantile(QuantileRollingOperator):
    pass


class TsQua(QuantileRollingOperator):
    """Alias of TsQuantile (legacy name ts_qua)."""

    pass


# ---------------------------------------------------------------------------
# Pair rolling extras
# ---------------------------------------------------------------------------

def _pearson_last_dim(lhs: Tensor, rhs: Tensor) -> Tensor:
    clhs = lhs - lhs.nanmean(dim=-1, keepdim=True)
    crhs = rhs - rhs.nanmean(dim=-1, keepdim=True)
    ncov = (clhs * crhs).nansum(dim=-1)
    nlvar = (clhs ** 2).nansum(dim=-1)
    nrvar = (crhs ** 2).nansum(dim=-1)
    stdmul = (nlvar * nrvar).sqrt()
    stdmul[(nlvar < 1e-6) | (nrvar < 1e-6)] = 1
    return ncov / stdmul


def _rank_last_dim(x: Tensor) -> Tensor:
    return x.argsort(dim=-1).argsort(dim=-1).float()


def _reg_beta(lhs: Tensor, rhs: Tensor) -> Tensor:
    x = rhs - rhs.nanmean(dim=-1, keepdim=True)
    y = lhs - lhs.nanmean(dim=-1, keepdim=True)
    cov = (x * y).nansum(dim=-1)
    var = (x * x).nansum(dim=-1).clamp(min=1e-8)
    return cov / var


class TsRankCorr(PairRollingOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return _pearson_last_dim(_rank_last_dim(lhs), _rank_last_dim(rhs))


class TsRegBeta(PairRollingOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return _reg_beta(lhs, rhs)


class TsRegRes(PairRollingOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        beta = _reg_beta(lhs, rhs)
        return (lhs[..., -1] - lhs.nanmean(dim=-1)) - beta * (
            rhs[..., -1] - rhs.nanmean(dim=-1)
        )


class TsRankRegBeta(PairRollingOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return _reg_beta(_rank_last_dim(lhs), _rank_last_dim(rhs))


class TsRankRegRes(PairRollingOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        rl, rr = _rank_last_dim(lhs), _rank_last_dim(rhs)
        beta = _reg_beta(rl, rr)
        return (rl[..., -1] - rl.nanmean(dim=-1)) - beta * (
            rr[..., -1] - rr.nanmean(dim=-1)
        )


# ---------------------------------------------------------------------------
# Cross-section extras
# ---------------------------------------------------------------------------

class CSNeutralize(BinaryOperator):
    """Cross-sectional OLS residual of ``lhs`` regressed on ``[1, rhs]`` per day.

    For each trading day (dim 0), fit ``y = a + b*x`` across the stock axis
    (dim 1) using only stocks where both ``y`` and ``x`` are finite, then return
    the residual ``y - (a + b*x)``. This strips the ``x`` exposure (e.g. size
    when ``x = Log(f_mkt_cap)``) while leaving factor values in their own units.

    NaN policy (mirrors the cross-sectional spirit of ``CSRank``):
      - entries where ``y`` or ``x`` is non-finite → NaN;
      - days with fewer than 2 valid stocks, or no cross-sectional variation in
        ``x`` (``x`` constant), → NaN (the slope is unidentified).
    """

    _EPS = 1e-12

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        y, x = lhs, rhs
        valid = torch.isfinite(y) & torch.isfinite(x)               # (L, S)
        n = valid.sum(dim=1, keepdim=True)                          # (L, 1)
        denom = n.clamp(min=1).to(dtype=y.dtype)
        yf = torch.where(valid, y, torch.zeros_like(y))
        xf = torch.where(valid, x, torch.zeros_like(x))
        ybar = yf.sum(dim=1, keepdim=True) / denom                  # (L, 1)
        xbar = xf.sum(dim=1, keepdim=True) / denom
        yc = torch.where(valid, y - ybar, torch.zeros_like(y))
        xc = torch.where(valid, x - xbar, torch.zeros_like(x))
        sxx = (xc * xc).sum(dim=1, keepdim=True)                    # (L, 1)
        sxy = (xc * yc).sum(dim=1, keepdim=True)
        beta = sxy / sxx.clamp(min=self._EPS)                       # (L, 1)
        resid = yc - beta * xc                                      # (L, S)
        ok = valid & (n >= 2) & (sxx > self._EPS)                   # broadcast → (L, S)
        return torch.where(ok, resid, torch.full_like(y, float("nan")))


# ---------------------------------------------------------------------------
# Registry: operators + aliases for ExpressionParser
# ---------------------------------------------------------------------------

GP_EXTRA_OPERATORS: List[Type[Operator]] = [
    Neg, Inv, Sqrt, Sigmoid,
    GreaterThan, LessThan, GreaterEqual, EqualTo, IfThenElse,
    TsProduct, TsDemean, TsZscore, TsArgmax, TsArgmin,
    TsReturn, TsMeanReturn, TsDecayLinear, TsDiffAbsSum, TsRank,
    TsQuantile, TsQua,
    TsRankCorr, TsRegBeta, TsRegRes, TsRankRegBeta, TsRankRegRes,
]

# Full set used by GP mining + downstream parse of GP formulas
GP_OPERATORS: List[Type[Operator]] = list(dict.fromkeys(BaseOperators + GP_EXTRA_OPERATORS))

# DEAP / legacy name → Expression class(es). Multiple classes: parser tries until valid.
GP_OP_ALIASES: Dict[str, List[Type[Operator]]] = {
    # unary / binary (legacy lowercase)
    "add": [Add],
    "sub": [Sub],
    "mul": [Mul],
    "div": [Div],
    "Abs": [Abs],
    "neg": [Neg],
    "sqrt": [Sqrt],
    "log": [Log],
    "pow": [Pow],
    "inv": [Inv],
    "sigmoid": [Sigmoid],
    "sign": [Sign],
    "GT": [GreaterThan],
    "LT": [LessThan],
    "GE": [GreaterEqual],
    "EQ": [EqualTo],
    "If": [IfThenElse],
    "Rank_cs": [CSRank],
    "Greatest": [Greater],
    "Least": [Less],
    "TsMax": [Max],
    "TsMin": [Min],
    # elementwise max/min (DEAP Max/Min are binary); rolling Max/Min kept as Max/Min
    "Max": [Greater, Max],
    "Min": [Less, Min],
    # rolling
    "ts_delay": [Ref],
    "ts_delta": [Delta],
    "ts_mean": [Mean],
    "ts_sum": [Sum],
    "ts_stddev": [Std],
    "ts_max": [Max],
    "ts_min": [Min],
    "ts_corr": [Corr],
    "ts_cov": [Cov],
    "ts_wma": [WMA],
    "ts_skew": [Skew],
    "ts_kurt": [Kurt],
    "ts_rank": [TsRank],
    "ts_product": [TsProduct],
    "ts_demean": [TsDemean],
    "ts_zscore": [TsZscore],
    "ts_argmax": [TsArgmax],
    "ts_argmin": [TsArgmin],
    "ts_return": [TsReturn],
    "ts_mean_return": [TsMeanReturn],
    "ts_decay_linear": [TsDecayLinear],
    "ts_diff_abs_sum": [TsDiffAbsSum],
    "ts_quantile": [TsQuantile],
    "ts_qua": [TsQua],
    "ts_rankcorr": [TsRankCorr],
    "ts_regbeta": [TsRegBeta],
    "ts_regres": [TsRegRes],
    "ts_rankregbeta": [TsRankRegBeta],
    "ts_rankregres": [TsRankRegRes],
    # cross-section
    "cs_rank": [CSRank],
    "CSNeutralize": [CSNeutralize],
    "cs_neutralize": [CSNeutralize],
}

# DEAP primitive name → Expression constructor class (first choice for tree→AST)
DEAP_TO_EXPR: Dict[str, Type[Operator]] = {
    k: v[0] for k, v in GP_OP_ALIASES.items()
}


def make_gp_parser(feature_enum=None, **kwargs):
    """ExpressionParser that understands AlphaGen + ts_*/cs_* aliases."""
    from alphagen.data.parser import ExpressionParser
    from alphagen.data.expression import Greater, Less, Sub

    # Merge LLM / legacy aliases used by factor_filter with GP names.
    mapping = {k: list(v) for k, v in GP_OP_ALIASES.items()}
    mapping.setdefault("Delta", []).append(Sub)
    mapping["Max"] = [Greater, Max]
    mapping["Min"] = [Less, Min]

    ignore_case = kwargs.pop("ignore_case", True)
    non_positive = kwargs.pop("non_positive_time_deltas_allowed", False)
    return ExpressionParser(
        GP_OPERATORS,
        ignore_case=ignore_case,
        non_positive_time_deltas_allowed=non_positive,
        feature_enum=feature_enum,
        additional_operator_mapping=mapping,
        time_deltas_need_suffix=False,
        **kwargs,
    )
