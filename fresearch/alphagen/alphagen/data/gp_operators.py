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
    _rolling_finite_mask,
    _rolling_mean_skip_nan,
    _rolling_std_skip_nan,
)
from alphagen.utils.maybe import Maybe, none, some
from alphagen.data.lowfreq_operators import TsMeanMin, FipMom, Coskew, ResidualMom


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


class NanMean(RollingOperator):
    """Mean of every finite observation. NaN only when the window has none.

    ``Mean`` returns NaN once missing values exceed half the window. Huatai
    turnover averages the remaining tradable days, so this operator keeps
    going as long as one finite point remains.
    """

    def _apply(self, operand: Tensor) -> Tensor:
        valid = torch.isfinite(operand)
        count = valid.sum(dim=-1)
        filled = torch.where(valid, operand, torch.zeros_like(operand))
        mean = filled.sum(dim=-1) / count.clamp(min=1).to(dtype=operand.dtype)
        return torch.where(count > 0, mean, torch.full_like(mean, float("nan")))


class TsExpTurnWmean(PairRollingOperator):
    """Turnover-weighted average of returns with Huatai exponential decay.

    Weight on a day is ``turn * exp(-age / (4 * N))``, where ``age`` is the
    trading-day distance from the window end (0 on the last day) and
    ``N = window / 21``. Non-finite turnover or return is left out. The result
    is a weighted average, so the level of turnover does not rescale it.
    """

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        window = lhs.shape[-1]
        months = window / 21.0
        age = torch.arange(
            window - 1, -1, -1, device=lhs.device, dtype=lhs.dtype
        )
        decay = torch.exp(-age / (4.0 * months))
        weight = rhs * decay
        valid = torch.isfinite(lhs) & torch.isfinite(weight) & (weight > 0)
        weight = torch.where(valid, weight, torch.zeros_like(weight))
        ret = torch.where(valid, lhs, torch.zeros_like(lhs))
        denom = weight.sum(dim=-1)
        numer = (weight * ret).sum(dim=-1)
        out = numer / denom.clamp(min=1e-12)
        return torch.where(denom > 0, out, torch.full_like(out, float("nan")))


class CorrSkip(PairRollingOperator):
    """Pearson correlation after dropping non-finite pairs.

    Needs at least half the window and at least 3 finite pairs. ``Corr``
    turns the whole window into NaN as soon as one pair is missing.
    """

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        valid = torch.isfinite(lhs) & torch.isfinite(rhs)
        count = valid.sum(dim=-1)
        filled_x = torch.where(valid, lhs, torch.zeros_like(lhs))
        filled_y = torch.where(valid, rhs, torch.zeros_like(rhs))
        denom = count.clamp(min=1).to(dtype=lhs.dtype)
        mean_x = filled_x.sum(dim=-1) / denom
        mean_y = filled_y.sum(dim=-1) / denom
        dx = torch.where(valid, lhs - mean_x.unsqueeze(-1), torch.zeros_like(lhs))
        dy = torch.where(valid, rhs - mean_y.unsqueeze(-1), torch.zeros_like(rhs))
        cov = (dx * dy).sum(dim=-1)
        var_x = (dx * dx).sum(dim=-1)
        var_y = (dy * dy).sum(dim=-1)
        corr = cov / torch.sqrt((var_x * var_y).clamp(min=0))
        min_count = max(3, (lhs.shape[-1] + 1) // 2)
        ok = (count >= min_count) & (var_x > 0) & (var_y > 0)
        return torch.where(ok, corr, torch.full_like(corr, float("nan")))


class SumLowAmp(PairRollingOperator):
    """Sum returns on the lower-amplitude half of the valid days.

    A day counts only when both series are finite. The result is NaN unless
    the window has more than ``min_valid`` such days. Those days are ordered
    by amplitude ascending; the low half is ``valid_count // 2`` days. Ties
    follow ``argsort``. Invalid days sort after every finite amplitude.
    """

    min_valid = 100

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        valid = torch.isfinite(lhs) & torch.isfinite(rhs)
        count = valid.sum(dim=-1)
        amplitude = torch.where(valid, rhs, torch.full_like(rhs, float("inf")))
        order = amplitude.argsort(dim=-1)
        sorted_ret = torch.gather(lhs, -1, order)
        half = count // 2
        positions = torch.arange(lhs.shape[-1], device=lhs.device)
        take = positions < half.unsqueeze(-1)
        picked = torch.where(take, sorted_ret, torch.zeros_like(sorted_ret))
        picked = torch.nan_to_num(picked, nan=0.0)
        total = picked.sum(dim=-1)
        ok = count > self.min_valid
        return torch.where(ok, total, torch.full_like(total, float("nan")))


def _nan_like(values: Tensor) -> Tensor:
    return torch.full_like(values, float("nan"))


def _cs_mean(values: Tensor) -> Tensor:
    """Mean across stocks (dim 1), skipping non-finite values."""
    valid = torch.isfinite(values)
    count = valid.sum(dim=1, keepdim=True)
    filled = torch.where(valid, values, torch.zeros_like(values))
    mean = filled.sum(dim=1, keepdim=True) / count.clamp(min=1).to(dtype=values.dtype)
    return torch.where(count > 0, mean, _nan_like(mean))


def _cs_median(values: Tensor) -> Tensor:
    """Median across stocks. An even count averages the two central values."""
    valid = torch.isfinite(values)
    count = valid.sum(dim=1)
    filled = torch.where(valid, values, torch.full_like(values, float("inf")))
    ordered = filled.sort(dim=1).values
    size = values.shape[1]
    lower_i = ((count - 1).clamp(min=0) // 2).clamp(max=max(size - 1, 0))
    upper_i = (count // 2).clamp(min=0, max=max(size - 1, 0))
    lower = ordered.gather(1, lower_i.unsqueeze(1))
    upper = ordered.gather(1, upper_i.unsqueeze(1))
    median = (lower + upper) / 2
    return torch.where(count.unsqueeze(1) > 0, median, _nan_like(median))


def _price_ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
    ok = torch.isfinite(numerator) & torch.isfinite(denominator) & (denominator > 0)
    ratio = torch.where(ok, numerator / denominator - 1.0, torch.zeros_like(numerator))
    return torch.where(ok, ratio, _nan_like(numerator))


def _vol_flip(series: Tensor) -> Tensor:
    """Flip a window mean when its std is below the cross-sectional mean."""
    mean = _rolling_mean_skip_nan(series)
    std = _rolling_std_skip_nan(series)
    center = _cs_mean(std)
    coin = torch.isfinite(std) & torch.isfinite(center) & (std < center)
    flipped = torch.where(coin, -mean, mean)
    ok = torch.isfinite(mean) & torch.isfinite(std) & torch.isfinite(center)
    return torch.where(ok, flipped, _nan_like(mean))


def _turn_flip(series: Tensor, delta: Tensor) -> Tensor:
    """Flip each day whose turnover change is below the cross-sectional mean."""
    center = _cs_mean(delta)
    coin = torch.isfinite(delta) & torch.isfinite(center) & (delta < center)
    flipped = torch.where(coin, -series, series)
    valid = torch.isfinite(series) & torch.isfinite(delta) & torch.isfinite(center)
    flipped = torch.where(valid, flipped, _nan_like(series))
    return _rolling_mean_skip_nan(flipped)


def _pair_mean(left: Tensor, right: Tensor) -> Tensor:
    ok = torch.isfinite(left) & torch.isfinite(right)
    return torch.where(ok, 0.5 * (left + right), _nan_like(left))


def team_coin_window(open_: Tensor, close: Tensor, turn: Tensor) -> Tensor:
    """Team-coin factor on panels shaped (days, stocks, lookback).

    ``lookback`` is the 21-day return window plus two extra days, so the first
    overnight observation can see the turnover change from two days earlier.
    """
    window = open_.shape[-1] - 2
    if window < 2:
        raise ValueError("team_coin_window needs at least 4 aligned days")
    ret_cc = _price_ratio(close[..., 1:], close[..., :-1])[..., -window:]
    ret_oc = _price_ratio(close[..., -window:], open_[..., -window:])
    ret_co = _price_ratio(open_[..., -window:], close[..., -window - 1 : -1])
    delta = turn[..., 1:] - turn[..., :-1]
    delta_now = delta[..., -window:]
    delta_prev = delta[..., -window - 1 : -1]
    overnight = (ret_co - _cs_mean(ret_co)).abs()
    overnight = torch.where(
        torch.isfinite(ret_co) & torch.isfinite(_cs_mean(ret_co)),
        overnight,
        _nan_like(overnight),
    )
    turn_distance = (delta_prev - _cs_mean(delta_prev)).abs()
    turn_distance = torch.where(
        torch.isfinite(delta_prev) & torch.isfinite(_cs_mean(delta_prev)),
        turn_distance,
        _nan_like(turn_distance),
    )
    interday = _pair_mean(_vol_flip(ret_cc), _turn_flip(ret_cc, delta_now))
    intraday = _pair_mean(_vol_flip(ret_oc), _turn_flip(ret_oc, delta_now))
    overnight_fix = _pair_mean(_vol_flip(overnight), _turn_flip(overnight, turn_distance))
    parts = (interday + intraday + overnight_fix) / 3.0
    ok = torch.isfinite(interday) & torch.isfinite(intraday) & torch.isfinite(overnight_fix)
    return torch.where(ok, parts, _nan_like(parts))


def cgo_window(vwap: Tensor, close: Tensor, turn: Tensor) -> Tensor:
    """Capital-gains overhang. The last day of each window is today and is unused.

    History is the preceding days. Turnover above 0.99 is capped. A missing
    turnover day adds no weight and does not decay older weights. The result
    is empty when fewer than half of those history days have a price and a
    turnover.
    """
    price = vwap[..., :-1].double()
    traded = turn[..., :-1].double()
    yesterday = close[..., -2].double()
    history = price.shape[-1]
    capped = torch.where(torch.isfinite(traded), traded.clamp(max=0.99), _nan_like(traded))
    retained = torch.where(torch.isfinite(capped), 1.0 - capped, torch.ones_like(capped))
    survival = torch.ones_like(retained)
    if history > 1:
        flipped = retained.flip(-1).cumprod(-1).flip(-1)
        survival[..., :-1] = flipped[..., 1:]
    usable = torch.isfinite(capped) & (capped > 0) & torch.isfinite(price) & (price > 0)
    weight = torch.where(usable, capped * survival, torch.zeros_like(capped))
    counted = torch.isfinite(capped) & torch.isfinite(price) & (price > 0)
    count = counted.sum(dim=-1)
    denom = weight.sum(dim=-1)
    reference = (weight * torch.where(usable, price, torch.zeros_like(price))).sum(dim=-1)
    reference = reference / denom.clamp(min=1e-18)
    cgo = (yesterday - reference) / reference
    ok = (
        (count * 2 >= history)
        & (denom > 0)
        & torch.isfinite(yesterday)
        & (yesterday > 0)
        & torch.isfinite(reference)
        & (reference > 0)
    )
    out = torch.where(ok, cgo, _nan_like(cgo))
    return out.to(dtype=vwap.dtype)


def str_window(returns: Tensor) -> Tensor:
    """Salience-theory return. Weights use θ=0.1 and δ=0.7.

    The market return is the cross-sectional median. Tied salience shares one
    competition rank. Covariance is the sample covariance over finite days,
    and the window is empty when missing days exceed half of it.
    """
    center = _cs_median(returns)
    gap = (returns - center).abs()
    sigma = gap / (returns.abs() + center.abs() + 0.1)
    finite = torch.isfinite(returns) & torch.isfinite(center) & torch.isfinite(sigma)
    sigma = torch.where(finite, sigma, torch.full_like(sigma, -float("inf")))
    order = sigma.argsort(dim=-1, descending=True)
    ordered = sigma.gather(-1, order)
    width = returns.shape[-1]
    positions = torch.arange(1, width + 1, device=returns.device)
    rank = positions.view(*([1] * (returns.ndim - 1)), width).expand_as(ordered).clone()
    for index in range(1, width):
        same = ordered[..., index] >= ordered[..., index - 1]
        rank[..., index] = torch.where(same, rank[..., index - 1], rank[..., index])
    salience_rank = torch.empty_like(rank)
    salience_rank.scatter_(-1, order, rank)
    exponent = (salience_rank - 1).to(dtype=returns.dtype)
    raw = torch.pow(returns.new_tensor(0.7), exponent)
    weight = torch.where(finite, raw, torch.zeros_like(raw))
    weight = weight / weight.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    valid, count, sparse_ok = _str_finite_mask(finite)
    denom = count.clamp(min=1).to(dtype=returns.dtype)
    mean_w = (weight * valid).sum(dim=-1) / denom
    mean_r = (torch.where(valid, returns, torch.zeros_like(returns))).sum(dim=-1) / denom
    dw = torch.where(valid, weight - mean_w.unsqueeze(-1), torch.zeros_like(weight))
    dr = torch.where(valid, returns - mean_r.unsqueeze(-1), torch.zeros_like(returns))
    cov = (dw * dr).sum(dim=-1) / (count - 1).clamp(min=1).to(dtype=returns.dtype)
    ok = sparse_ok & (count >= 2)
    return torch.where(ok, cov, _nan_like(cov))


def _str_finite_mask(finite: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    window = int(finite.shape[-1])
    count = finite.sum(dim=-1)
    missing = count.new_full(count.shape, window) - count
    sparse_ok = missing <= (window + 1) // 2
    return finite, count, sparse_ok


def ivol_window(returns: Tensor, cap: Tensor, book: Tensor, *, min_obs: int = 15) -> Tensor:
    """Std of residuals from a daily SZ-universe FF3 regression.

    MKT is the cap-weighted return. SMB and HML split the day's finite names
    at the median. A name with a missing cap or book stays out of the factors
    that day but can still be regressed. Fewer than ``min_obs`` finite days
    leaves the result empty.
    """
    returns64 = returns.double()
    cap64 = cap.double()
    book64 = book.double()
    tradable = (
        torch.isfinite(returns64)
        & torch.isfinite(cap64)
        & (cap64 > 0)
        & torch.isfinite(book64)
    )
    cap_w = torch.where(tradable, cap64, torch.zeros_like(cap64))
    weighted = torch.where(tradable, cap64 * returns64, torch.zeros_like(returns64))
    cap_sum = cap_w.sum(dim=1)
    market = weighted.sum(dim=1) / cap_sum.clamp(min=1e-18)
    market = torch.where(cap_sum > 0, market, _nan_like(market))
    cap_med = _cs_median(torch.where(tradable, cap64, _nan_like(cap64)))
    book_med = _cs_median(torch.where(tradable, book64, _nan_like(book64)))

    def _leg(mask: Tensor) -> Tensor:
        count = mask.sum(dim=1)
        total = torch.where(mask, returns64, torch.zeros_like(returns64)).sum(dim=1)
        out = total / count.clamp(min=1).to(dtype=returns64.dtype)
        return torch.where(count > 0, out, _nan_like(out))

    smb = _leg(tradable & (cap64 < cap_med)) - _leg(tradable & (cap64 > cap_med))
    hml = _leg(tradable & (book64 > book_med)) - _leg(tradable & (book64 < book_med))
    factors_ok = torch.isfinite(market) & torch.isfinite(smb) & torch.isfinite(hml)
    usable = torch.isfinite(returns64) & factors_ok.unsqueeze(1)
    ones = torch.ones_like(market)
    design = torch.stack([ones, market, smb, hml], dim=-1)
    mask = usable.to(dtype=returns64.dtype).unsqueeze(-1)
    masked_design = design.unsqueeze(1) * mask
    xtx = torch.einsum("lswa,lswb->lsab", masked_design, masked_design)
    xty = torch.einsum(
        "lswa,lsw->lsa",
        masked_design,
        torch.where(usable, returns64, torch.zeros_like(returns64)),
    )
    count = usable.sum(dim=-1)
    identified = count >= 2
    eye = torch.eye(4, device=xtx.device, dtype=xtx.dtype).expand_as(xtx)
    xtx = torch.where(identified.unsqueeze(-1).unsqueeze(-1), xtx, eye)
    xty = torch.where(identified.unsqueeze(-1), xty, torch.zeros_like(xty))
    beta = _solve_xtx(xtx, xty)
    fitted = torch.einsum("lwa,lsa->lsw", design, beta)
    resid = torch.where(usable, returns64 - fitted, torch.zeros_like(returns64))
    variance = (resid * resid).sum(dim=-1) / (count - 1).clamp(min=1).to(dtype=returns64.dtype)
    std = variance.sqrt()
    ok = identified & (count >= min_obs) & torch.isfinite(std)
    return torch.where(ok, std, _nan_like(std)).to(dtype=returns.dtype)


def _solve_xtx(xtx: Tensor, xty: Tensor) -> Tensor:
    pieces = []
    step = 32
    for start in range(0, xtx.shape[0], step):
        solution = torch.linalg.lstsq(
            xtx[start : start + step],
            xty[start : start + step].unsqueeze(-1),
        ).solution
        pieces.append(solution.squeeze(-1))
    return torch.cat(pieces, dim=0) if pieces else xty


class _WindowedOperator(Operator):
    """Expression plus a trailing window. ``_delta_time`` is the loaded history."""

    last_arg_is_delta_time = True

    def __init__(self, *operands: Expression, window: int, history: int) -> None:
        self._operands = operands
        self._window = window
        self._delta_time = history

    @classmethod
    def category_type(cls):
        return cls

    @classmethod
    def validate_parameters(cls, *args) -> Maybe[str]:
        return cls._check_arity(*args).or_else(
            lambda: cls._check_exprs_featured(list(args[:-1]))
        ).or_else(lambda: cls._check_delta_time(args[-1]))

    def _load(self, data, period: slice) -> list[Tensor]:
        start = period.start - self._delta_time + 1
        stop = period.stop
        loaded = []
        for operand in self._operands:
            values = operand.evaluate(data, slice(start, stop))
            loaded.append(values.unfold(0, self._delta_time, 1))
        return loaded

    @property
    def operands(self):
        return (*self._operands, DeltaTime(self._window))

    @property
    def is_featured(self):
        return any(operand.is_featured for operand in self._operands)


class ProdExUp(PairRollingOperator):
    """Product of 1+return on days that are not limit-up, minus 1.

    A day counts only when the return is finite and the flag is 0. The result
    is empty when those days are fewer than half the window.
    """

    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        include = torch.isfinite(lhs) & torch.isfinite(rhs) & (rhs == 0)
        growth = torch.where(include, 1.0 + lhs, torch.ones_like(lhs))
        product = growth.prod(dim=-1) - 1.0
        count = include.sum(dim=-1)
        ok = count * 2 >= lhs.shape[-1]
        return torch.where(ok, product, _nan_like(product))


class TeamCoin(_WindowedOperator):
    """Equal weight of the corrected interday, intraday and overnight reversals.

    The caller passes the 21-day window. Evaluation loads two extra days so
    overnight turnover distance can use t-2.
    """

    def __init__(self, open_, close, turn, delta_time: _DTimeOrInt) -> None:
        window = _into_delta_time(delta_time)._delta_time
        super().__init__(
            _into_expr(open_),
            _into_expr(close),
            _into_expr(turn),
            window=window,
            history=window + 2,
        )

    @classmethod
    def n_args(cls) -> int:
        return 4

    def evaluate(self, data, period: slice = slice(0, 1)) -> Tensor:
        open_, close, turn = self._load(data, period)
        return team_coin_window(open_, close, turn)


class Str(RollingOperator):
    """Covariance of salience weights and daily returns. See ``str_window``."""

    def _apply(self, operand: Tensor) -> Tensor:
        return str_window(operand)


class Cgo(_WindowedOperator):
    """100-day turnover-decay reference price. Today is loaded and then dropped."""

    def __init__(self, vwap, close, turn, delta_time: _DTimeOrInt) -> None:
        window = _into_delta_time(delta_time)._delta_time
        super().__init__(
            _into_expr(vwap),
            _into_expr(close),
            _into_expr(turn),
            window=window,
            history=window + 1,
        )

    @classmethod
    def n_args(cls) -> int:
        return 4

    def evaluate(self, data, period: slice = slice(0, 1)) -> Tensor:
        vwap, close, turn = self._load(data, period)
        return cgo_window(vwap, close, turn)


class Ivol(_WindowedOperator):
    """21-day residual volatility against cap-weighted MKT, SMB and HML."""

    def __init__(self, returns, cap, book, delta_time: _DTimeOrInt) -> None:
        window = _into_delta_time(delta_time)._delta_time
        super().__init__(
            _into_expr(returns),
            _into_expr(cap),
            _into_expr(book),
            window=window,
            history=window,
        )

    @classmethod
    def n_args(cls) -> int:
        return 4

    def evaluate(self, data, period: slice = slice(0, 1)) -> Tensor:
        returns, cap, book = self._load(data, period)
        return ivol_window(returns, cap, book)


def cs_norm_scores(values: Tensor) -> Tensor:
    """Cross-sectional rank mapped through the standard normal inverse.

    ``values`` is shaped (days, stocks). Non-finite stocks are left out of
    that day's ranking. The score is ``Φ^{-1}((rank + 0.5) / N)`` with
    ``rank`` starting at 0. Ties keep whatever order ``argsort`` produces.
    """
    finite = torch.isfinite(values)
    filled = torch.where(finite, values, torch.full_like(values, float("inf")))
    order = filled.argsort(dim=1)
    rank = torch.empty_like(order)
    positions = torch.arange(values.shape[1], device=values.device).expand_as(order)
    rank.scatter_(1, order, positions)
    count = finite.sum(dim=1, keepdim=True)
    percentile = (rank.to(dtype=values.dtype) + 0.5) / count.clamp(min=1).to(dtype=values.dtype)
    score = torch.special.ndtri(percentile.clamp(1e-6, 1.0 - 1e-6))
    ok = finite & (count > 0)
    return torch.where(ok, score, _nan_like(values))


def ideal_amp_window(
    close: Tensor,
    amplitude: Tensor,
    one_word: Tensor,
    *,
    ratio: float = 0.25,
    min_valid: int = 10,
) -> Tensor:
    """High-price amplitude mean minus low-price amplitude mean.

    Panels are (days, stocks, window). A day is valid when close and amplitude
    are finite and ``one_word`` is 0. The result is empty when valid days are
    fewer than ``min_valid``. Each tail keeps ``floor(valid * ratio)`` days.
    """
    valid = (
        torch.isfinite(close)
        & torch.isfinite(amplitude)
        & torch.isfinite(one_word)
        & (one_word == 0)
    )
    count = valid.sum(dim=-1)
    price = torch.where(valid, close, torch.full_like(close, -float("inf")))
    order = price.argsort(dim=-1, descending=True)
    sorted_amp = torch.gather(torch.nan_to_num(amplitude, nan=0.0), -1, order)
    percent = int(round(ratio * 100))
    tail = (count * percent) // 100
    positions = torch.arange(close.shape[-1], device=close.device)
    take_high = positions < tail.unsqueeze(-1)
    take_low = (positions >= (count - tail).unsqueeze(-1)) & (positions < count.unsqueeze(-1))
    denom = tail.clamp(min=1).to(dtype=close.dtype)
    high_mean = torch.where(take_high, sorted_amp, torch.zeros_like(sorted_amp)).sum(dim=-1) / denom
    low_mean = torch.where(take_low, sorted_amp, torch.zeros_like(sorted_amp)).sum(dim=-1) / denom
    ok = (count >= min_valid) & (tail >= 1)
    return torch.where(ok, high_mean - low_mean, _nan_like(high_mean))


def ts_slope_window(operand: Tensor) -> Tensor:
    """OLS slope of finite points on their positions in the window.

    Position 0 is the oldest day. Missing days stay at their own position
    and are left out of the fit. Empty when finite days are fewer than 2 or
    missing days exceed half the window, matching ``Std``.
    """
    window = int(operand.shape[-1])
    valid, count, sparse_ok = _rolling_finite_mask(operand)
    time = torch.arange(window, device=operand.device, dtype=operand.dtype)
    time = time.view(*([1] * (operand.ndim - 1)), window)
    filled_t = torch.where(valid, time, torch.zeros_like(operand))
    filled_y = torch.where(valid, operand, torch.zeros_like(operand))
    denom = count.clamp(min=1).to(dtype=operand.dtype)
    mean_t = filled_t.sum(dim=-1) / denom
    mean_y = filled_y.sum(dim=-1) / denom
    dt = torch.where(valid, time - mean_t.unsqueeze(-1), torch.zeros_like(operand))
    dy = torch.where(valid, operand - mean_y.unsqueeze(-1), torch.zeros_like(operand))
    var_t = (dt * dt).sum(dim=-1)
    cov = (dt * dy).sum(dim=-1)
    slope = cov / var_t.clamp(min=1e-12)
    ok = sparse_ok & (count >= 2) & (var_t > 1e-12)
    return torch.where(ok, slope, _nan_like(slope))


class CsNorm(UnaryOperator):
    """Daily cross-sectional normal score of one series. See ``cs_norm_scores``."""

    def _apply(self, operand: Tensor) -> Tensor:
        return cs_norm_scores(operand)


class IdealAmp(_WindowedOperator):
    """20-day ideal amplitude. ``one_word`` is 1 on a one-word limit day."""

    def __init__(self, close, amplitude, one_word, delta_time: _DTimeOrInt) -> None:
        window = _into_delta_time(delta_time)._delta_time
        super().__init__(
            _into_expr(close),
            _into_expr(amplitude),
            _into_expr(one_word),
            window=window,
            history=window,
        )

    @classmethod
    def n_args(cls) -> int:
        return 4

    def evaluate(self, data, period: slice = slice(0, 1)) -> Tensor:
        close, amplitude, one_word = self._load(data, period)
        return ideal_amp_window(close, amplitude, one_word)


class TsSlope(RollingOperator):
    """Slope of a series on time. See ``ts_slope_window``."""

    def _apply(self, operand: Tensor) -> Tensor:
        return ts_slope_window(operand)


class Utd(RollingOperator):
    """Std of a series divided by its mean. Empty unless the mean is positive."""

    def _apply(self, operand: Tensor) -> Tensor:
        std = _rolling_std_skip_nan(operand)
        mean = _rolling_mean_skip_nan(operand)
        ok = torch.isfinite(std) & torch.isfinite(mean) & (mean > 0)
        return torch.where(ok, std / mean, _nan_like(std))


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
    NanMean, TsExpTurnWmean, CorrSkip, SumLowAmp,
    ProdExUp, TeamCoin, Str, Cgo, Ivol, Utd,
    CsNorm, IdealAmp, TsSlope,
    TsMeanMin, FipMom, Coskew, ResidualMom,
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
