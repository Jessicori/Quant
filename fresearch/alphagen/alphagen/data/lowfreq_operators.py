"""Operators for the approved low-frequency price/volume candidates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from alphagen.data.expression import Constant, Operator, _into_expr
from alphagen.utils.maybe import none, some


def _integer(value, *, allow_zero=False):
    value = value.value if isinstance(value, Constant) else value
    if not isinstance(value, (int, float)) or not float(value).is_integer():
        raise ValueError("window parameters must be integer constants")
    value = int(value)
    if value < (0 if allow_zero else 1):
        raise ValueError("window parameters are out of range")
    return value


class _ParameterOperator(Operator):
    feature_arity = 0
    parameter_arity = 0

    def __init__(self, *args):
        self._features = tuple(_into_expr(a) for a in args[:self.feature_arity])
        self._parameters = tuple(_integer(a, allow_zero=True) for a in args[self.feature_arity:])
        self._check_parameters()

    @classmethod
    def n_args(cls):
        return cls.feature_arity + cls.parameter_arity

    @classmethod
    def category_type(cls):
        return cls

    @classmethod
    def validate_parameters(cls, *args):
        error = cls._check_arity(*args)
        if error.is_some:
            return error
        error = cls._check_exprs_featured(list(args[:cls.feature_arity]))
        if error.is_some:
            return error
        try:
            cls(*args)
        except (ValueError, TypeError) as exc:
            return some(str(exc))
        return none(str)

    @property
    def operands(self):
        return (*self._features, *(Constant(v) for v in self._parameters))

    @property
    def is_featured(self):
        return any(a.is_featured for a in self._features)

    def __str__(self):
        return f"{type(self).__name__}({','.join(str(a) for a in self.operands)})"

    def _load(self, data, period):
        return [a.evaluate(data, slice(period.start - self._history_days, period.stop))
                for a in self._features]


class TsMeanMin(_ParameterOperator):
    feature_arity, parameter_arity = 1, 2

    def _check_parameters(self):
        window, minimum = self._parameters
        if not 1 <= minimum <= window:
            raise ValueError("TsMeanMin requires 1 <= minimum <= window")
        self._history_days = window - 1

    def evaluate(self, data, period=slice(0, 1)):
        window, minimum = self._parameters
        values = self._load(data, period)[0].unfold(0, window, 1)
        valid = torch.isfinite(values)
        count = valid.sum(-1)
        total = torch.where(valid, values, 0).sum(-1)
        result = total / count.clamp(min=1)
        return torch.where(count >= minimum, result, torch.nan)


class FipMom(_ParameterOperator):
    feature_arity, parameter_arity = 3, 3

    def _check_parameters(self):
        year, skip, minimum = self._parameters
        if not 0 <= skip < year or not 1 <= minimum <= year - skip:
            raise ValueError("invalid FipMom formation/skip/minimum")
        self._history_days = year

    def evaluate(self, data, period=slice(0, 1)):
        year, skip, minimum = self._parameters
        loaded = [v.unfold(0, year + 1, 1) for v in self._load(data, period)]
        result = torch.full(loaded[0].shape[:2], torch.nan,
                            device=loaded[0].device, dtype=loaded[0].dtype)
        # Bound temporary rolling masks on full-universe, multi-year runs.
        for start in range(0, len(result), 32):
            close, ret, volume = [v[start:start + 32].double() for v in loaded]
            ret = ret[..., 1:year - skip + 1]
            volume = volume[..., 1:year - skip + 1]
            valid = torch.isfinite(ret) & torch.isfinite(volume) & (volume > 0)
            count = valid.sum(-1)
            balance = ((valid & (ret < 0)).sum(-1) - (valid & (ret > 0)).sum(-1)) / count.clamp(min=1)
            first, last = close[..., 0], close[..., year - skip]
            pret = last / first - 1
            value = -pret * pret.sign() * balance
            good = (count >= minimum) & torch.isfinite(first) & (first > 0)
            good &= torch.isfinite(last) & (last > 0) & torch.isfinite(value)
            result[start:start + 32] = torch.where(good, value, torch.nan).to(result.dtype)
        return result


class Coskew(_ParameterOperator):
    feature_arity, parameter_arity = 2, 2

    def _check_parameters(self):
        window, minimum = self._parameters
        if not 3 <= minimum <= window:
            raise ValueError("Coskew requires 3 <= minimum <= window")
        self._history_days = window - 1

    def evaluate(self, data, period=slice(0, 1)):
        window, minimum = self._parameters
        ret, lagged_cap = [v.double() for v in self._load(data, period)]
        eligible = torch.isfinite(ret) & torch.isfinite(lagged_cap) & (lagged_cap > 0)
        weights = torch.where(eligible, lagged_cap, 0)
        total = weights.sum(1)
        market = torch.where(total > 0,
                             (weights * torch.where(eligible, ret, 0)).sum(1) / total,
                             torch.nan)
        rolling_ret = ret.unfold(0, window, 1)
        rolling_market = market.unfold(0, window, 1)
        out = torch.full(rolling_ret.shape[:2], torch.nan, device=ret.device, dtype=ret.dtype)
        for start in range(0, len(out), 32):
            y = rolling_ret[start:start + 32]
            x = rolling_market[start:start + 32, None, :]
            valid = torch.isfinite(y) & torch.isfinite(x)
            count = valid.sum(-1)
            divisor = count.clamp(min=1)
            xbar = torch.where(valid, x, 0).sum(-1) / divisor
            ybar = torch.where(valid, y, 0).sum(-1) / divisor
            xm = torch.where(valid, x - xbar[..., None], 0)
            ym = torch.where(valid, y - ybar[..., None], 0)
            x2 = (xm * xm).sum(-1) / divisor
            beta = (xm * ym).sum(-1) / (xm * xm).sum(-1)
            residual = torch.where(valid, ym - beta[..., None] * xm, 0)
            e2 = (residual * residual).sum(-1) / divisor
            numerator = (residual * xm * xm).sum(-1) / divisor
            value = numerator / (e2.sqrt() * x2)
            scale = torch.where(valid, y * y, 0).sum(-1) / divisor
            numerical_zero = torch.finfo(ret.dtype).eps * scale
            good = (count >= minimum) & (x2 > 0) & (e2 > numerical_zero) & torch.isfinite(value)
            out[start:start + 32] = torch.where(good, value, torch.nan)
        return out.to(data.data.dtype)


def residual_momentum_daily(close, cap, bp, dates, calendar, window=36,
                            minimum=24, formation=11, skip=1):
    """Monthly OLS with fixed calendar positions, held until next month end."""
    dates = pd.DatetimeIndex(dates).normalize()
    calendar = pd.DatetimeIndex(calendar).normalize().sort_values().unique()
    periods = pd.period_range(dates[0].to_period('M'), dates[-1].to_period('M'), freq='M')
    calendar_ends = pd.Series(calendar, index=calendar.to_period('M')).groupby(level=0).max()
    date_positions = {d: i for i, d in enumerate(dates)}
    returns = np.full((len(periods), close.shape[1]), np.nan)
    factors = np.full((len(periods), 3), np.nan)
    end_dates = []
    for row, month in enumerate(periods):
        end = calendar_ends.get(month)
        end_dates.append(end if end is not None else pd.NaT)
        previous = calendar_ends.get(month - 1)
        if end is None or previous is None or end > dates[-1]:
            continue
        a, b = date_positions.get(previous), date_positions.get(end)
        if a is None or b is None:
            continue
        good_price = np.isfinite(close[a]) & (close[a] > 0) & np.isfinite(close[b]) & (close[b] > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            returns[row] = np.where(good_price, close[b] / close[a] - 1, np.nan)
        valid = np.isfinite(returns[row]) & np.isfinite(cap[a]) & (cap[a] > 0)
        if not valid.any():
            continue
        factors[row, 0] = np.average(returns[row, valid], weights=cap[a, valid])

        def difference(values, eligible, high_first):
            if not eligible.any():
                return np.nan
            median = np.median(values[eligible])
            low, high = eligible & (values < median), eligible & (values > median)
            if not low.any() or not high.any():
                return np.nan
            delta = returns[row, high].mean() - returns[row, low].mean()
            return delta if high_first else -delta

        factors[row, 1] = difference(cap[a], valid, False)
        factors[row, 2] = difference(bp[a], valid & np.isfinite(bp[a]), True)
    signals = np.full_like(returns, np.nan)
    for row in range(len(periods)):
        start = max(0, row - window + 1)
        if row - skip - formation + 1 < start:
            continue
        design = np.column_stack([np.ones(row - start + 1), factors[start:row + 1]])
        factor_ok = np.isfinite(design).all(1)
        for stock in range(close.shape[1]):
            y = returns[start:row + 1, stock]
            valid = factor_ok & np.isfinite(y)
            if valid.sum() < minimum:
                continue
            beta, _, rank, _ = np.linalg.lstsq(design[valid], y[valid], rcond=None)
            if rank != 4:
                continue
            residual = y - design @ beta
            last = row - skip - start + 1
            selected = residual[last - formation:last]
            if len(selected) != formation or not np.isfinite(selected).all():
                continue
            std = selected.std(ddof=1)
            if std * std <= np.finfo(float).eps * np.mean(y[valid] ** 2):
                continue
            signals[row, stock] = selected.mean() / std
    out = np.full_like(close, np.nan)
    # Calendar dates alone determine completion; partial-month prices never
    # enter a monthly return or regression, even on the final loaded day.
    known = [(end, row) for row, end in enumerate(end_dates) if pd.notna(end) and end <= dates[-1]]
    if known:
        ends = pd.DatetimeIndex([end for end, _ in known])
        positions = ends.searchsorted(dates, side='right') - 1
        valid = positions >= 0
        rows = np.array([row for _, row in known])
        out[valid] = signals[rows[positions[valid]]]
    return out


class ResidualMom(_ParameterOperator):
    feature_arity, parameter_arity = 3, 4

    def _check_parameters(self):
        window, minimum, formation, skip = self._parameters
        if not 4 <= minimum <= window or formation < 2 or skip + formation > window:
            raise ValueError("invalid ResidualMom regression/formation parameters")
        # Conservative calendar-month coverage, including the previous
        # month-end price and a possible current partial month.
        self._history_days = (window + 1) * 25

    def evaluate(self, data, period=slice(0, 1)):
        if not hasattr(data, 'trading_calendar'):
            raise ValueError("ResidualMom requires the trading calendar to identify complete months")
        loaded = self._load(data, period)
        start = data.max_backtrack_days + period.start - self._history_days
        dates = data._dates[start:start + len(loaded[0])]
        out = residual_momentum_daily(
            *(v.detach().cpu().double().numpy() for v in loaded),
            dates, data.trading_calendar, *self._parameters)
        return torch.as_tensor(out[self._history_days:], dtype=loaded[0].dtype, device=loaded[0].device)
