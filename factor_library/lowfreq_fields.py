"""Fixed-clock, full-day 5-minute inputs for low-frequency candidates."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

MINUTE_FEATURES = (
    'amt_entropy_5m', 'absret_lag_adj_amt_corr_5m',
    'ambiguity_amt_ratio_5m',
)
SLOTS = np.r_[np.arange(575, 691, 5), np.arange(785, 901, 5)]
_BAR_CACHE: OrderedDict = OrderedDict()
_DAILY_CACHE: dict = {}
_LAG_CACHE: dict = {}


def minute_arrays(frame: pd.DataFrame, day: str):
    """Return stock x 48 arrays; absent/duplicate slots remain NaN."""
    required = {'symbol', 'created_at', 'close', 'volume', 'amount'}
    if not required.issubset(frame.columns):
        raise ValueError(f'5m panel lacks {sorted(required - set(frame.columns))}')
    # A stock name repeats 48 times. Normalize the distinct names once.
    identifiers, symbols = pd.factorize(frame.symbol.fillna(''))
    normalized = pd.Series(symbols).astype(str).str.strip().str.lower()
    normalized = normalized.str.replace(r'^szse\.', 'sz.', regex=True)
    code = normalized.to_numpy()[identifiers]
    sz = normalized.str.startswith('sz.').to_numpy()[identifiers]
    stamp = pd.to_datetime(frame.created_at)
    if stamp.dt.tz is not None:
        stamp = stamp.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    clock = stamp.dt.hour * 60 + stamp.dt.minute
    keep = (sz & clock.isin(SLOTS)
            & (stamp.dt.second == 0) & (stamp.dt.microsecond == 0)
            & (stamp.dt.normalize() == pd.Timestamp(day)))
    part = frame.loc[keep, ['close', 'volume', 'amount']].copy()
    part.index = pd.MultiIndex.from_arrays([code[keep], clock[keep]], names=['code', 'slot'])
    codes = sorted(set(part.index.get_level_values('code')))
    part = part.loc[~part.index.duplicated(keep=False)]
    index = pd.MultiIndex.from_product([codes, SLOTS], names=['code', 'slot'])
    values = part.reindex(index).to_numpy(dtype=float).reshape(len(codes), 48, 3)
    close, volume, amount = (values[:, :, i].copy() for i in range(3))
    close[~np.isfinite(close) | (close <= 0)] = np.nan
    for array in (volume, amount):
        array[~np.isfinite(array) | (array < 0)] = np.nan
    return codes, close, volume, amount


def intraday_returns(close):
    out = np.full_like(close, np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        out[:, 1:] = np.log(close[:, 1:] / close[:, :-1])
    out[:, [0, 24]] = np.nan
    return out


def _session_std(values, width=5):
    out = np.full_like(values, np.nan)
    for start in (0, 24):
        windows = np.lib.stride_tricks.sliding_window_view(values[:, start:start + 24], width, axis=1)
        out[:, start + width - 1:start + 24] = windows.std(axis=-1, ddof=1)
    return out


def daily_statistics(close, volume, amount):
    n = len(close)
    entropy, ambiguity = (np.full(n, np.nan) for _ in range(2))
    total = np.nansum(amount, axis=1)
    good = np.isfinite(amount).all(1) & (total > 0)
    p = np.divide(amount, total[:, None], out=np.zeros_like(amount), where=total[:, None] > 0)
    logp = np.zeros_like(p)
    np.log(p, out=logp, where=p > 0)
    entropy[good] = -(p * logp).sum(1)[good] / np.log(48)

    a = _session_std(_session_std(intraday_returns(close)))
    valid = np.isfinite(a) & np.isfinite(amount)
    count = valid.sum(1)
    avg = np.where(valid, a, 0).sum(1) / np.maximum(count, 1)
    selected = valid & (a > avg[:, None])
    mean_amount = np.where(valid, amount, 0).sum(1) / np.maximum(count, 1)
    high_amount = np.where(selected, amount, 0).sum(1) / np.maximum(selected.sum(1), 1)
    good = (count > 0) & selected.any(1) & (mean_amount > 0)
    ambiguity[good] = high_amount[good] / mean_amount[good]
    return {'amt_entropy_5m': entropy,
            'ambiguity_amt_ratio_5m': ambiguity}


def lag_amount_correlation(close, amount, previous):
    """previous has shape (<=20 trading days, stocks, 48), excluding today."""
    finite = np.isfinite(previous)
    count = finite.sum(0)
    mean = np.where(finite, previous, 0).sum(0) / np.maximum(count, 1)
    deviation = np.where(finite, previous - mean, 0)
    variance = (deviation ** 2).sum(0) / np.maximum(count - 1, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        adjusted = (amount - mean) / np.sqrt(variance)
    adjusted[(count < 15) | (variance <= 0)] = np.nan
    x = np.abs(intraday_returns(close))[:, 1:]
    y = adjusted[:, :-1]
    valid = np.isfinite(x) & np.isfinite(y)
    count = valid.sum(1)
    denominator = np.maximum(count, 1)
    dx = np.where(valid, x - np.where(valid, x, 0).sum(1)[:, None] / denominator[:, None], 0)
    dy = np.where(valid, y - np.where(valid, y, 0).sum(1)[:, None] / denominator[:, None], 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = (dx * dy).sum(1) / np.sqrt((dx * dx).sum(1) * (dy * dy).sum(1))
    corr[(count < 30) | ~np.isfinite(corr) | (np.nansum(amount, axis=1) <= 0)] = np.nan
    return corr


def _load_day(raw_root, day):
    key = (str(raw_root.resolve()), day)
    if key in _BAR_CACHE:
        _BAR_CACHE.move_to_end(key)
        return _BAR_CACHE[key]
    path = raw_root / '5m' / 'fea' / f'sz_daily_{day}.fea'
    if path.exists():
        frame = pd.read_feather(path, columns=['symbol', 'created_at', 'close', 'volume', 'amount'])
        arrays = minute_arrays(frame, day)
    else:
        arrays = ([], *(np.empty((0, 48)) for _ in range(3)))
    _BAR_CACHE[key] = arrays
    if len(_BAR_CACHE) > 24:
        _BAR_CACHE.popitem(last=False)
    return arrays


def minute_lowfreq_fields(raw_root: Path, availability: str, days: list[str],
                         codes: list[str], needed) -> dict[str, np.ndarray]:
    if availability != 'daily':
        raise ValueError('low-frequency 5m fields require completed full-day data')
    out = {name: np.full((len(days), len(codes)), np.nan, dtype=np.float32) for name in needed}
    root_key = str(raw_root.resolve())
    for row, day in enumerate(days):
        key = (root_key, day)
        lag_key = (*key, tuple(days[max(0, row - 20):row]))
        wants_lag = 'absret_lag_adj_amt_corr_5m' in out
        wants_daily = any(name != 'absret_lag_adj_amt_corr_5m' for name in out)
        if (wants_daily and key not in _DAILY_CACHE) or (wants_lag and lag_key not in _LAG_CACHE):
            day_codes, close, volume, amount = _load_day(raw_root, day)
            if wants_daily and key not in _DAILY_CACHE:
                _DAILY_CACHE[key] = pd.DataFrame(daily_statistics(close, volume, amount), index=day_codes)
            if wants_lag and lag_key not in _LAG_CACHE:
                previous = []
                for previous_day in days[max(0, row - 20):row]:
                    previous_codes, _, _, previous_amount = _load_day(raw_root, previous_day)
                    previous.append(pd.DataFrame(previous_amount, index=previous_codes).reindex(day_codes).to_numpy())
                history = np.stack(previous) if previous else np.empty((0, len(day_codes), 48))
                _LAG_CACHE[lag_key] = pd.Series(lag_amount_correlation(close, amount, history), index=day_codes)
        for name in out:
            value = _LAG_CACHE[lag_key] if name == 'absret_lag_adj_amt_corr_5m' else _DAILY_CACHE[key][name]
            out[name][row] = value.reindex(codes).to_numpy(dtype=np.float32)
    return out
