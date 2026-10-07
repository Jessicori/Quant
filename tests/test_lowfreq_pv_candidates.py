"""Numerical contracts and validator integration for the 20261006 batch."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from alphagen.data.gp_operators import make_gp_parser
from alphagen.data.lowfreq_operators import residual_momentum_daily
from alphagen_qlib.fea_data import FeaStockData
from alphagen_qlib.field_features import build_feature_enum
from factor_library.lowfreq_fields import (
    SLOTS, daily_statistics, intraday_returns, lag_amount_correlation,
    minute_arrays, minute_lowfreq_fields,
)
from factor_library.registry import expression_hash
from factor_library.validate_candidate import (
    _merge_source_frames, _parse_formula, evaluate_factor_values,
    formula_lookback_days, run_validation,
    load_labels,
)

ROOT = Path(__file__).resolve().parents[1]
BATCH = json.loads((ROOT / 'factor_library/tmp/candidates_20261006.json').read_text())
CANDIDATES = {candidate['directory']: candidate for candidate in BATCH['candidates']}
EXPECTED_HISTORY = {'003': 40, '004': 79, '007': 60, '010': 20, '011': 59}


def _evaluate(formula, arrays, *, n_days=1):
    names = list(arrays)
    tensor = torch.as_tensor(np.stack(list(arrays.values()), axis=1), dtype=torch.float64)
    history = len(tensor) - n_days
    dates = pd.bdate_range('2020-01-02', periods=len(tensor))
    data = FeaStockData(ROOT, str(dates[history]), str(dates[-1]),
                        max_backtrack_days=history, max_future_days=0,
                        preloaded_data=(tensor, dates, pd.Index(range(tensor.shape[2])), names))
    parser = make_gp_parser(feature_enum=build_feature_enum(names), ignore_case=True)
    return _parse_formula(parser, formula).evaluate(data).numpy()


@pytest.mark.parametrize('candidate', BATCH['candidates'])
def test_registered_formula_and_history(candidate):
    metadata = json.loads((ROOT / candidate['metadata_path']).read_text())
    assert metadata['formula'] == candidate['formula']
    assert metadata['expression_hash'] == expression_hash(metadata['formula'])
    assert metadata['extra']['original_review_number'] != 7
    assert formula_lookback_days(metadata['formula']) == EXPECTED_HISTORY[candidate['directory']]


def test_minimum_mean_counts_finite_calendar_positions():
    out = _evaluate('TsMeanMin(close,3,2)',
                    {'close': np.array([[1, 1], [np.nan, np.inf], [3, np.nan], [7, 5]])}, n_days=2)
    np.testing.assert_allclose(out[:, 0], [2, 5])
    assert np.isnan(out[:, 1]).all()


def test_fip_excludes_skip_days_and_counts_zero_returns():
    close = np.array([10, 11, 12, 13, 14, 999, 999], dtype=float)[:, None]
    ret = np.array([np.nan, .1, 0, -.1, .2, -9, -9])[:, None]
    volume = np.ones_like(close)
    out = _evaluate('FipMom(close,ret_1d,volume,6,2,4)',
                    {'close': close, 'ret_1d': ret, 'volume': volume})
    assert out[0, 0] == pytest.approx(.1)  # -(14/10-1)*(1-2)/4
    volume[2] = 0
    assert np.isnan(_evaluate('FipMom(close,ret_1d,volume,6,2,4)',
                             {'close': close, 'ret_1d': ret, 'volume': volume})).all()


def test_coskew_matches_ols_with_lagged_cap_and_paired_missingness():
    rng = np.random.default_rng(51)
    ret = rng.normal(0, .01, (22, 6))
    cap = rng.uniform(1, 20, (22, 6))
    ret[5, 0] = np.nan
    out = _evaluate('Coskew(ret_1d,Ref(f_mkt_cap,1),21,15)', {'ret_1d': ret, 'f_mkt_cap': cap})[0]
    r, c = ret[1:], cap[:-1]
    valid = np.isfinite(r) & np.isfinite(c) & (c > 0)
    weights = np.where(valid, c, 0)
    market = (weights * np.where(valid, r, 0)).sum(1) / weights.sum(1)
    for stock in range(6):
        good = np.isfinite(r[:, stock]) & np.isfinite(market)
        x, y = market[good], r[good, stock]
        design = np.column_stack([np.ones(len(x)), x])
        residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        xm = x - x.mean()
        expected = np.mean(residual * xm ** 2) / (np.sqrt(np.mean(residual ** 2)) * np.mean(xm ** 2))
        assert out[stock] == pytest.approx(expected, abs=1e-12)
    cap[-1] *= 1e9
    np.testing.assert_allclose(_evaluate('Coskew(ret_1d,Ref(f_mkt_cap,1),21,15)',
                                       {'ret_1d': ret, 'f_mkt_cap': cap})[0], out)


def test_coskew_unidentified_market_is_empty():
    ret = np.full((22, 3), .01)
    out = _evaluate('Coskew(ret_1d,Ref(f_mkt_cap,1),21,15)',
                    {'ret_1d': ret, 'f_mkt_cap': np.ones_like(ret)})
    assert np.isnan(out).all()


def _minute_frame(day='20230901'):
    rng = np.random.default_rng(71)
    return pd.DataFrame({
        'symbol': ['SZSE.000001'] * 48,
        'created_at': pd.Timestamp(day) + pd.to_timedelta(SLOTS, unit='m'),
        'close': 10 * np.exp(np.cumsum(rng.normal(0, .005, 48))),
        'volume': np.linspace(1, 48, 48), 'amount': np.ones(48),
    })


def test_entropy_zero_amount_and_duplicate_missing_bars():
    frame = _minute_frame()
    _, close, volume, amount = minute_arrays(frame, '20230901')
    assert daily_statistics(close, volume, amount)['amt_entropy_5m'][0] == pytest.approx(1)
    frame['amount'] = 0
    frame.loc[10, 'amount'] = 1
    assert daily_statistics(*minute_arrays(frame, '20230901')[1:])['amt_entropy_5m'][0] == 0
    for invalid in (frame.iloc[:-1], pd.concat([frame, frame.iloc[[0]]])):
        assert np.isnan(daily_statistics(*minute_arrays(invalid, '20230901')[1:])['amt_entropy_5m'][0])


def test_returns_and_nested_ambiguity_do_not_bridge_lunch_or_gaps():
    frame = _minute_frame()
    frame.loc[24:, 'close'] *= 100  # lunch jump must not enter volatility
    _, close, volume, amount = minute_arrays(frame, '20230901')
    assert np.isnan(intraday_returns(close)[0, 24])
    baseline = daily_statistics(close, volume, amount)['ambiguity_amt_ratio_5m']
    close[:, 24:] /= 100
    np.testing.assert_allclose(daily_statistics(close, volume, amount)['ambiguity_amt_ratio_5m'], baseline)
    close[:, 10] = np.nan
    assert np.isnan(intraday_returns(close)[0, 10:12]).all()
    # Independent nested standard deviations, separately in each session.
    u = intraday_returns(close)[0]
    a = np.full(48, np.nan)
    for start in (0, 24):
        s = pd.Series(u[start:start+24]).rolling(5, min_periods=5).std(ddof=1)
        a[start:start+24] = s.rolling(5, min_periods=5).std(ddof=1)
    amount[:] = np.arange(1, 49)
    good = np.isfinite(a)
    expected = amount[0, good & (a > a[good].mean())].mean() / amount[0, good].mean()
    assert daily_statistics(close, volume, amount)['ambiguity_amt_ratio_5m'][0] == pytest.approx(expected)


def test_lag_amount_uses_previous_bar_and_minimum_history():
    rng = np.random.default_rng(3)
    previous = rng.uniform(10, 100, (20, 1, 48))
    z = rng.uniform(-.4, .4, (1, 48))
    amount = previous.mean(0) + previous.std(0, ddof=1) * z
    u = np.zeros(48)
    u[1:] = .01 + .001*z[0, :-1]
    close = np.exp(np.cumsum(u))[None, :]
    assert lag_amount_correlation(close, amount, previous)[0] == pytest.approx(1)
    assert np.isnan(lag_amount_correlation(close, amount, previous[:14])).all()
    assert np.isnan(lag_amount_correlation(close, amount, np.ones_like(previous))).all()


def test_calendar_preserves_missing_source_day_and_return_gap():
    frames = {day: pd.DataFrame({'close': [price], 'volume': [1]}, index=['sz.000001'])
              for day, price in [('20230901', 10), ('20230905', 12), ('20230906', 13)]}
    days, names, _, values, available, _ = _merge_source_frames(
        {'raw': frames}, start='20230901', end='20230906', max_backtrack_days=0,
        trading_calendar=['20230901', '20230904', '20230905', '20230906'])
    assert days == ['20230901', '20230904', '20230905', '20230906']
    assert not available[1, 0]
    assert np.isnan(values[2, names.index('ret_1d'), 0])
    assert values[3, names.index('ret_1d'), 0] == pytest.approx(13/12-1)


def _monthly_sample():
    rng = np.random.default_rng(201)
    dates = pd.bdate_range('2019-01-01', '2023-06-15')
    calendar = pd.bdate_range('2019-01-01', '2023-06-30')
    close = 10 * np.exp(np.cumsum(rng.normal(.0002, .01, (len(dates), 9)), axis=0))
    cap = rng.uniform(1, 100, close.shape)
    bp = rng.uniform(.1, 3, close.shape)
    return close, cap, bp, dates, calendar


def test_residual_momentum_complete_month_hold_and_no_future_prices():
    close, cap, bp, dates, calendar = _monthly_sample()
    out = residual_momentum_daily(close, cap, bp, dates, calendar)
    before = dates < '2023-06-01'
    truncated = residual_momentum_daily(close[before], cap[before], bp[before], dates[before], calendar)
    np.testing.assert_allclose(out[before], truncated, equal_nan=True)
    assert np.isfinite(out[-1]).all()
    np.testing.assert_allclose(out[dates >= '2023-06-01'], np.broadcast_to(out[-1], out[dates >= '2023-06-01'].shape))
    close[~before] *= 100
    bp[~before] *= 100
    np.testing.assert_allclose(residual_momentum_daily(close, cap, bp, dates, calendar), out, equal_nan=True)
    # There are no >=24 monthly returns during the initial two years.
    assert np.isnan(out[dates < '2021-01-01']).all()


def test_residual_momentum_missing_month_end_cannot_shift_to_previous_day():
    close, cap, bp, dates, calendar = _monthly_sample()
    last_april = calendar[calendar.to_period('M') == pd.Period('2023-04')][-1]
    keep = dates != last_april
    out = residual_momentum_daily(close[keep], cap[keep], bp[keep], dates[keep], calendar)
    assert np.isnan(out[-1]).all()  # missing formation endpoint cannot move to April 27
    close, cap, bp, dates, calendar = _monthly_sample()
    close[dates == '2023-03-31', 0] = np.nan
    out = residual_momentum_daily(close, cap, bp, dates, calendar)
    assert np.isnan(out[-1, 0])  # incomplete 11-month formation does not compress
    assert np.isfinite(out[-1, 1:]).all()


@pytest.fixture(scope='module')
def sample_root(tmp_path_factory):
    root = tmp_path_factory.mktemp('lowfreq_inputs')
    dates = pd.bdate_range('2020-01-02', '2023-10-06')
    calendar = pd.bdate_range('2020-01-02', '2023-10-31')
    (root / 'label/meta').mkdir(parents=True)
    (root / 'label/meta/trade_calendar.json').write_text(json.dumps({'dates': calendar.strftime('%Y-%m-%d').tolist()}))
    raw = root / 'data/raw_data'
    for sub in ('1d/fea', 'adj_factor/fea', '5m/fea'):
        (raw / sub).mkdir(parents=True)
    financial = root / 'data/fields/financial/daily_v1/daily'
    financial.mkdir(parents=True)
    rng = np.random.default_rng(59)
    symbols = [f'SZSE.{i:06d}' for i in range(1, 13)]
    prices = 10 * np.exp(np.cumsum(rng.normal(.0002, .01, (len(dates), 12)), axis=0))
    month_ends = set(pd.Series(calendar, index=calendar.to_period('M')).groupby(level=0).max())
    for row, day in enumerate(dates):
        # Month endpoints suffice for the older regression history. Recent
        # daily rows cover FIP and every shorter trading-day window.
        if row < len(dates)-275 and day not in month_ends:
            continue
        daily = pd.DataFrame({'symbol': symbols, 'close': prices[row], 'volume': np.ones(12)*1000})
        daily.to_feather(raw / f'1d/fea/sz_daily_{day:%Y%m%d}.fea')
        pd.DataFrame({'symbol': symbols, 'adj_factor_bwd_acc': np.ones(12)}).to_feather(raw / f'adj_factor/fea/sz_daily_{day:%Y%m%d}.fea')
        pd.DataFrame({'code': [s.replace('SZSE.', 'sz.') for s in symbols],
                      'f_mkt_cap': rng.uniform(1, 100, 12), 'f_bp': rng.uniform(.1, 3, 12)}).to_feather(financial / f'{day:%Y%m%d}.fea')
        if row >= len(dates)-120:
            close = prices[row, :, None] * np.exp(np.cumsum(rng.normal(0, .002, (12, 48)), axis=1))
            minute = pd.DataFrame({'symbol': np.repeat(symbols, 48),
                                   'created_at': np.tile(day + pd.to_timedelta(SLOTS, unit='m'), 12),
                                   'close': close.ravel(), 'volume': rng.uniform(1, 100, 576),
                                   'amount': rng.uniform(100, 10000, 576)})
            minute.to_feather(raw / f'5m/fea/sz_daily_{day:%Y%m%d}.fea')
    labels = pd.DataFrame({'date': np.repeat(dates[-10:].strftime('%Y%m%d'), 12),
                           'code': np.tile([s.replace('SZSE.', 'sz.') for s in symbols], 10),
                           'y': rng.normal(0, .1, 120)})
    labels.to_feather(root / 'label/label_3.fea')
    return root


@pytest.mark.parametrize('candidate', BATCH['candidates'])
def test_all_registered_candidates_evaluate_through_validator(candidate, sample_root):
    metadata = json.loads((ROOT / candidate['metadata_path']).read_text())
    out = evaluate_factor_values(metadata, quant_root=sample_root,
                                 window_start='20230925', window_end='20231006')
    assert len(out) == 120
    assert out['value'].notna().all()
    assert out['source_available'].all()
    assert out['date'].min() == '20230925'


def test_validator_report_entry_runs(sample_root, tmp_path):
    metadata = json.loads((ROOT / CANDIDATES['003']['metadata_path']).read_text())
    metadata['validation_config'] = {'validation_start': '2023-09-25', 'validation_end': '2023-10-06'}
    path = tmp_path / 'metadata.json'
    path.write_text(json.dumps(metadata))
    result = run_validation(path, quant_root=sample_root, output_dir=tmp_path / 'report', plots=False)
    assert result.report['n_metric_days'] == 10
    assert result.report['factor_missing_rows'] == 0
    assert (tmp_path / 'report/validation_report.json').exists()
    assert len(pd.read_feather(tmp_path / 'report/validation_values.fea')) == 120


def test_explicit_daily_update_equals_historical_output(sample_root):
    metadata = {
        'formula': 'ResidualMom(close, f_mkt_cap, f_bp, 36, 24, 11, 1)',
        'raw_data': '1d',
        'field_batch': 'financial/daily_v1',
        'availability': 'daily',
        'validation_config': {'validation_start': '2021-01-01', 'validation_end': '2023-12-31'},
    }
    historical = evaluate_factor_values(metadata, quant_root=sample_root,
                                         window_start='20231002', window_end='20231006')
    updated = evaluate_factor_values(metadata, quant_root=sample_root, window_start='20230929',
                                      window_end='20230929', daily_execution_date='20231002')
    np.testing.assert_allclose(historical[historical.date == '20231002']['value'], updated['value'])


def test_minute_loader_missing_day_and_full_day_contract(tmp_path):
    directory = tmp_path / '5m/fea'
    directory.mkdir(parents=True)
    _minute_frame().to_feather(directory / 'sz_daily_20230901.fea')
    out = minute_lowfreq_fields(tmp_path, 'daily', ['20230901', '20230904'], ['sz.000001'], ['amt_entropy_5m'])
    assert out['amt_entropy_5m'][0, 0] == pytest.approx(1)
    assert np.isnan(out['amt_entropy_5m'][1, 0])
    with pytest.raises(ValueError, match='full-day'):
        minute_lowfreq_fields(tmp_path, 'morning', ['20230901'], ['sz.000001'], ['amt_entropy_5m'])


def test_label_filter_normalizes_distinct_dates_before_codes(tmp_path):
    path = tmp_path / 'labels.fea'
    pd.DataFrame({'date': ['2023-09-01', '20230901', '2023-09-04', '20230905'],
                  'code': ['SZSE.000001', 'SZSE.000002', 'SZSE.000003', 'SZSE.000004'],
                  'y': [1., 2., 3., 4.]}).to_feather(path)
    labels = load_labels(path, start='20230901', end='20230904')
    assert labels.date.tolist() == ['20230901', '20230901', '20230904']
    assert labels.code.tolist() == ['sz.000001', 'sz.000002', 'sz.000003']
    assert labels.y.tolist() == [1., 2., 3.]
