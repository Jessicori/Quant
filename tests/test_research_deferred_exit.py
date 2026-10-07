"""Deferred exit valuation, locked funding and unchanged requested outputs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mresearch'))
import backtest as bt

DATES = ['20240102','20240103','20240104','20240105']
CODES = ['sz.000001','sz.000002','sz.000003']


def fixture_data():
    scores = pd.DataFrame([[3.,2.,1.],[2.,1.,3.],[3.,2.,1.]], index=DATES[:3], columns=CODES)
    labels = pd.DataFrame(0., index=DATES[:3], columns=CODES)
    book = pd.DataFrame(10000., index=DATES[:3], columns=CODES)
    prices = pd.DataFrame([[1.,1.,1.],[1.1,np.nan,1.],[1.1,.8,1.],[1.1,.8,1.]], index=DATES, columns=CODES)
    return scores, labels, book, prices


def simulate(scores, labels, book, prices):
    positions = []
    daily, metrics = bt.backtest_deferred(scores,labels,book,100.,2,DATES,
                                         lambda date:prices.loc[date], get_snapshot=lambda date:snapshot(prices,date),
                                         positions_out=positions)
    return daily, metrics, pd.DataFrame(positions)


def snapshot(prices, date):
    """Explicit, known execution state for synthetic prices; no inferred label state."""
    result = pd.DataFrame(index=prices.columns)
    result['price'] = prices.loc[date]
    result['adjusted_price'] = prices.loc[date]
    result['adj_factor'] = 1.
    result['pre_close'] = 1.
    result['high_limit'] = 10000.
    result['low_limit'] = .001
    result['ask_amount'] = 10000.
    result['bid_amount'] = 10000.
    result['quote_known'] = True
    return result


def test_delayed_position_locks_slot_and_capital_and_records_actual_exit():
    daily, metrics, positions = simulate(*fixture_data())
    day = positions.loc[positions.date==DATES[1]].set_index('code')
    assert set(day.index) == {CODES[1], CODES[2]}
    assert day.loc[CODES[1],'marked_value'] == pytest.approx(50.)
    assert day.loc[CODES[2],'marked_value'] == pytest.approx(55.)
    assert day.loc[CODES[1],'pending']
    assert day.cash.eq(0.).all()
    assert daily.loc[DATES[1],'n_new_buys'] == 1
    np.testing.assert_allclose(daily.daily_return, [.05, .95/1.05-1., 0.])
    np.testing.assert_allclose(daily.Nav_compound, [105.,95.,95.])
    np.testing.assert_allclose(daily.account_nav, daily.Nav_compound)
    assert daily.attrs['delayed_exits'] == [{'code':CODES[1], 'entry_date':DATES[0],
                                            'actual_exit_date':DATES[2], 'gap_trading_days':1,
                                            'deferred_trading_days':1, 'blocked_reasons':{'missing_price':1}}]
    assert metrics['n_delayed_exits'] == 1
    assert metrics['n_final_pending'] == 0
    assert metrics['n_estimated_days'] == 2
    assert not metrics['valuation_verified']
    assert np.isfinite(metrics['ann_ret'])
    assert not bt.quarterly_stats(daily).evaluation_complete.iloc[0]


@pytest.mark.parametrize('change',['value','nan','drop_date','drop_code'])
def test_labels_only_affect_diagnostics_not_price_account_or_positions(change):
    scores, labels, book, prices = fixture_data()
    baseline, _, old_positions = simulate(scores,labels,book,prices)
    if change=='value': labels=labels+1000.
    elif change=='nan': labels.loc[:,:]=np.nan
    elif change=='drop_date': labels=labels.drop(index=DATES[1])
    else: labels=labels.drop(columns=CODES[0])
    daily, _, positions = simulate(scores,labels,book,prices)
    pd.testing.assert_frame_equal(positions,old_positions)
    pd.testing.assert_frame_equal(daily[['daily_return','Nav','Nav_compound','cash','stk_num','n_new_buys']],
                                  baseline[['daily_return','Nav','Nav_compound','cash','stk_num','n_new_buys']])


def test_later_resumption_price_does_not_change_earlier_trades_or_returns():
    scores, labels, book, prices = fixture_data()
    baseline, _, old_positions = simulate(scores,labels,book,prices)
    prices.loc[DATES[2:],CODES[1]]=.2
    daily, _, positions = simulate(scores,labels,book,prices)
    pd.testing.assert_frame_equal(positions.loc[positions.date<=DATES[1]].reset_index(drop=True),
                                  old_positions.loc[old_positions.date<=DATES[1]].reset_index(drop=True))
    assert daily.loc[DATES[0],'daily_return'] == baseline.loc[DATES[0],'daily_return']
    assert daily.loc[DATES[1],'daily_return'] < baseline.loc[DATES[1],'daily_return']


def test_never_available_exit_remains_open_not_zero_settled():
    scores, labels, book, prices = fixture_data()
    prices.loc[DATES[1]:,CODES[1]]=np.nan
    daily, metrics, positions = simulate(scores,labels,book,prices)
    pending=daily.attrs['pending_positions']
    assert metrics['n_final_pending']==1
    assert pending[0]['code']==CODES[1]
    assert pending[0]['entry_date']==DATES[0]
    assert pending[0]['marked_value']==pytest.approx(50.)
    assert pending[0]['missing_quote_days']==3
    assert not metrics['valuation_verified']
    assert daily.daily_return.notna().all()
    assert positions.loc[positions.code==CODES[1],'entry_date'].eq(DATES[0]).all()


def test_complete_prices_match_daily_equal_weight_reference_without_label_returns():
    scores, labels, book, prices=fixture_data()
    prices.loc[DATES[1],CODES[1]]=1.
    daily, metrics, _=simulate(scores,labels,book,prices)
    # Day 1 picks A/B, day 2 C/A, day 3 A/B; labels intentionally all zero.
    np.testing.assert_allclose(daily.daily_return,[.05,0.,0.])
    assert metrics['n_estimated_days']==0
    assert metrics['evaluation_complete']
    assert daily.Nav_compound.iloc[-1]==pytest.approx(105.)


def test_signal_gap_keeps_valuation_calendar_and_does_not_buy_without_scores():
    scores, labels, book, prices=fixture_data()
    scores=scores.drop(index=DATES[1])
    daily, _, _=simulate(scores,labels,book,prices)
    assert list(daily.index)==DATES[:3]
    assert daily.loc[DATES[1],'n_new_buys']==0
    assert daily.loc[DATES[1],'n_predicted']==0


def test_whole_day_quote_source_is_not_inferred_to_be_halt():
    scores, labels, book, prices=fixture_data()
    prices.loc[DATES[1]]=np.nan
    with pytest.raises(ValueError,match='whole-day price'):
        simulate(scores,labels,book,prices)


def test_actual_label2_run_uses_price_account_and_original_layout(monkeypatch,tmp_path):
    scores, labels, book, prices=fixture_data()
    model='synthetic_deferred'
    monkeypatch.setattr(bt,'MODEL_ROOT',tmp_path/'models')
    monkeypatch.setattr(bt,'RESULT_ROOT',tmp_path/'results')
    modeldir=bt.MODEL_ROOT/model
    modeldir.mkdir(parents=True)
    scores.to_pickle(modeldir/f'{model}.pkl')
    label_path=tmp_path/'label_2.fea'
    bt.write_fea(labels.rename_axis('date').reset_index().melt(id_vars='date',var_name='code',value_name='y'),label_path)
    monkeypatch.setattr(bt,'load_research_mask',lambda:book.rename_axis('date').reset_index().melt(id_vars='date',var_name='code',value_name='can_buy'))
    monkeypatch.setattr(bt,'CAPITAL_SPECS',{'10w':{'capital':100.,'top_n':2}})
    class Store:
        calendar=DATES
        source_limits={'synthetic':True}
        def get_prices(self,date): return prices.loc[date]
        def get_snapshot(self,date): return snapshot(prices,date)
    monkeypatch.setattr(bt,'ResearchPriceStore',Store)
    for name in ['save_nav_png','save_nav_all_png','save_score_label_heatmap']:
        monkeypatch.setattr(bt,name,lambda *args,**kwargs:None)
    out=bt.run(model,label_path=label_path)
    assert out==bt.RESULT_ROOT/model
    summary=pd.read_csv(out/'summary.csv')
    assert np.isfinite(summary.ann_ret.iloc[0])
    assert summary.n_delayed_exits.iloc[0]==1
    assert not list(out.glob('holdings*'))
    assert not list(out.glob('coverage*'))
    assert not (out/'research_selection_v2').exists()


@pytest.mark.parametrize('existing_output', [False, True])
def test_whole_day_missing_adjustment_does_not_create_or_overwrite_results(monkeypatch,tmp_path,existing_output):
    scores, labels, book, prices=fixture_data()
    adjusted=prices.copy()
    adjusted.loc[DATES[1]]=np.nan
    model='missing_adjustment'
    out=tmp_path/'results'/model
    if existing_output:
        out.mkdir(parents=True)
        (out/'summary.csv').write_text('previous results\n',encoding='utf-8')
    monkeypatch.setattr(bt,'load_scores',lambda name:scores)
    monkeypatch.setattr(bt,'load_label_panel',lambda **kwargs:labels)
    monkeypatch.setattr(bt,'load_research_mask',lambda:book.rename_axis('date').reset_index().melt(id_vars='date',var_name='code',value_name='can_buy'))
    monkeypatch.setattr(bt,'CAPITAL_SPECS',{'10w':{'capital':100.,'top_n':2}})
    class Store:
        calendar=DATES
        def get_prices(self,date): return adjusted.loc[date]
        def get_snapshot(self,date): return snapshot(prices,date)
    monkeypatch.setattr(bt,'ResearchPriceStore',Store)
    with pytest.raises(ValueError,match='whole-day adjusted price'):
        bt.run(model,label_path=tmp_path/'label_2.fea',out_dir=out)
    if existing_output:
        assert sorted(path.name for path in out.iterdir())==['summary.csv']
        assert (out/'summary.csv').read_text(encoding='utf-8')=='previous results\n'
    else:
        assert not out.exists()


def test_individual_missing_adjustment_defers_exit_and_marks_provisionally():
    scores, labels, book, prices=fixture_data()
    prices.loc[DATES[1],CODES[1]]=.9
    adjusted=prices.copy()
    adjusted.loc[DATES[1],CODES[1]]=np.nan
    positions=[]
    daily, metrics=bt.backtest_deferred(scores,labels,book,100.,2,DATES,
                                       lambda date:adjusted.loc[date],get_snapshot=lambda date:snapshot(prices,date),
                                       positions_out=positions)
    holding=next(row for row in positions if row['date']==DATES[1] and row['code']==CODES[1])
    assert holding['blocked_reason']=='missing_adjustment'
    assert holding['mark_estimated'] and holding['marked_value']==pytest.approx(50.)
    assert daily.loc[DATES[1],'n_new_buys']==1
    assert metrics['n_estimated_days']==2
    assert daily.attrs['delayed_exits'][0]['actual_exit_date']==DATES[2]
    assert daily.attrs['delayed_exits'][0]['blocked_reasons']=={'missing_adjustment':1}


@pytest.mark.parametrize('reason', ['limit_down', 'empty_bid'])
def test_priced_blocked_exit_updates_wealth_and_locks_funds_without_estimated_marks(reason):
    scores, labels, book, prices = fixture_data()
    prices.loc[DATES[1], CODES[1]] = .9
    prices.loc[DATES[2], CODES[1]] = .8
    snapshots = {date:snapshot(prices,date) for date in DATES}
    snapshots[DATES[1]].loc[CODES[1], 'bid_amount'] = 0.
    if reason == 'limit_down':
        snapshots[DATES[1]].loc[CODES[1], 'low_limit'] = .9
    positions=[]
    daily, metrics=bt.backtest_deferred(scores,labels,book,100.,2,DATES,
                                       lambda date:prices.loc[date],get_snapshot=lambda date:snapshots[date],
                                       positions_out=positions)
    held=pd.DataFrame(positions)
    b=held.loc[(held.date==DATES[1]) & (held.code==CODES[1])].iloc[0]
    assert b.marked_value==pytest.approx(45.)
    assert b.pending and b.blocked_reason==reason
    assert not b.mark_estimated
    assert daily.loc[DATES[1],'n_new_buys']==1
    np.testing.assert_allclose(daily.account_nav,[100.,95.,95.])
    assert metrics['n_estimated_days']==0
    assert metrics['valuation_verified']
    assert metrics['n_deferred_positions']==1
    assert daily.attrs['delayed_exits'][0]['blocked_reasons']=={reason:1}
    assert daily.attrs['delayed_exits'][0]['actual_exit_date']==DATES[2]


def test_later_execution_state_cannot_change_earlier_orders():
    scores, labels, book, prices=fixture_data()
    prices.loc[DATES[1],CODES[1]]=1.
    snapshots={date:snapshot(prices,date) for date in DATES}
    def run():
        out=[]
        daily,_=bt.backtest_deferred(scores,labels,book,100.,2,DATES,lambda date:prices.loc[date],
                                     get_snapshot=lambda date:snapshots[date],positions_out=out)
        return daily,pd.DataFrame(out)
    old,old_held=run()
    snapshots[DATES[2]].loc[CODES[0],'bid_amount']=0.
    new,new_held=run()
    pd.testing.assert_frame_equal(old_held.loc[old_held.date<=DATES[1]].reset_index(drop=True),
                                  new_held.loc[new_held.date<=DATES[1]].reset_index(drop=True))
    assert new.loc[DATES[0],'daily_return']==old.loc[DATES[0],'daily_return']


def test_price_alone_is_insufficient_to_authorize_execution():
    scores,labels,book,prices=fixture_data()
    with pytest.raises(ValueError,match='execution snapshots are required'):
        bt.backtest_deferred(scores,labels,book,100.,2,DATES,lambda date:prices.loc[date])
