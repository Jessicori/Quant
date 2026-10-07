"""Whole-share account invariants under deferred exits and absent labels."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trade import backtest as tb

DAYS = ["20240102", "20240103", "20240104", "20240105"]
CODES = ["sz.000001", "sz.000002"]


def snapshots():
    out = {}
    for day in DAYS:
        out[day] = pd.DataFrame(
            {"price": [10.0, 10.0], "adjusted_price": [10.0, 10.0],
             "adj_factor": [1.0, 1.0], "pre_close": [10.0, 10.0],
             "high_limit": [50.0, 50.0], "low_limit": [1.0, 1.0],
             "ask_amount": [100_000.0, 100_000.0], "bid_amount": [100_000.0, 100_000.0],
             "quote_known": [True, True], "quote_time": [day + " 13:00:00"] * 2},
            index=CODES,
        )
    return out


def scores():
    return pd.DataFrame([[2., 1.], [0., 2.], [0., 2.]], index=DAYS[:3], columns=CODES)


def run_account(book, *, score=None, label=None, **params):
    score = scores() if score is None else score
    can = pd.DataFrame(100_000., index=score.index, columns=score.columns)
    defaults = dict(capital=10_000., top_n=1, keep_n=1, zero_cost=True,
                    buy_cash_ratio=1., min_can_buy=50_000., calendar=DAYS,
                    get_snapshot=book.__getitem__)
    defaults.update(params)
    return tb.backtest_sticky(score, label, can, **defaults)


def test_limit_down_marks_loss_locks_slot_then_sells_at_restored_price():
    book = snapshots()
    book[DAYS[1]].loc[CODES[0], ["price", "low_limit"]] = [9., 9.]
    book[DAYS[2]].loc[CODES[0], "price"] = 9.5
    book[DAYS[3]].loc[CODES[1], "price"] = 11.
    daily, held, trades, turn, meta = run_account(book)
    day1 = held.loc[held.date == DAYS[1]].iloc[0]
    assert (day1.code, day1.shares, day1.price, day1.value) == (CODES[0], 1000, 9., 9000.)
    assert day1.exit_block_reason == "limit_down"
    assert trades.loc[trades.date == DAYS[1]].empty
    assert daily.loc[DAYS[0], "daily_return"] == pytest.approx(-.1)
    assert daily.loc[DAYS[1], "n_unsellable"] == 1
    sell = trades.loc[trades.side == "sell"].iloc[0]
    assert (sell.date, sell.price, sell.notional, sell.shares) == (DAYS[2], 9.5, 9500., 1000)
    buy = trades.loc[(trades.side == "buy") & (trades.date == DAYS[2])].iloc[0]
    assert buy.shares == 900 and buy.notional == 9000.
    assert meta["final_nav"] == 10400.
    assert meta["final_nav"] == meta["final_cash"] + sum(p["value"] for p in meta["final_positions"])
    assert meta["evaluation_complete"] is True
    assert turn.loc[turn.date == DAYS[1], "cash"].iloc[0] == 0.


@pytest.mark.parametrize("missing", ["missing_price", "missing_quote", "empty_bid"])
def test_missing_execution_condition_defers_without_funding_new_buys(missing):
    book = snapshots()
    if missing == "missing_price":
        book[DAYS[1]].loc[CODES[0], "price"] = np.nan
    elif missing == "missing_quote":
        book[DAYS[1]].loc[CODES[0], "quote_known"] = False
    else:
        book[DAYS[1]].loc[CODES[0], "bid_amount"] = 0.
    book[DAYS[2]].loc[CODES[0], "price"] = 8.
    daily, held, trades, _, meta = run_account(book)
    assert trades.loc[trades.date == DAYS[1]].empty
    pos = held.loc[held.date == DAYS[1]].iloc[0]
    assert pos.exit_block_reason == missing
    assert pos.value == 10_000.
    sell = trades.loc[trades.side == "sell"].iloc[0]
    assert sell.date == DAYS[2] and sell.price == 8. and sell.notional == 8000.
    if missing == "missing_price":
        assert daily.loc[DAYS[0], "return_estimated"]
        assert daily.loc[DAYS[1], "return_estimated"]
        assert meta["valuation_verified"] is False
    else:
        assert meta["valuation_verified"] is True


@pytest.mark.parametrize("change", ["missing", "value", "date", "code"])
def test_future_labels_cannot_change_account_or_orders(change):
    book = snapshots()
    label = pd.DataFrame(0., index=DAYS[:3], columns=CODES)
    original = run_account(book, label=label)
    if change == "missing":
        altered = None
    elif change == "value":
        altered = label + 50.
    elif change == "date":
        altered = label.drop(index=DAYS[1])
    else:
        altered = label.drop(columns=CODES[0])
    changed = run_account(book, label=altered)
    pd.testing.assert_frame_equal(original[0].drop(columns="ic"), changed[0].drop(columns="ic"))
    for before, after in zip(original[1:4], changed[1:4]):
        pd.testing.assert_frame_equal(before, after)


def test_signal_gap_and_missing_individual_score_do_not_establish_drop_out():
    book = snapshots()
    book[DAYS[1]].loc[CODES[0], "price"] = 11.
    book[DAYS[2]].loc[CODES[0], "price"] = 12.
    sparse = scores().drop(index=DAYS[1])
    daily, held, trades, _, _ = run_account(book, score=sparse)
    assert not daily.loc[DAYS[1], "has_signal"]
    assert held.loc[held.date == DAYS[1], "value"].iloc[0] == 11_000.
    assert trades.loc[trades.date == DAYS[1]].empty
    assert trades.loc[trades.side == "sell", "date"].tolist() == [DAYS[2]]
    partial = scores()
    partial.loc[DAYS[1], CODES[0]] = np.nan
    daily, held, trades, _, _ = run_account(book, score=partial)
    assert daily.loc[DAYS[1], "n_missing_score"] == 1
    assert held.loc[held.date == DAYS[1], "exit_block_reason"].iloc[0] == "missing_score"
    assert trades.loc[trades.date == DAYS[1]].empty


def test_returned_keep_rank_cancels_active_exit_attempt():
    book = snapshots()
    book[DAYS[1]].loc[CODES[0], "bid_amount"] = 0.
    score = scores()
    score.loc[DAYS[2]] = [2., 1.]
    daily, _, trades, _, meta = run_account(book, score=score)
    assert trades.loc[trades.side == "sell"].empty
    assert daily.loc[DAYS[2], "n_unsellable"] == 0
    assert meta["pending_positions"] == []
    assert meta["final_positions"][0]["code"] == CODES[0]


def test_t_plus_one_and_terminal_valuation_does_not_rebalance():
    book = snapshots()
    daily, held, trades, _, meta = run_account(book)
    assert all(row.date > row.entry_date for row in trades.itertuples() if row.side == "sell")
    assert not (trades.date == DAYS[3]).any()
    assert not (held.date == DAYS[3]).any()
    assert meta["valuation_end"] == DAYS[3]
    assert daily.loc[DAYS[2], "next_valuation_date"] == DAYS[3]
    assert daily.daily_return.notna().all()


def test_corporate_action_remains_unverified_after_stock_is_sold():
    book = snapshots()
    book[DAYS[1]].loc[CODES[0], ["price", "adj_factor"]] = [5., 2.]
    daily, _, trades, _, meta = run_account(book)
    sell = trades.loc[trades.side == "sell"].iloc[0]
    assert sell.shares == 1000 and sell.price == 5. and sell.notional == 5000.
    assert meta["corporate_action_unverified"] is True
    assert meta["valuation_verified"] is False and meta["evaluation_complete"] is False
    assert daily.loc[DAYS[2], "corporate_action_unverified"]
    assert meta["corporate_action_events"][0]["previous_adj_factor"] == 1.
    assert meta["corporate_action_events"][0]["adj_factor"] == 2.


def test_fees_and_position_amounts_reconcile_even_when_return_attribution_is_deferred():
    daily, held, trades, _, meta = run_account(snapshots(), zero_cost=False, buy_cash_ratio=.99)
    assert (trades.notional == trades.shares * trades.price).all()
    assert (held.value == held.shares * held.price).all()
    np.testing.assert_allclose(daily.nav_before - daily.fee_buy - daily.fee_sell, daily.nav_after)
    cash = 10_000.
    for order in trades.itertuples():
        cash += order.notional - order.fee if order.side == "sell" else -order.notional - order.fee
    assert cash == pytest.approx(meta["final_cash"])
    assert meta["final_nav"] == pytest.approx(cash + sum(p["value"] for p in meta["final_positions"]))
    assert "step 6" in meta["fee_return_attribution"]


def test_missing_terminal_day_is_explicit_and_missing_preclose_cannot_authorize_order():
    book = snapshots()
    with pytest.raises(ValueError, match="next trading day"):
        run_account(book, calendar=DAYS[:3])
    px = pd.DataFrame(10., index=DAYS, columns=CODES)
    can = pd.DataFrame(True, index=DAYS[:3], columns=CODES)
    _, held, trades, _, meta = tb.backtest_sticky(scores(), None, can, px, zero_cost=True)
    assert held.empty and trades.empty
    assert meta["execution_source"] == "synthetic_price_panels"
    assert meta["evaluation_complete"] is False


def test_run_uses_read_only_mask_without_labels_or_legacy_cache(tmp_path, monkeypatch):
    book = snapshots()
    calls = []
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy cache, label loader or mask mutation was invoked")
    mask = pd.DataFrame([{"date": d, "code": c, "can_buy": 100_000., "can_sell": 100_000.}
                         for d in DAYS[:3] for c in CODES])
    bt = SimpleNamespace(load_scores=lambda _: scores(), load_label_panel=forbidden,
                         load_research_mask=lambda: mask, build_tradable_mask=forbidden,
                         overlay_has_label=forbidden, resolve_pred_path=lambda _: tmp_path / "pred.pkl")
    store = SimpleNamespace(calendar=DAYS, get_snapshot=book.__getitem__, source_limits={})
    monkeypatch.setattr(tb, "_load_mresearch_py", lambda *_: bt)
    monkeypatch.setattr(tb, "ExecutionPriceStore", lambda: store)
    monkeypatch.setattr(tb, "load_price_panels", forbidden)
    monkeypatch.setattr(tb.tr, "LABEL_PATH", tmp_path / "does_not_exist.fea")
    monkeypatch.setattr(tb, "save_outputs", lambda *args, **kwargs: calls.append(kwargs))
    tb.run("model", capital=10_000., top_n=1, keep_n=1, zero_cost=True, buy_cash_ratio=1.)
    assert len(calls) == 1 and not calls[0]["trades"].empty
    assert calls[0]["metrics"]["n_days"] == 3
    assert calls[0]["daily"].daily_return.notna().all()


def test_run_validates_terminal_data_before_saving_any_grid(tmp_path, monkeypatch):
    book = snapshots()
    def load(day):
        if day == DAYS[3]:
            raise FileNotFoundError("whole-day tick source missing")
        return book[day]
    mask = pd.DataFrame([{"date": d, "code": c, "can_buy": 100_000., "can_sell": 100_000.}
                         for d in DAYS[:3] for c in CODES])
    bt = SimpleNamespace(load_scores=lambda _: scores(), load_label_panel=lambda **_: pd.DataFrame(),
                         load_research_mask=lambda: mask)
    monkeypatch.setattr(tb, "_load_mresearch_py", lambda *_: bt)
    monkeypatch.setattr(tb, "ExecutionPriceStore", lambda: SimpleNamespace(calendar=DAYS, get_snapshot=load))
    monkeypatch.setattr(tb.tr, "LABEL_PATH", tmp_path / "absent.fea")
    monkeypatch.setattr(tb, "save_outputs", lambda *_args, **_kwargs: pytest.fail("saved partial results"))
    with pytest.raises(FileNotFoundError, match="whole-day tick"):
        tb.run("model", k_grid="1,3")


def test_raw_reader_snapshots_drive_trade_exits_without_future_tick_authorization(tmp_path):
    import json
    import pyarrow as pa
    import pyarrow.ipc as ipc

    tick_dir, bar_dir, adj_dir = (tmp_path / name for name in ("tick", "bar", "adj"))
    for directory in (tick_dir, bar_dir, adj_dir):
        directory.mkdir()
    calendar_path = tmp_path / "calendar.json"
    calendar_path.write_text(json.dumps({"dates": DAYS}), encoding="utf-8")

    def write(frame, path):
        table = pa.Table.from_pandas(frame, preserve_index=False)
        with pa.OSFile(str(path), "wb") as dest:
            with ipc.new_file(dest, table.schema) as writer:
                writer.write_table(table)

    for index, day in enumerate(DAYS):
        a_price = [10., 9., 9.5, 9.5][index]
        b_price = 11. if index == 3 else 10.
        stamp = pd.Timestamp(f"{day} 13:00:00", tz="Asia/Shanghai")
        # A's next-day lower limit is 9; the after-13:00 row falsely suggests liquidity.
        frame = pd.DataFrame({
            "symbol": ["SZSE.000001", "SZSE.000002", "SZSE.000001"],
            "created_at": [stamp, stamp, stamp + pd.Timedelta(seconds=1)],
            "price": [a_price, b_price, a_price], "pre_close": [10., 10., 10.],
            "high_limited": [50., 50., 50.],
            "low_limited": [9. if index == 1 else 1., 1., 1.],
            "a1": [a_price, b_price, a_price], "a1_v": [10_000., 10_000., 10_000.],
            "b1": [a_price, b_price, a_price], "b1_v": [0. if index == 1 else 10_000., 10_000., 10_000.],
        })
        write(frame, tick_dir / f"sz_daily_{day}.fea")
        write(pd.DataFrame({"symbol": ["SZSE.000001", "SZSE.000002"],
                            "created_at": [stamp + pd.Timedelta(minutes=5)] * 2,
                            "open": [a_price, b_price]}), bar_dir / f"sz_daily_{day}.fea")
        write(pd.DataFrame({"symbol": ["SZSE.000001", "SZSE.000002"],
                            "adj_factor_bwd_acc": [1., 1.]}), adj_dir / f"sz_daily_{day}.fea")
    store = tb.ExecutionPriceStore(calendar_path, tick_dir, bar_dir, adj_dir)
    daily, held, trades, _, meta = run_account({}, get_snapshot=store.get_snapshot)
    assert held.loc[held.date == DAYS[1], "exit_block_reason"].iloc[0] == "limit_down"
    assert trades.loc[trades.date == DAYS[1]].empty
    sell = trades.loc[trades.side == "sell"].iloc[0]
    assert sell.date == DAYS[2] and sell.price == 9.5 and sell.notional == 9500.
    assert daily.loc[DAYS[0], "Nav"] == 9000.
    assert meta["final_nav"] == 10400.
    assert meta["evaluation_complete"] is True


def test_all_scored_mask_amounts_missing_is_error_but_partial_pool_still_trades():
    book = snapshots()
    score = scores()
    can = pd.DataFrame(100_000., index=score.index, columns=score.columns)
    can.loc[DAYS[0]] = np.nan
    params = dict(capital=10_000., top_n=1, keep_n=1, zero_cost=True,
                  buy_cash_ratio=1., min_can_buy=50_000., calendar=DAYS,
                  get_snapshot=book.__getitem__)
    with pytest.raises(ValueError, match="research mask missing for all scored codes"):
        tb.backtest_sticky(score, None, can, **params)
    can.loc[DAYS[0], CODES[1]] = 100_000.
    _, _, trades, _, meta = tb.backtest_sticky(score, None, can, **params)
    assert trades.loc[trades.date == DAYS[0], "code"].tolist() == [CODES[1]]
    assert meta["evaluation_complete"] is True
