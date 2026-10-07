"""Execution snapshots must not use later ticks, later bars, or future labels."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mresearch.scripts.execution import (  # noqa: E402
    ExecutionPriceStore, execution_reason, execution_reasons,
)

DAY = "20240102"


def _stamp(time: str) -> pd.Timestamp:
    return pd.Timestamp(f"{DAY} {time}", tz="Asia/Shanghai")


def _tick(symbol="SZSE.000001", time="13:00:00", **changes):
    row = {"symbol": symbol, "created_at": _stamp(time), "price": 10.0,
           "pre_close": 10.0, "high_limited": 11.0, "low_limited": 9.0,
           "a1": 10.01, "a1_v": 100.0, "b1": 9.99, "b1_v": 100.0}
    row.update(changes)
    return row


def _bar(symbol="SZSE.000001", time="13:05:00", open=10.0):
    return {"symbol": symbol, "created_at": _stamp(time), "open": open}


def _write(frame, path, *, chunksize=None):
    table = pa.Table.from_pandas(pd.DataFrame(frame), preserve_index=False)
    with pa.OSFile(str(path), "wb") as stream:
        with ipc.new_file(stream, table.schema) as writer:
            writer.write_table(table, max_chunksize=chunksize)


@pytest.fixture
def inputs(tmp_path):
    paths = {name: tmp_path / name for name in ("tick", "five_m", "adj")}
    for path in paths.values():
        path.mkdir()
    calendar = tmp_path / "calendar.json"
    calendar.write_text(json.dumps({"dates": ["2024-01-02", "2024-01-03"]}))
    _write([_tick()], paths["tick"] / f"sz_daily_{DAY}.fea")
    _write([_bar()], paths["five_m"] / f"sz_daily_{DAY}.fea")
    _write([{"symbol": "SZSE.000001", "adj_factor_bwd_acc": 2.0}],
           paths["adj"] / f"sz_daily_{DAY}.fea")
    paths["calendar"] = calendar
    return paths


def _store(inputs):
    return ExecutionPriceStore(inputs["calendar"], inputs["tick"],
                               inputs["five_m"], inputs["adj"])


def test_exact_bar_and_latest_known_tick_ignore_future_mutations(inputs):
    ticks = [_tick(time="11:30:00", b1_v=0), _tick(time="12:59:59"),
             _tick(time="13:00:01", high_limited=10.0, b1_v=0)]
    bars = [_bar(time="13:00:00", open=123.0), _bar(open=10.0),
            _bar(time="13:10:00", open=999.0)]
    _write(ticks, inputs["tick"] / f"sz_daily_{DAY}.fea", chunksize=1)
    _write(bars, inputs["five_m"] / f"sz_daily_{DAY}.fea", chunksize=1)
    first = _store(inputs).get_snapshot(DAY)
    ticks[-1].update(price=0, a1_v=0, b1_v=0, low_limited=200)
    bars[-1]["open"] = 0
    _write(ticks, inputs["tick"] / f"sz_daily_{DAY}.fea", chunksize=1)
    _write(bars, inputs["five_m"] / f"sz_daily_{DAY}.fea", chunksize=1)
    second = _store(inputs).get_snapshot(DAY)
    pd.testing.assert_frame_equal(first, second)
    row = first.loc["sz.000001"]
    assert row.price == 10
    assert row.adjusted_price == 20
    assert row.quote_time == _stamp("12:59:59")
    assert row.quote_age_seconds == 1
    assert row.buy_reason == row.sell_reason == "ok"


def test_missing_standard_bar_never_falls_back_to_afternoon(inputs):
    _write([_bar(time="13:10:00", open=10.0)],
           inputs["five_m"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert np.isnan(row.price)
    assert execution_reason(row, "buy") == "missing_price"


def test_morning_fallback_is_known_timestamp_but_stale_for_execution(inputs):
    daily = inputs["tick"] / f"sz_daily_{DAY}.fea"
    daily.unlink()
    _write([_tick(time="11:30:00")], inputs["tick"] / f"sz_morning_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert row.quote_source == "morning"
    assert row.quote_time == _stamp("11:30:00")
    assert not row.quote_known
    assert execution_reason(row, "sell") == "missing_quote"
    assert row.price == 10  # Valuation remains independent of permission to sell.


@pytest.mark.parametrize("time,known", [("12:59:00", True), ("12:58:59", False)])
def test_quote_freshness_boundary_is_explicit(inputs, time, known):
    _write([_tick(time=time)], inputs["tick"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert bool(row.quote_known) == known


def test_missing_individual_tick_remains_unknown(inputs):
    _write([_tick(time="13:00:01")], inputs["tick"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert not row.quote_known
    assert np.isnan(row.bid_amount)
    assert row.sell_reason == "missing_quote"


@pytest.mark.parametrize("directory", ["tick", "five_m"])
def test_missing_whole_day_file_is_an_error(inputs, directory):
    (inputs[directory] / f"sz_daily_{DAY}.fea").unlink()
    with pytest.raises(FileNotFoundError, match="whole-day"):
        _store(inputs).get_snapshot(DAY)


def test_real_st_five_percent_limit_is_used(inputs):
    _write([_tick(high_limited=10.5, low_limited=9.5)],
           inputs["tick"] / f"sz_daily_{DAY}.fea")
    _write([_bar(open=9.5)], inputs["five_m"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert row.price == 9.5
    assert execution_reason(row, "sell") == "limit_down"
    assert execution_reason(row, "buy") == "ok"
    _write([_bar(open=10.5)], inputs["five_m"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert execution_reason(row, "buy") == "limit_up"


def test_actual_limit_avoids_ex_rights_previous_close_misclassification(inputs):
    _write([_tick(price=10.57, pre_close=10.74, high_limited=11.81,
                 low_limited=9.67, b1=10.53, b1_v=1800)],
           inputs["tick"] / f"sz_daily_{DAY}.fea")
    _write([_bar(open=10.57)], inputs["five_m"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert row.pre_close == 10.74
    assert row.bid_amount == pytest.approx(10.53 * 1800)
    assert row.sell_reason == "ok"


@pytest.mark.parametrize("bid_volume,reason", [(100, "ok"), (0, "empty_bid"), (np.nan, "missing_quote")])
def test_zero_bid_and_missing_bid_are_distinct(inputs, bid_volume, reason):
    _write([_tick(b1_v=bid_volume)], inputs["tick"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert execution_reason(row, "sell") == reason
    assert row.buy_reason == "ok"


def test_missing_real_limit_does_not_use_fixed_board_percentage(inputs):
    _write([_tick(low_limited=np.nan)], inputs["tick"] / f"sz_daily_{DAY}.fea")
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert row.buy_reason == row.sell_reason == "missing_limit"


@pytest.mark.parametrize("entry_date,date,reason", [
    ("20240102", "20240102", "t_plus_one"),
    ("20240103", "20240102", "t_plus_one"),
    ("2024-01-02", "2024-01-03", "ok"),
])
def test_sell_requires_date_after_entry(inputs, entry_date, date, reason):
    row = _store(inputs).get_snapshot(DAY).loc["sz.000001"]
    assert execution_reason(row, "sell", date=date, entry_date=entry_date) == reason


def test_missing_adjustment_does_not_silently_default_to_one(inputs):
    (inputs["adj"] / f"sz_daily_{DAY}.fea").unlink()
    store = _store(inputs)
    row = store.get_snapshot(DAY).loc["sz.000001"]
    assert row.price == 10
    assert np.isnan(row.adj_factor)
    assert np.isnan(row.adjusted_price)
    assert store.source_limits["missing_adjustment_rows"] == 1
    assert store.get_snapshot(DAY) is store.get_snapshot(DAY)
    assert store.source_limits["missing_adjustment_rows"] == 1


def test_vectorized_reasons_match_individual_rules(inputs):
    snapshot = _store(inputs).get_snapshot(DAY)
    rows = [snapshot.iloc[0].to_dict() for _ in range(8)]
    for row, changes in zip(rows, [
        {}, {"price": np.nan}, {"quote_known": False}, {"low_limit": np.nan},
        {"price": 11.0}, {"price": 9.0}, {"bid_amount": 0}, {"ask_amount": np.nan},
    ]):
        row.update(changes)
    frame = pd.DataFrame(rows)
    for side in ("buy", "sell"):
        expected = frame.apply(lambda row: execution_reason(row, side), axis=1).rename(f"{side}_reason")
        pd.testing.assert_series_equal(execution_reasons(frame, side), expected)


def test_prefetch_keeps_parallel_counts_deduplicates_days_and_raises(inputs, capsys):
    next_day = "20240103"
    for directory in ("tick", "five_m", "adj"):
        original = inputs[directory] / f"sz_daily_{DAY}.fea"
        target = inputs[directory] / f"sz_daily_{next_day}.fea"
        if directory == "adj":
            original.unlink()  # Count missing adjustment once per valid-price day.
            continue
        frame = pd.read_feather(original)
        frame["created_at"] += pd.Timedelta(days=1)
        _write(frame, target)
    store = _store(inputs)
    store.prefetch([DAY, next_day, DAY], workers=2)
    assert sorted(store._cache) == [DAY, next_day]
    assert store.source_limits["missing_adjustment_rows"] == 2
    assert "snapshots 2/2" in capsys.readouterr().out
    store.prefetch([DAY, next_day], workers=2)
    assert store.source_limits["missing_adjustment_rows"] == 2
    assert not capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="whole-day"):
        store.prefetch([DAY, "20240104"], workers=2)
