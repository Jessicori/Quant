from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "tick_daily_v1" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.modules.pop("compute_tick_daily_fields", None)
sys.modules.pop("field_defs", None)
compute_tick_daily_fields = importlib.import_module("compute_tick_daily_fields")
field_defs = importlib.import_module("field_defs")
sys.modules.pop("field_defs", None)


def make_row(
    stamp: str,
    *,
    symbol: str = "SZSE.000001",
    bid1_volume: float = 300.0,
    ask1_volume: float = 100.0,
    last_volume: float = 0.0,
    last_amount: float = 0.0,
    bid_rest: float = 100.0,
    ask_rest: float = 100.0,
    bid1_price: float = 9.99,
    ask1_price: float = 10.01,
) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": symbol,
        "open": 10.0,
        "high": 10.1,
        "low": 9.9,
        "price": 10.0,
        "cum_volume": 1000,
        "cum_amount": 10_000.0,
        "last_volume": last_volume,
        "last_amount": last_amount,
        "created_at": pd.Timestamp(stamp, tz="Asia/Shanghai"),
    }
    for level in range(1, 6):
        row[f"a{level}"] = ask1_price + 0.01 * (level - 1)
        row[f"b{level}"] = bid1_price - 0.01 * (level - 1)
        row[f"a{level}_v"] = ask1_volume if level == 1 else ask_rest
        row[f"b{level}_v"] = bid1_volume if level == 1 else bid_rest
    return row


def _imb(bid_depth: float, ask_depth: float) -> float:
    return (bid_depth - ask_depth) / (bid_depth + ask_depth)


def test_full_day_means_use_both_sessions_and_not_single_snapshots():
    am_bid, am_ask = 1100.0, 100.0
    pm_bid, pm_ask = 100.0, 1100.0
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=am_bid, ask1_volume=am_ask),
            make_row("2026-08-19 11:30:00", bid1_volume=am_bid, ask1_volume=am_ask),
            make_row("2026-08-19 13:00:00", bid1_volume=pm_bid, ask1_volume=pm_ask),
            make_row("2026-08-19 15:00:00", bid1_volume=pm_bid, ask1_volume=pm_ask),
        ]
    )
    row = compute_tick_daily_fields.compute_stock_fields("SZSE.000001", raw)

    am_i5 = _imb(am_bid + 400.0, am_ask + 400.0)
    pm_i5 = _imb(pm_bid + 400.0, pm_ask + 400.0)
    assert np.isclose(am_i5, 0.5)
    assert np.isclose(pm_i5, -0.5)
    assert np.isclose(row["obd_book5_imb_tw"], 0.0)
    assert np.isclose(row["obd_book5_imb_am_pm_diff"], 1.0)
    assert np.isclose(row["obd_book5_imb_lunch_chg"], -1.0)
    assert np.isclose(row["obd_book5_imb_close30"], pm_i5)
    expected_std = np.std(
        np.concatenate(
            [
                np.full(field_defs.N_AM_POINTS, am_i5),
                np.full(field_defs.N_PM_POINTS, pm_i5),
            ]
        ),
        ddof=1,
    )
    assert np.isclose(row["obd_book5_imb_std"], expected_std)
    assert np.isclose(
        row["obd_bid_top1_share_tw"],
        (am_bid / (am_bid + 400.0) + pm_bid / (pm_bid + 400.0)) / 2.0,
    )
    assert np.isclose(
        row["obd_ask_top1_share_tw"],
        (am_ask / (am_ask + 400.0) + pm_ask / (pm_ask + 400.0)) / 2.0,
    )
    assert np.isclose(row["obd_rel_spread_am_pm_ratio"], 1.0)
    assert np.isclose(row["obd_rel_spread_close30"], 0.02 / 10.0)
    assert np.isclose(row["obd_spread_peak_time"], 0.0)
    assert np.isclose(row["obd_depth_lunch_chg"], 0.0)
    pm_micro = (10.01 * pm_bid + 9.99 * pm_ask) / (pm_bid + pm_ask)
    assert np.isclose(row["obd_microprice_dev_close30"], pm_micro / 10.0 - 1.0)
    assert not np.isfinite(row["obd_quote_churn_am_pm_ratio"])
    assert np.isclose(row["obd_quote_churn_close30"], 0.0)
    assert not np.isfinite(row["obd_trade_imb_am_pm_diff"])
    assert not np.isfinite(row["obd_flow_impact_am_pm_diff"])


def test_compute_day_excludes_auction_and_uses_afternoon(tmp_path):
    raw = pd.DataFrame(
        [
            make_row(
                "2026-08-19 09:25:00",
                bid1_volume=1100,
                ask1_volume=100,
                last_volume=10_000,
                last_amount=100_000,
            ),
            make_row("2026-08-19 09:30:00", bid1_volume=1100, ask1_volume=100),
            make_row("2026-08-19 11:30:00", bid1_volume=1100, ask1_volume=100),
            make_row("2026-08-19 13:00:00", bid1_volume=100, ask1_volume=1100),
            make_row("2026-08-19 15:00:00", bid1_volume=100, ask1_volume=1100),
        ]
    )
    path = tmp_path / "sz_daily_20260819.fea"
    raw.to_feather(path)
    fields = compute_tick_daily_fields.compute_day(path)
    row = fields.iloc[0]
    assert row["code"] == "szse.000001"
    assert np.isclose(row["obd_book5_imb_am_pm_diff"], 1.0)
    assert np.isclose(row["obd_book5_imb_tw"], 0.0)


def test_lunch_depth_drop_is_not_counted_as_cancel():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=600, ask1_volume=200),
            make_row("2026-08-19 11:30:00", bid1_volume=600, ask1_volume=200),
            make_row("2026-08-19 13:00:00", bid1_volume=100, ask1_volume=200),
            make_row("2026-08-19 15:00:00", bid1_volume=100, ask1_volume=200),
        ]
    )
    row = compute_tick_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_bid_cancel_rate"], 0.0)
    assert np.isclose(row["obd_ask_cancel_rate"], 0.0)
    assert np.isclose(row["obd_bid_add_rate"], 0.0)
    assert np.isclose(row["obd_ask_add_rate"], 0.0)
    assert row["obd_book5_imb_lunch_chg"] < 0
    assert np.isclose(row["obd_depth_lunch_chg"], 1100.0 / 1600.0 - 1.0)


def test_same_price_depth_drop_without_trade_is_cancel():
    rows = [
        make_row("2026-08-19 09:30:00", bid1_volume=500, ask1_volume=200),
        make_row("2026-08-19 09:30:03", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 11:30:00", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 13:00:00", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 15:00:00", bid1_volume=400, ask1_volume=200),
    ]
    row = compute_tick_daily_fields.compute_stock_fields("SZSE.000001", pd.DataFrame(rows))
    assert row["obd_bid_cancel_rate"] > 0
    assert np.isclose(row["obd_bid_add_rate"], 0.0)
    assert np.isclose(row["obd_ask_cancel_rate"], 0.0)
    am_first_bid = 500 + 400
    later_bid = 400 + 400
    n_am_pairs = field_defs.N_AM_POINTS - 1
    n_pm_pairs = field_defs.N_PM_POINTS - 1
    bid_prev = am_first_bid + later_bid * (n_am_pairs - 1 + n_pm_pairs)
    assert np.isclose(row["obd_bid_cancel_rate"], 100.0 / bid_prev)


def test_trade_hitting_bid_is_not_counted_as_cancel():
    rows = [
        make_row("2026-08-19 09:30:00", bid1_volume=500, ask1_volume=200),
        make_row(
            "2026-08-19 09:30:03",
            bid1_volume=400,
            ask1_volume=200,
            last_volume=100,
            last_amount=999.0,
        ),
        make_row("2026-08-19 11:30:00", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 13:00:00", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 15:00:00", bid1_volume=400, ask1_volume=200),
    ]
    row = compute_tick_daily_fields.compute_stock_fields("SZSE.000001", pd.DataFrame(rows))
    assert np.isclose(row["obd_bid_cancel_rate"], 0.0)
    assert np.isclose(row["obd_bid_add_rate"], 0.0)


def test_one_sided_book_keeps_imbalance_but_skips_add_cancel():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
            make_row("2026-08-19 11:30:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
            make_row("2026-08-19 13:00:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
            make_row("2026-08-19 15:00:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
        ]
    )
    for level in range(1, 6):
        raw[f"a{level}"] = 0.0
        raw[f"a{level}_v"] = 0.0

    row = compute_tick_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_book5_imb_tw"], 1.0)
    assert np.isclose(row["obd_book5_imb_close30"], 1.0)
    assert np.isclose(row["obd_bid_top1_share_tw"], 300.0 / 700.0)
    assert not np.isfinite(row["obd_ask_top1_share_tw"])
    assert not np.isfinite(row["obd_bid_cancel_rate"])
    assert not np.isfinite(row["obd_ask_cancel_rate"])
    assert not np.isfinite(row["obd_rel_spread_close30"])
    assert not np.isfinite(row["obd_microprice_dev_close30"])


def test_resolve_tick_path_requires_daily_panel(tmp_path):
    morning = tmp_path / "sz_morning_20260819.fea"
    daily = tmp_path / "sz_daily_20260819.fea"
    morning.touch()
    assert compute_tick_daily_fields.resolve_tick_path(tmp_path, "20260819") is None
    daily.touch()
    assert compute_tick_daily_fields.resolve_tick_path(tmp_path, "20260819") == daily


def test_parse_yyyymmdd_accepts_dash_or_compact():
    assert compute_tick_daily_fields.parse_yyyymmdd("20260819") == "20260819"
    assert compute_tick_daily_fields.parse_yyyymmdd("2026-08-19") == "20260819"


def test_spread_peak_time_is_first_max_on_concatenated_grid():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", ask1_price=10.01, bid1_price=9.99),
            make_row("2026-08-19 11:30:00", ask1_price=10.01, bid1_price=9.99),
            make_row("2026-08-19 13:00:00", ask1_price=10.05, bid1_price=9.95),
            make_row("2026-08-19 15:00:00", ask1_price=10.05, bid1_price=9.95),
        ]
    )
    row = compute_tick_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_rel_spread_am_pm_ratio"], 0.002 / 0.010)
    assert np.isclose(row["obd_rel_spread_close30"], 0.10 / 10.0)
    assert np.isclose(
        row["obd_spread_peak_time"],
        field_defs.N_AM_POINTS / (field_defs.N_GRID_POINTS - 1),
    )


def test_trade_flow_splits_sessions_and_uses_close30():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00"),
            make_row(
                "2026-08-19 09:30:03",
                last_volume=100,
                last_amount=1_001,
            ),
            make_row("2026-08-19 11:30:00"),
            make_row("2026-08-19 13:00:00"),
            make_row("2026-08-19 14:30:00"),
            make_row(
                "2026-08-19 14:30:03",
                last_volume=40,
                last_amount=399.6,
            ),
            make_row("2026-08-19 15:00:00"),
        ]
    )
    row = compute_tick_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_trade_imb_am_pm_diff"], 2.0)
    assert np.isclose(row["obd_trade_imb_close30"], -1.0)
    assert np.isclose(row["obd_pm_flow_reversal"], -1.0)
