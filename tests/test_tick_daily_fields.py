from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "tick" / "daily_v1"


def _load_batch(script_dir: Path, compute_filename: str, prefix: str):
    defs_name = f"{prefix}_field_defs"
    compute_name = f"{prefix}_compute"
    defs_spec = importlib.util.spec_from_file_location(defs_name, script_dir / "field_defs.py")
    defs = importlib.util.module_from_spec(defs_spec)
    sys.modules[defs_name] = defs
    previous = sys.modules.get("field_defs")
    sys.modules["field_defs"] = defs
    try:
        defs_spec.loader.exec_module(defs)
        compute_spec = importlib.util.spec_from_file_location(
            compute_name, script_dir / compute_filename
        )
        compute = importlib.util.module_from_spec(compute_spec)
        sys.modules[compute_name] = compute
        compute_spec.loader.exec_module(compute)
    finally:
        if previous is not None:
            sys.modules["field_defs"] = previous
        else:
            sys.modules.pop("field_defs", None)
    return compute, defs


compute_daily_fields, field_defs = _load_batch(
    SCRIPT_DIR, "compute_daily_fields.py", "tick_daily_v1"
)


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
    price: float = 10.0,
    cum_volume: float = 1000.0,
) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": symbol,
        "open": 10.0,
        "high": 10.1,
        "low": 9.9,
        "price": price,
        "cum_volume": cum_volume,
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


def make_call_row(
    stamp: str,
    *,
    symbol: str = "SZSE.000001",
    indicative: float,
    matched: float,
    unmatch_bid: float = 0.0,
    unmatch_ask: float = 0.0,
    cum_volume: float = 0.0,
    price: float = 0.0,
) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": symbol,
        "open": 0.0,
        "high": 0.0,
        "low": 0.0,
        "price": price,
        "cum_volume": cum_volume,
        "cum_amount": 0.0,
        "last_volume": 0.0,
        "last_amount": 0.0,
        "created_at": pd.Timestamp(stamp, tz="Asia/Shanghai"),
    }
    for level in range(1, 6):
        row[f"a{level}"] = indicative if level == 1 else 0.0
        row[f"b{level}"] = indicative if level == 1 else 0.0
        row[f"a{level}_v"] = matched if level == 1 else (unmatch_ask if level == 2 else 0.0)
        row[f"b{level}_v"] = matched if level == 1 else (unmatch_bid if level == 2 else 0.0)
    return row


def _imb(bid_depth: float, ask_depth: float) -> float:
    return (bid_depth - ask_depth) / (bid_depth + ask_depth)


def test_continuous_ignores_open_call_and_close_print_book():
    am_bid, am_ask = 1100.0, 100.0
    pm_bid, pm_ask = 100.0, 1100.0
    raw = pd.DataFrame(
        [
            make_row(
                "2026-08-19 09:25:00",
                bid1_volume=5000,
                ask1_volume=1,
                last_volume=10_000,
                last_amount=100_000,
            ),
            make_row("2026-08-19 09:30:00", bid1_volume=am_bid, ask1_volume=am_ask),
            make_row("2026-08-19 11:30:00", bid1_volume=am_bid, ask1_volume=am_ask),
            make_row("2026-08-19 13:00:00", bid1_volume=pm_bid, ask1_volume=pm_ask),
            make_row("2026-08-19 14:57:00", bid1_volume=pm_bid, ask1_volume=pm_ask),
            make_row("2026-08-19 15:00:00", bid1_volume=5000, ask1_volume=1),
        ]
    )
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", raw)
    am_i5 = _imb(am_bid + 400.0, am_ask + 400.0)
    pm_i5 = _imb(pm_bid + 400.0, pm_ask + 400.0)
    expected = (
        am_i5 * field_defs.N_AM_POINTS + pm_i5 * field_defs.N_PM_POINTS
    ) / field_defs.N_GRID_POINTS
    am_bbo = _imb(am_bid, am_ask)
    pm_bbo = _imb(pm_bid, pm_ask)
    expected_bbo = (
        am_bbo * field_defs.N_AM_POINTS + pm_bbo * field_defs.N_PM_POINTS
    ) / field_defs.N_GRID_POINTS
    assert np.isclose(row["obd_book5_imb_tw"], expected)
    assert np.isclose(row["obd_bbo_imb_tw"], expected_bbo)
    assert "obd_book5_imb_close30" not in row
    assert set(field_defs.FEATURE_NAMES) <= set(row)


def test_compute_day_requires_daily_panel_and_writes_16_columns(tmp_path):
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=1100, ask1_volume=100),
            make_row("2026-08-19 11:30:00", bid1_volume=1100, ask1_volume=100),
            make_row("2026-08-19 13:00:00", bid1_volume=100, ask1_volume=1100),
            make_row("2026-08-19 14:57:00", bid1_volume=100, ask1_volume=1100),
        ]
    )
    path = tmp_path / "sz_daily_20260819.fea"
    raw.to_feather(path)
    fields = compute_daily_fields.compute_day(path)
    assert list(fields.columns) == ["code"] + field_defs.FEATURE_NAMES
    assert fields.iloc[0]["code"] == "szse.000001"


def test_lunch_depth_drop_is_not_counted_as_cancel():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=600, ask1_volume=200),
            make_row("2026-08-19 11:30:00", bid1_volume=600, ask1_volume=200),
            make_row("2026-08-19 13:00:00", bid1_volume=100, ask1_volume=200),
            make_row("2026-08-19 14:57:00", bid1_volume=100, ask1_volume=200),
        ]
    )
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_bid_cancel_rate"], 0.0)
    assert np.isclose(row["obd_ask_cancel_rate"], 0.0)
    assert np.isclose(row["obd_bid_add_rate"], 0.0)
    assert np.isclose(row["obd_ask_add_rate"], 0.0)


def test_same_price_depth_drop_without_trade_is_cancel():
    rows = [
        make_row("2026-08-19 09:30:00", bid1_volume=500, ask1_volume=200),
        make_row("2026-08-19 09:30:03", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 11:30:00", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 13:00:00", bid1_volume=400, ask1_volume=200),
        make_row("2026-08-19 14:57:00", bid1_volume=400, ask1_volume=200),
    ]
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", pd.DataFrame(rows))
    assert row["obd_bid_cancel_rate"] > 0
    assert np.isclose(row["obd_bid_add_rate"], 0.0)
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
        make_row("2026-08-19 14:57:00", bid1_volume=400, ask1_volume=200),
    ]
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", pd.DataFrame(rows))
    assert np.isclose(row["obd_bid_cancel_rate"], 0.0)
    assert np.isclose(row["obd_bid_add_rate"], 0.0)


def test_one_sided_book_keeps_imbalance_but_skips_add_cancel_and_spread():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
            make_row("2026-08-19 11:30:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
            make_row("2026-08-19 13:00:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
            make_row("2026-08-19 14:57:00", bid1_volume=300, ask1_volume=0, ask_rest=0.0),
        ]
    )
    for level in range(1, 6):
        raw[f"a{level}"] = 0.0
        raw[f"a{level}_v"] = 0.0

    row = compute_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_book5_imb_tw"], 1.0)
    assert np.isclose(row["obd_bbo_imb_tw"], 1.0)
    assert not np.isfinite(row["obd_bid_cancel_rate"])
    assert not np.isfinite(row["obd_ask_cancel_rate"])
    assert not np.isfinite(row["obd_rel_spread_close30"])


def test_resolve_tick_path_requires_daily_panel(tmp_path):
    morning = tmp_path / "sz_morning_20260819.fea"
    daily = tmp_path / "sz_daily_20260819.fea"
    morning.touch()
    assert compute_daily_fields.resolve_tick_path(tmp_path, "20260819") is None
    daily.touch()
    assert compute_daily_fields.resolve_tick_path(tmp_path, "20260819") == daily


def test_parse_yyyymmdd_accepts_dash_or_compact():
    assert compute_daily_fields.parse_yyyymmdd("20260819") == "20260819"
    assert compute_daily_fields.parse_yyyymmdd("2026-08-19") == "20260819"


def test_close12_return_uses_last_price_not_exact_slot():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", price=10.0, cum_volume=100),
            make_row("2026-08-19 11:30:00", price=10.0, cum_volume=100),
            make_row("2026-08-19 13:00:00", price=10.0, cum_volume=200),
            make_row("2026-08-19 14:44:51", price=10.0, cum_volume=300),
            make_row("2026-08-19 14:56:51", price=10.5, cum_volume=400, last_volume=10, last_amount=105),
            make_row("2026-08-19 14:57:00", price=10.5, cum_volume=410, last_volume=10, last_amount=105),
        ]
    )
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_ret_1445_1457"], 0.05)


def test_close12_volume_share_excludes_close_auction_from_numerator():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", price=10.0, cum_volume=100),
            make_row("2026-08-19 11:30:00", price=10.0, cum_volume=100),
            make_row("2026-08-19 13:00:00", price=10.0, cum_volume=200),
            make_row("2026-08-19 14:44:00", price=10.0, cum_volume=400),
            make_row("2026-08-19 14:57:00", price=10.0, cum_volume=500),
            make_call_row(
                "2026-08-19 14:58:00",
                indicative=10.0,
                matched=80,
                unmatch_bid=20,
                cum_volume=500,
            ),
            make_row(
                "2026-08-19 15:00:00",
                price=10.1,
                last_volume=80,
                last_amount=808,
                cum_volume=580,
            ),
        ]
    )
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["obd_vol_share_1445_1457"], 100.0 / 580.0)


def test_close_auction_skips_1457_trade_print_and_does_not_use_1459_as_close():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", price=10.0, cum_volume=100),
            make_row("2026-08-19 11:30:00", price=10.0, cum_volume=100),
            make_row("2026-08-19 13:00:00", price=10.0, cum_volume=200),
            make_row(
                "2026-08-19 14:57:00",
                price=11.0,
                last_volume=50,
                last_amount=550,
                cum_volume=300,
                bid1_price=0.0,
                ask1_price=0.0,
                bid1_volume=0.0,
                ask1_volume=0.0,
                bid_rest=0.0,
                ask_rest=0.0,
            ),
            make_call_row(
                "2026-08-19 14:58:03",
                indicative=10.0,
                matched=80,
                unmatch_bid=40,
                unmatch_ask=0,
                cum_volume=300,
            ),
            make_call_row(
                "2026-08-19 14:59:06",
                indicative=10.2,
                matched=90,
                unmatch_bid=30,
                unmatch_ask=0,
                cum_volume=300,
            ),
            make_row(
                "2026-08-19 15:00:00",
                price=10.1,
                last_volume=100,
                last_amount=1010,
                cum_volume=400,
            ),
        ]
    )
    leftover = raw["created_at"].dt.strftime("%H:%M:%S") == "14:57:00"
    book_cols = [
        column
        for column in raw.columns
        if len(column) >= 2 and column[0] in "ab" and column[1].isdigit()
    ]
    raw.loc[leftover, book_cols] = 0.0
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["cac_px_ret"], 10.1 / 10.0 - 1.0)
    assert np.isclose(row["cac_unmatch_imb"], 30.0 / 100.0)
    assert np.isclose(row["cac_vol_share"], 100.0 / 400.0)


def test_amount_imbalance_weights_far_levels():
    raw = pd.DataFrame(
        [
            make_row(
                "2026-08-19 09:30:00",
                bid1_volume=100,
                ask1_volume=100,
                bid_rest=100,
                ask_rest=100,
            ),
            make_row(
                "2026-08-19 11:30:00",
                bid1_volume=100,
                ask1_volume=100,
                bid_rest=100,
                ask_rest=100,
            ),
            make_row(
                "2026-08-19 13:00:00",
                bid1_volume=100,
                ask1_volume=100,
                bid_rest=100,
                ask_rest=100,
            ),
            make_row(
                "2026-08-19 14:57:00",
                bid1_volume=100,
                ask1_volume=100,
                bid_rest=100,
                ask_rest=100,
            ),
        ]
    )
    row = compute_daily_fields.compute_stock_fields("SZSE.000001", raw)
    # equal size each side; ask prices are higher so AmtA > AmtB → negative amt imb
    assert row["obd_book5_amt_imb_tw"] < 0
    assert np.isclose(row["obd_book5_imb_tw"], 0.0)
    assert np.isclose(row["obd_bbo_imb_tw"], 0.0)


def test_feature_count_is_16():
    assert len(field_defs.FEATURE_NAMES) == 16
    assert len(field_defs.DROPPED_FIELDS) == 17
