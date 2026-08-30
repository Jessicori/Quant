from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "tick_morning_v2" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.modules.pop("compute_tick_morning_fields", None)
sys.modules.pop("field_defs", None)
compute_tick_morning_fields = importlib.import_module("compute_tick_morning_fields")
field_defs = importlib.import_module("field_defs")
sys.modules.pop("field_defs", None)


def make_call_row(
    stamp: str,
    *,
    symbol: str = "SZSE.000001",
    indicative: float,
    matched: float,
    unmatch_bid: float = 0.0,
    unmatch_ask: float = 0.0,
    cum_volume: float = 0.0,
) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": symbol,
        "open": 0.0,
        "high": 0.0,
        "low": 0.0,
        "price": 0.0,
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


def make_open_row(
    stamp: str,
    *,
    symbol: str = "SZSE.000001",
    price: float,
    last_volume: float,
    cum_volume: float,
) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": symbol,
        "open": price,
        "high": price,
        "low": price,
        "price": price,
        "cum_volume": cum_volume,
        "cum_amount": price * last_volume,
        "last_volume": last_volume,
        "last_amount": price * last_volume,
        "created_at": pd.Timestamp(stamp, tz="Asia/Shanghai"),
    }
    row["b1"] = price
    row["a1"] = price + 0.01
    row["b1_v"] = 100.0
    row["a1_v"] = 200.0
    for level in range(2, 6):
        row[f"a{level}"] = price + 0.01 * level
        row[f"b{level}"] = price - 0.01 * (level - 1)
        row[f"a{level}_v"] = 50.0
        row[f"b{level}_v"] = 50.0
    return row


def sample_day() -> pd.DataFrame:
    rows = [
        make_call_row("2026-08-19 09:15:00", indicative=10.00, matched=1000, unmatch_ask=80),
        make_call_row("2026-08-19 09:16:00", indicative=10.02, matched=1200, unmatch_ask=60),
        make_call_row("2026-08-19 09:17:00", indicative=10.04, matched=1500, unmatch_ask=40),
        make_call_row("2026-08-19 09:18:00", indicative=10.06, matched=1800, unmatch_ask=20),
        make_call_row("2026-08-19 09:19:00", indicative=10.06, matched=1800, unmatch_ask=20),
        make_call_row("2026-08-19 09:19:30", indicative=10.04, matched=1400, unmatch_ask=50),
        make_call_row("2026-08-19 09:19:50", indicative=10.03, matched=1100, unmatch_ask=70),
        make_call_row("2026-08-19 09:20:00", indicative=10.02, matched=1000, unmatch_ask=90),
        make_call_row("2026-08-19 09:21:00", indicative=10.03, matched=1300, unmatch_ask=70),
        make_call_row("2026-08-19 09:22:00", indicative=10.04, matched=1600, unmatch_ask=50),
        make_call_row("2026-08-19 09:23:00", indicative=10.04, matched=1600, unmatch_ask=50),
        make_call_row("2026-08-19 09:24:00", indicative=10.05, matched=2000, unmatch_ask=30),
        make_call_row("2026-08-19 09:24:30", indicative=10.06, matched=2200, unmatch_bid=40),
        make_call_row("2026-08-19 09:24:50", indicative=10.07, matched=2500, unmatch_bid=80),
        make_open_row("2026-08-19 09:25:00", price=10.08, last_volume=2800, cum_volume=2800),
        make_open_row("2026-08-19 11:30:00", price=10.20, last_volume=100, cum_volume=10000),
    ]
    return pd.DataFrame(rows)


def test_feature_count():
    assert len(field_defs.FEATURE_NAMES) == 26


def test_pre20_price_and_bid_cancel_on_match_drop():
    row = compute_tick_morning_fields.compute_stock_fields("SZSE.000001", sample_day())

    assert np.isclose(row["auc_px_ret_pre20"], 10.02 / 10.00 - 1.0)
    assert np.isclose(row["auc_px_range_pre20"], (10.06 - 10.00) / 10.00)
    assert np.isclose(row["auc_px_rev_up"], (10.06 - 10.02) / 10.00)
    assert np.isclose(row["auc_px_rev_dn"], (10.02 - 10.00) / 10.00)
    assert np.isclose(row["auc_px_jump_lock"], 10.02 / 10.03 - 1.0)

    # Adds: 200+300+300; cancels on last three pre20 steps: 400+300+100; M_lock=1000
    assert np.isclose(row["auc_bid_add_rate_pre20"], 800.0 / 1000.0)
    assert np.isclose(row["auc_bid_cnl_rate_pre20"], 800.0 / 1000.0)
    assert np.isclose(row["auc_bid_net_rate_pre20"], 0.0)
    assert np.isclose(row["auc_ask_add_rate_pre20"], 0.0)
    assert np.isclose(row["auc_ask_cnl_rate_pre20"], 0.0)


def test_lock_cancel_uses_last_two_steps():
    row = compute_tick_morning_fields.compute_stock_fields("SZSE.000001", sample_day())
    # 09:19:30->09:19:50 cancel 300; 09:19:50->09:20:00 cancel 100
    assert np.isclose(row["auc_bid_cnl_rate_lock"], 400.0 / 1000.0)
    assert np.isclose(row["auc_ask_cnl_rate_lock"], 0.0)


def test_2025_add_only_and_open_share():
    row = compute_tick_morning_fields.compute_stock_fields("SZSE.000001", sample_day())

    assert np.isclose(row["auc_px_ret_2025"], 10.08 / 10.02 - 1.0)
    assert np.isclose(row["auc_px_jump_open"], 10.08 / 10.07 - 1.0)
    # 09:20→09:25 adds: 300+300+400+200+300+300 = 1800, M_open=2800
    assert np.isclose(row["auc_bid_add_rate_2025"], 1800.0 / 2800.0)
    assert np.isclose(row["auc_ask_add_rate_2025"], 0.0)
    assert np.isclose(row["auc_add_imb_2025"], 1800.0 / 2800.0)
    assert np.isclose(row["auc_unmatch_imb_2025"], 80.0 / 2800.0)
    assert np.isclose(row["auc_bid_add_rate_open"], 600.0 / 2800.0)
    assert np.isclose(row["auc_open_vol_share_am"], 2800.0 / 10000.0)


def test_2025_ignores_match_decline():
    raw = pd.DataFrame(
        [
            make_call_row("2026-08-19 09:15:00", indicative=10.00, matched=1000),
            make_call_row("2026-08-19 09:16:00", indicative=10.00, matched=1100),
            make_call_row("2026-08-19 09:17:00", indicative=10.00, matched=1200),
            make_call_row("2026-08-19 09:18:00", indicative=10.00, matched=1300),
            make_call_row("2026-08-19 09:20:00", indicative=10.00, matched=1400),
            make_call_row("2026-08-19 09:21:00", indicative=10.01, matched=1600),
            make_call_row("2026-08-19 09:22:00", indicative=9.99, matched=1500),
            make_call_row("2026-08-19 09:23:00", indicative=10.02, matched=1700),
            make_call_row("2026-08-19 09:24:00", indicative=10.03, matched=1800),
            make_open_row("2026-08-19 09:25:00", price=10.04, last_volume=2000, cum_volume=2000),
            make_open_row("2026-08-19 11:30:00", price=10.04, last_volume=10, cum_volume=5000),
        ]
    )
    row = compute_tick_morning_fields.compute_stock_fields("SZSE.000001", raw)
    # 200 + skip(-100) + 200 + 100 + 200 = 700
    assert np.isclose(row["auc_bid_add_rate_2025"], 700.0 / 2000.0)
    assert np.isclose(row["auc_ask_add_rate_2025"], 0.0)


def test_compute_day_keeps_auction_and_drops_afternoon(tmp_path):
    raw = sample_day()
    afternoon = make_open_row(
        "2026-08-19 13:05:00", price=11.00, last_volume=9_999, cum_volume=99_999
    )
    raw = pd.concat([raw, pd.DataFrame([afternoon])], ignore_index=True)
    path = tmp_path / "sz_daily_20260819.fea"
    raw.to_feather(path)

    fields = compute_tick_morning_fields.compute_day(path)
    row = fields.iloc[0]
    assert row["code"] == "szse.000001"
    assert np.isclose(row["auc_open_vol_share_am"], 2800.0 / 10000.0)
    assert np.isclose(row["auc_bid_cnl_rate_lock"], 400.0 / 1000.0)


def test_resolve_tick_path_prefers_morning_panel(tmp_path):
    morning = tmp_path / "sz_morning_20260819.fea"
    daily = tmp_path / "sz_daily_20260819.fea"
    morning.touch()
    daily.touch()

    assert compute_tick_morning_fields.resolve_tick_path(tmp_path, "20260819") == morning
    morning.unlink()
    assert compute_tick_morning_fields.resolve_tick_path(tmp_path, "20260819") == daily


def test_parse_yyyymmdd_accepts_dash_or_compact():
    assert compute_tick_morning_fields.parse_yyyymmdd("20260819") == "20260819"
    assert compute_tick_morning_fields.parse_yyyymmdd("2026-08-19") == "20260819"


def cyb_sample_day() -> pd.DataFrame:
    """ChiNext-style 09:25: still indicative (price=0, last_volume=0, a1=b1)."""
    rows = [
        make_call_row("2026-08-19 09:15:00", indicative=10.00, matched=1000, unmatch_ask=80),
        make_call_row("2026-08-19 09:16:00", indicative=10.02, matched=1200, unmatch_ask=60),
        make_call_row("2026-08-19 09:17:00", indicative=10.04, matched=1500, unmatch_ask=40),
        make_call_row("2026-08-19 09:18:00", indicative=10.06, matched=1800, unmatch_ask=20),
        make_call_row("2026-08-19 09:19:00", indicative=10.06, matched=1800, unmatch_ask=20),
        make_call_row("2026-08-19 09:19:30", indicative=10.04, matched=1400, unmatch_ask=50),
        make_call_row("2026-08-19 09:19:50", indicative=10.03, matched=1100, unmatch_ask=70),
        make_call_row("2026-08-19 09:20:00", indicative=10.02, matched=1000, unmatch_ask=90),
        make_call_row("2026-08-19 09:21:00", indicative=10.03, matched=1300, unmatch_ask=70),
        make_call_row("2026-08-19 09:22:00", indicative=10.04, matched=1600, unmatch_ask=50),
        make_call_row("2026-08-19 09:23:00", indicative=10.04, matched=1600, unmatch_ask=50),
        make_call_row("2026-08-19 09:24:00", indicative=10.05, matched=2000, unmatch_ask=30),
        make_call_row("2026-08-19 09:24:30", indicative=10.06, matched=2200, unmatch_bid=40),
        make_call_row("2026-08-19 09:24:50", indicative=10.07, matched=2500, unmatch_bid=80),
        make_call_row(
            "2026-08-19 09:25:00",
            indicative=10.08,
            matched=2800,
            unmatch_bid=80,
        ),
        make_open_row("2026-08-19 09:31:00", price=10.50, last_volume=500, cum_volume=5000),
        make_open_row("2026-08-19 11:30:00", price=10.20, last_volume=100, cum_volume=10000),
    ]
    return pd.DataFrame(rows)


def test_cyb_open_uses_indicative_a1_not_continuous():
    row = compute_tick_morning_fields.compute_stock_fields("SZSE.300001", cyb_sample_day())

    assert np.isclose(row["auc_px_ret_2025"], 10.08 / 10.02 - 1.0)
    assert np.isclose(row["auc_px_jump_open"], 10.08 / 10.07 - 1.0)
    assert np.isclose(row["auc_bid_add_rate_2025"], 1800.0 / 2800.0)
    assert np.isclose(row["auc_unmatch_imb_2025"], 80.0 / 2800.0)
    assert np.isclose(row["auc_bid_add_rate_open"], 600.0 / 2800.0)
    assert np.isclose(row["auc_open_vol_share_am"], 2800.0 / 10000.0)
    assert row["auc_px_ret_2025"] != (10.50 / 10.02 - 1.0)


def test_missing_0925_does_not_use_0930_print():
    raw = pd.DataFrame(
        [
            make_call_row("2026-08-19 09:15:00", indicative=10.00, matched=1000),
            make_call_row("2026-08-19 09:16:00", indicative=10.00, matched=1100),
            make_call_row("2026-08-19 09:17:00", indicative=10.00, matched=1200),
            make_call_row("2026-08-19 09:18:00", indicative=10.00, matched=1300),
            make_call_row("2026-08-19 09:20:00", indicative=10.00, matched=1400),
            make_call_row("2026-08-19 09:24:00", indicative=10.03, matched=1800),
            make_open_row("2026-08-19 09:30:00", price=10.50, last_volume=9999, cum_volume=9999),
            make_open_row("2026-08-19 11:30:00", price=10.50, last_volume=10, cum_volume=5000),
        ]
    )
    row = compute_tick_morning_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isnan(row["auc_px_ret_2025"])
    assert np.isnan(row["auc_px_jump_open"])
    assert np.isnan(row["auc_open_vol_share_am"])
    assert np.isnan(row["auc_bid_add_rate_2025"])
