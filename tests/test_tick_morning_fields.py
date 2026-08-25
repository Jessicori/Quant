from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "tick_morning_v1" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
# Field batches are intentionally executable standalone scripts, so both use a
# local ``field_defs`` module name. Isolate this test's import cache from the
# existing 5m batch test, which is collected in the same Python process.
sys.modules.pop("compute_tick_morning_fields", None)
sys.modules.pop("field_defs", None)
compute_tick_morning_fields = importlib.import_module("compute_tick_morning_fields")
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
        row[f"a{level}"] = 10.0 + 0.01 * level
        row[f"b{level}"] = 10.0 - 0.01 * level
        row[f"a{level}_v"] = ask1_volume if level == 1 else 100.0
        row[f"b{level}_v"] = bid1_volume if level == 1 else 100.0
    return row


def test_virtual_grid_carries_quote_state_but_not_trade_flow():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=300, ask1_volume=100),
            make_row(
                "2026-08-19 09:30:03",
                bid1_volume=300,
                ask1_volume=100,
                last_volume=100,
                last_amount=1_001,
            ),
            make_row(
                "2026-08-19 09:30:06",
                bid1_volume=100,
                ask1_volume=300,
                last_volume=40,
                last_amount=399.6,
            ),
            make_row("2026-08-19 11:30:00", bid1_volume=100, ask1_volume=300),
        ]
    )

    row = compute_tick_morning_fields.compute_stock_fields("SZSE.000001", raw)
    expected_imbalance = (
        2 * 0.5 + (field_defs.N_GRID_POINTS - 2) * -0.5
    ) / field_defs.N_GRID_POINTS

    assert np.isclose(row["ob_bbo_imb_tw"], expected_imbalance)
    assert np.isclose(row["ob_trade_imb_vol"], (100 - 40) / (100 + 40))
    assert np.isclose(row["ob_trade_imb_amount"], (1_001 - 399.6) / (1_001 + 399.6))
    assert np.isclose(row["ob_trade_dir_vol_share"], 1.0)


def test_compute_day_excludes_auction_and_afternoon_ticks(tmp_path):
    raw = pd.DataFrame(
        [
            make_row(
                "2026-08-19 09:25:00",
                bid1_volume=100,
                ask1_volume=900,
                last_volume=10_000,
                last_amount=100_000,
            ),
            make_row("2026-08-19 09:30:00", bid1_volume=300, ask1_volume=100),
            make_row(
                "2026-08-19 09:30:03",
                bid1_volume=300,
                ask1_volume=100,
                last_volume=100,
                last_amount=1_001,
            ),
            make_row(
                "2026-08-19 09:30:06",
                bid1_volume=100,
                ask1_volume=300,
                last_volume=40,
                last_amount=399.6,
            ),
            make_row("2026-08-19 11:30:00", bid1_volume=100, ask1_volume=300),
            make_row(
                "2026-08-19 13:05:00",
                bid1_volume=900,
                ask1_volume=100,
                last_volume=10_000,
                last_amount=100_000,
            ),
        ]
    )
    path = tmp_path / "sz_daily_20260819.fea"
    raw.to_feather(path)

    fields = compute_tick_morning_fields.compute_day(path)
    row = fields.iloc[0]

    assert row["code"] == "szse.000001"
    assert np.isclose(row["ob_trade_imb_vol"], (100 - 40) / (100 + 40))
    assert np.isclose(row["ob_trade_imb_amount"], (1_001 - 399.6) / (1_001 + 399.6))


def test_one_sided_book_keeps_depth_imbalance_but_not_two_sided_price_metrics():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=300, ask1_volume=0),
            make_row("2026-08-19 11:30:00", bid1_volume=300, ask1_volume=0),
        ]
    )
    for level in range(1, 6):
        raw[f"a{level}"] = 0.0
        raw[f"a{level}_v"] = 0.0

    row = compute_tick_morning_fields.compute_stock_fields("SZSE.000001", raw)

    assert np.isclose(row["ob_bbo_imb_tw"], 1.0)
    assert np.isclose(row["ob_book5_imb_tw"], 1.0)
    assert np.isclose(row["ob_book5_imb_last"], 1.0)
    assert np.isclose(row["ob_top1_depth_share_tw"], 300.0 / 700.0)
    assert not np.isfinite(row["ob_rel_spread_tw"])
    assert not np.isfinite(row["ob_microprice_dev_last"])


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
