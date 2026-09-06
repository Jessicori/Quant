from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "tick" / "morning_v1"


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


compute_morning_fields, field_defs = _load_batch(
    SCRIPT_DIR, "compute_morning_fields.py", "tick_morning_v1"
)


def make_row(
    stamp: str,
    *,
    symbol: str = "SZSE.000001",
    bid1_volume: float = 300.0,
    ask1_volume: float = 100.0,
    last_volume: float = 0.0,
    last_amount: float = 0.0,
    cum_volume: float = 1000.0,
) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": symbol,
        "open": 10.0,
        "high": 10.1,
        "low": 9.9,
        "price": 10.0,
        "cum_volume": cum_volume,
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


def sample_auction_day() -> pd.DataFrame:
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


def continuous_sample() -> pd.DataFrame:
    return pd.DataFrame(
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


def _book5_imb(bid1: float, ask1: float) -> float:
    bid = bid1 + 400.0
    ask = ask1 + 400.0
    return (bid - ask) / (bid + ask)


def _bbo_imb(bid1: float, ask1: float) -> float:
    return (bid1 - ask1) / (bid1 + ask1)


def test_batch_name_and_layout():
    assert field_defs.BATCH_NAME == "tick/morning_v1"
    assert field_defs.FIELD_ROOT.endswith("/tick/morning_v1")
    assert field_defs.MORNING_DIR.endswith("/morning")
    assert len(field_defs.FEATURE_NAMES) == 33
    for name in field_defs.DROPPED_FIELDS:
        assert name not in field_defs.FEATURE_NAMES
    assert field_defs.OPEN30_END_SLOT == 600
    assert field_defs.CLOSE15_START_SLOT == 2100
    assert field_defs.CLOSE5_START_SLOT == 2300
    assert field_defs.SLIP_SAMPLE_SLOTS[0] == 10
    assert field_defs.SLIP_SAMPLE_SLOTS[-1] == 2390
    assert len(field_defs.SLIP_SAMPLE_SLOTS) == 120


def test_virtual_grid_trade_flow_ignores_auction():
    auction = make_open_row(
        "2026-08-19 09:25:00", price=10.08, last_volume=99_999, cum_volume=99_999
    )
    raw = pd.concat([pd.DataFrame([auction]), continuous_sample()], ignore_index=True)
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["ob_trade_imb_vol"], (100 - 40) / (100 + 40))
    assert np.isclose(row["ob_trade_imb_amount"], (1_001 - 399.6) / (1_001 + 399.6))
    assert np.isclose(row["ob_trade_dir_vol_share"], 1.0)


def test_book5_windows_amount_slope_and_microprice():
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", continuous_sample())
    n = field_defs.N_GRID_POINTS
    i5_early = _book5_imb(300, 100)
    i5_late = _book5_imb(100, 300)
    i1_early = _bbo_imb(300, 100)
    i1_late = _bbo_imb(100, 300)
    grid_i5 = np.full(n, i5_late)
    grid_i5[:2] = i5_early
    grid_i1 = np.full(n, i1_late)
    grid_i1[:2] = i1_early

    assert np.isclose(row["ob_bbo_imb_tw"], grid_i1.mean())
    assert np.isclose(row["ob_book5_imb_tw"], grid_i5.mean())
    assert np.isclose(row["ob_book5_imb_last"], grid_i5[2300:].mean())
    assert np.isclose(
        row["ob_book5_imb_chg"],
        grid_i5[2100:].mean() - grid_i5[:601].mean(),
    )
    assert np.isclose(row["ob_book5_imb_slope_tw"], (grid_i5 - grid_i1).mean())

    def amt_imb(bid1: float, ask1: float) -> float:
        bid_px = np.array([9.99, 9.98, 9.97, 9.96, 9.95])
        ask_px = np.array([10.01, 10.02, 10.03, 10.04, 10.05])
        bid_v = np.array([bid1, 100, 100, 100, 100], dtype=float)
        ask_v = np.array([ask1, 100, 100, 100, 100], dtype=float)
        amt_b = float((bid_px * bid_v).sum())
        amt_a = float((ask_px * ask_v).sum())
        return (amt_b - amt_a) / (amt_b + amt_a)

    grid_amt = np.full(n, amt_imb(100, 300))
    grid_amt[:2] = amt_imb(300, 100)
    assert np.isclose(row["ob_book5_amt_imb_tw"], grid_amt.mean())

    def book_amts(bid1: float, ask1: float) -> tuple[float, float, float, float]:
        bid_px = np.array([9.99, 9.98, 9.97, 9.96, 9.95])
        ask_px = np.array([10.01, 10.02, 10.03, 10.04, 10.05])
        bid_v = np.array([bid1, 100, 100, 100, 100], dtype=float)
        ask_v = np.array([ask1, 100, 100, 100, 100], dtype=float)
        amt_b = float((bid_px * bid_v).sum())
        amt_a = float((ask_px * ask_v).sum())
        bid_d = float(bid_v.sum())
        ask_d = float(ask_v.sum())
        return amt_b, amt_a, bid_d, ask_d

    def depth_pack(bid1: float, ask1: float) -> tuple[float, float, float, float, float]:
        amt_b, amt_a, bid_d, ask_d = book_amts(bid1, ask1)
        mid = 10.0
        rel = (10.01 - 9.99) / mid
        total = amt_b + amt_a
        return (
            np.log(total + 1.0),
            np.log((amt_b + 1.0) / (amt_a + 1.0)),
            rel / np.log(total + 1.0),
            (mid - amt_b / bid_d) / mid,
            (amt_a / ask_d - mid) / mid,
        )

    pack_e = depth_pack(300, 100)
    pack_l = depth_pack(100, 300)
    for key, idx in (
        ("ob_book5_amt_log_tw", 0),
        ("ob_book5_amt_log_ratio_tw", 1),
        ("ob_spread_x_depth_tw", 2),
        ("ob_bid_avg_price_lvl_tw", 3),
        ("ob_ask_avg_price_lvl_tw", 4),
    ):
        grid = np.full(n, pack_l[idx])
        grid[:2] = pack_e[idx]
        assert np.isclose(row[key], grid.mean()), key

    def micro_pack(bid1: float, ask1: float) -> tuple[float, float, float]:
        a1, b1 = 10.01, 9.99
        mid = 10.0
        micro = (a1 * bid1 + b1 * ask1) / (bid1 + ask1)
        ask_depth = ask1 + 400.0
        bid_depth = bid1 + 400.0
        wmid = (b1 * ask_depth + a1 * bid_depth) / (bid_depth + ask_depth)
        dev1 = (micro - mid) / mid
        dev15 = (wmid - mid) / mid
        return dev1, dev15, dev15 - dev1

    d1_e, d15_e, tilt_e = micro_pack(300, 100)
    d1_l, d15_l, tilt_l = micro_pack(100, 300)
    grid_d1 = np.full(n, d1_l)
    grid_d1[:2] = d1_e
    grid_d15 = np.full(n, d15_l)
    grid_d15[:2] = d15_e
    grid_tilt = np.full(n, tilt_l)
    grid_tilt[:2] = tilt_e
    assert np.isclose(row["ob_microprice_dev_tw"], grid_d1.mean())
    assert np.isclose(row["ob_wmid15_dev_tw"], grid_d15.mean())
    assert np.isclose(row["ob_microprice_tilt_tw"], grid_tilt.mean())
    assert "ob_microprice_dev_last" not in row
    assert "ob_flow_impact_corr" not in row
    assert "ob_depth_slope_asym_tw" not in row


def _walk_vwap(prices: np.ndarray, sizes: np.ndarray, notional: float) -> float:
    remaining = float(notional)
    spent = 0.0
    qty = 0.0
    for price, size in zip(prices, sizes):
        if remaining <= 1e-12:
            break
        if price > 0 and size > 0:
            take = min(remaining, price * size)
            spent += take
            qty += take / price
            remaining -= take
    if remaining > 1e-12:
        spent += remaining
        qty += remaining / prices[-1]
    return spent / qty


def test_buy_sell_slip_zero_when_best_covers_notional():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=200_000, ask1_volume=200_000),
            make_row("2026-08-19 11:30:00", bid1_volume=200_000, ask1_volume=200_000),
        ]
    )
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", raw)
    for name in (
        "ob_buy_slip_10w_tw",
        "ob_buy_slip_50w_tw",
        "ob_sell_slip_10w_tw",
        "ob_sell_slip_50w_tw",
    ):
        assert np.isclose(row[name], 0.0, atol=1e-12), name


def test_buy_sell_slip_remainder_uses_fifth_level_price():
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", continuous_sample())
    ask_px = np.array([10.01, 10.02, 10.03, 10.04, 10.05])
    bid_px = np.array([9.99, 9.98, 9.97, 9.96, 9.95])
    ask_v = np.array([300, 100, 100, 100, 100], dtype=float)
    bid_v = np.array([100, 100, 100, 100, 100], dtype=float)
    q10 = field_defs.IMPACT_NOTIONAL_10W
    q50 = field_defs.IMPACT_NOTIONAL_50W
    expected = {
        "ob_buy_slip_10w_tw": (_walk_vwap(ask_px, ask_v, q10) - 10.01) / 10.01,
        "ob_buy_slip_50w_tw": (_walk_vwap(ask_px, ask_v, q50) - 10.01) / 10.01,
        "ob_sell_slip_10w_tw": (9.99 - _walk_vwap(bid_px, bid_v, q10)) / 9.99,
        "ob_sell_slip_50w_tw": (9.99 - _walk_vwap(bid_px, bid_v, q50)) / 9.99,
    }
    for key, value in expected.items():
        assert np.isclose(row[key], value), key
    assert row["ob_buy_slip_50w_tw"] > row["ob_buy_slip_10w_tw"]
    assert row["ob_sell_slip_50w_tw"] > row["ob_sell_slip_10w_tw"]


def test_slip_uses_minute_30_snapshots_not_every_grid():
    raw = pd.DataFrame(
        [
            make_row("2026-08-19 09:30:00", bid1_volume=200_000, ask1_volume=200_000),
            make_row("2026-08-19 09:30:30", bid1_volume=100, ask1_volume=300),
            make_row("2026-08-19 11:30:00", bid1_volume=100, ask1_volume=300),
        ]
    )
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", raw)
    ask_px = np.array([10.01, 10.02, 10.03, 10.04, 10.05])
    bid_px = np.array([9.99, 9.98, 9.97, 9.96, 9.95])
    ask_v = np.array([300, 100, 100, 100, 100], dtype=float)
    bid_v = np.array([100, 100, 100, 100, 100], dtype=float)
    q10 = field_defs.IMPACT_NOTIONAL_10W
    thin_buy = (_walk_vwap(ask_px, ask_v, q10) - 10.01) / 10.01
    thin_sell = (9.99 - _walk_vwap(bid_px, bid_v, q10)) / 9.99
    assert np.isclose(row["ob_buy_slip_10w_tw"], thin_buy)
    assert np.isclose(row["ob_sell_slip_10w_tw"], thin_sell)
    assert row["ob_buy_slip_10w_tw"] > 1e-6


def test_buy_slip_nan_when_fifth_ask_price_missing_and_book_too_thin():
    raw = continuous_sample()
    raw["a5"] = 0.0
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", raw)
    assert not np.isfinite(row["ob_buy_slip_10w_tw"])
    assert not np.isfinite(row["ob_buy_slip_50w_tw"])
    assert np.isfinite(row["ob_sell_slip_10w_tw"])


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

    row = compute_morning_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isclose(row["ob_bbo_imb_tw"], 1.0)
    assert np.isclose(row["ob_book5_imb_tw"], 1.0)
    assert np.isclose(row["ob_book5_imb_last"], 1.0)
    assert np.isclose(row["ob_book5_amt_imb_tw"], 1.0)
    assert np.isclose(row["ob_top1_depth_share_tw"], 300.0 / 700.0)
    assert not np.isfinite(row["ob_rel_spread_tw"])
    assert not np.isfinite(row["ob_spread_x_depth_tw"])
    assert not np.isfinite(row["ob_bid_avg_price_lvl_tw"])
    assert not np.isfinite(row["ob_ask_avg_price_lvl_tw"])
    assert not np.isfinite(row["ob_microprice_dev_tw"])
    assert not np.isfinite(row["ob_wmid15_dev_tw"])
    assert np.isfinite(row["ob_book5_amt_log_tw"])
    assert np.isfinite(row["ob_book5_amt_log_ratio_tw"])
    assert not np.isfinite(row["ob_buy_slip_10w_tw"])
    assert not np.isfinite(row["ob_buy_slip_50w_tw"])
    assert np.isfinite(row["ob_sell_slip_10w_tw"])
    assert np.isfinite(row["ob_sell_slip_50w_tw"])


def test_kept_auction_fields():
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", sample_auction_day())
    assert np.isclose(row["auc_px_ret_pre20"], 10.02 / 10.00 - 1.0)
    assert np.isclose(row["auc_px_range_pre20"], (10.06 - 10.00) / 10.00)
    assert np.isclose(row["auc_px_rev_up"], (10.06 - 10.02) / 10.00)
    assert np.isclose(row["auc_px_ret_2025"], 10.08 / 10.02 - 1.0)
    assert np.isclose(row["auc_unmatch_imb_2025"], 80.0 / 2800.0)
    assert np.isclose(row["auc_open_vol_share_am"], 2800.0 / 10000.0)
    assert "auc_px_rev_dn" not in row
    assert "auc_bid_add_rate_pre20" not in row


def test_cyb_open_uses_indicative_a1_not_continuous():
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
        make_call_row("2026-08-19 09:25:00", indicative=10.08, matched=2800, unmatch_bid=80),
        make_open_row("2026-08-19 09:31:00", price=10.50, last_volume=500, cum_volume=5000),
        make_open_row("2026-08-19 11:30:00", price=10.20, last_volume=100, cum_volume=10000),
    ]
    row = compute_morning_fields.compute_stock_fields("SZSE.300001", pd.DataFrame(rows))
    assert np.isclose(row["auc_px_ret_2025"], 10.08 / 10.02 - 1.0)
    assert np.isclose(row["auc_unmatch_imb_2025"], 80.0 / 2800.0)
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
    row = compute_morning_fields.compute_stock_fields("SZSE.000001", raw)
    assert np.isnan(row["auc_px_ret_2025"])
    assert np.isnan(row["auc_open_vol_share_am"])


def test_compute_day_drops_afternoon_and_writes_code(tmp_path):
    raw = pd.concat(
        [
            sample_auction_day(),
            pd.DataFrame(
                [
                    make_open_row(
                        "2026-08-19 13:05:00",
                        price=11.00,
                        last_volume=9_999,
                        cum_volume=99_999,
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    path = tmp_path / "sz_daily_20260819.fea"
    raw.to_feather(path)
    fields = compute_morning_fields.compute_day(path)
    row = fields.iloc[0]
    assert list(fields.columns) == ["code"] + field_defs.FEATURE_NAMES
    assert row["code"] == "szse.000001"
    assert np.isclose(row["auc_open_vol_share_am"], 2800.0 / 10000.0)


def test_resolve_tick_path_prefers_morning_panel(tmp_path):
    morning = tmp_path / "sz_morning_20260819.fea"
    daily = tmp_path / "sz_daily_20260819.fea"
    morning.touch()
    daily.touch()
    assert compute_morning_fields.resolve_tick_path(tmp_path, "20260819") == morning
    morning.unlink()
    assert compute_morning_fields.resolve_tick_path(tmp_path, "20260819") == daily


def test_parse_yyyymmdd_accepts_dash_or_compact():
    assert compute_morning_fields.parse_yyyymmdd("20260819") == "20260819"
    assert compute_morning_fields.parse_yyyymmdd("2026-08-19") == "20260819"
