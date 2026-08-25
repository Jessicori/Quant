from __future__ import annotations

import importlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "5m_daily_v2" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
compute_daily_fields = importlib.import_module("compute_daily_fields")
field_defs = importlib.import_module("field_defs")


def make_bars(code: str = "SZSE.000001") -> pd.DataFrame:
    rows = []
    close = 10.0
    for index, clock in enumerate(field_defs.SESSION_CLOCKS):
        hour, minute = map(int, clock.split(":"))
        stamp = datetime(2026, 8, 20, hour, minute)
        open_px = close
        # Deterministic path: early up shock, late down shock, volume spike on up bar.
        if index == 5:
            close = open_px * 1.03
            volume = 5000.0
        elif index == 40:
            close = open_px * 0.97
            volume = 800.0
        elif index % 3 == 0:
            close = open_px * 1.002
            volume = 200.0
        else:
            close = open_px * 0.999
            volume = 150.0
        high = max(open_px, close) * 1.001
        low = min(open_px, close) * 0.999
        amount = volume * (open_px + close) / 2.0
        rows.append(
            {
                "symbol": code,
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "amount": amount,
                "created_at": pd.Timestamp(stamp, tz="Asia/Shanghai"),
            }
        )
    return pd.DataFrame(rows)


def write_bars(tmp_path: Path, frame: pd.DataFrame) -> Path:
    path = tmp_path / "sz_daily_20260820.fea"
    frame.to_feather(path)
    return path


def test_feature_names_are_unique_vs_daily_v1_and_banned_bs5m():
    names = set(field_defs.FEATURE_NAMES)
    assert all(n.startswith("d2_") for n in names)
    banned = {
        "d_corr_pv",
        "d_realized_vol",
        "d_pm_ret",
        "d_vol_am_share",
        "vol_up_ratio",
        "max_bar_ret",
        "ret_1d",
        "amihud_1d",
        "gap_open",
    }
    assert names.isdisjoint(banned)
    assert len(field_defs.FEATURE_NAMES) == 16


def test_compute_fields_basic_properties(tmp_path):
    raw = make_bars()
    bars = compute_daily_fields.load_session_bars(write_bars(tmp_path, raw))
    fields = compute_daily_fields.compute_fields(bars)
    row = fields.iloc[0]

    assert list(fields.columns) == ["code"] + field_defs.FEATURE_NAMES
    assert row["code"] == "szse.000001"
    assert 0.0 < row["d2_vol_up_ratio"] < 1.0
    assert 0.0 < row["d2_amt_up_ratio"] < 1.0
    assert -1.0 <= row["d2_vol_imbalance"] <= 1.0
    assert row["d2_max_abs_bar_ret"] >= abs(row["d2_min_bar_ret"]) - 1e-12
    assert row["d2_max_up_bar_ret"] > 0
    assert row["d2_min_bar_ret"] < 0
    assert np.isfinite(row["d2_signed_shock"])
    assert np.isfinite(row["d2_ret_skew_intra"])
    assert np.isfinite(row["d2_ret_kurt_intra"])
    assert 0.0 < row["d2_bar_up_share"] < 1.0
    assert 0.0 < row["d2_pos_ret_mass"] < 1.0
    assert 0.0 < row["d2_large_move_vol_share"] <= 1.0
    assert np.isfinite(row["d2_ret_autocorr1"]) or np.isnan(row["d2_ret_autocorr1"])


def test_morning_panel_rejected(tmp_path):
    (tmp_path / "sz_morning_20260820.fea").touch()
    assert compute_daily_fields.resolve_bar_path(tmp_path, "20260820") is None
    daily = tmp_path / "sz_daily_20260820.fea"
    daily.touch()
    assert compute_daily_fields.resolve_bar_path(tmp_path, "20260820") == daily


def test_session_clocks():
    assert len(field_defs.SESSION_CLOCKS) == 48
    assert field_defs.SESSION_CLOCKS[0] == "09:35"
    assert field_defs.SESSION_CLOCKS[-1] == "15:00"
