from __future__ import annotations

import importlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "5m_daily_v1" / "scripts"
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
        # Deterministic extremes: global high at bar 4, global low at bar 20,
        # volume peak at bar 40.
        high = open_px + 0.02 + (2.0 if index == 4 else 0.0)
        low = open_px - 0.02 - (2.0 if index == 20 else 0.0)
        if index < 24:
            close = open_px + 0.01
        else:
            close = open_px - 0.005
        volume = float(100 + index + (10_000 if index == 40 else 0))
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


def test_session_has_48_clocks():
    assert len(field_defs.SESSION_CLOCKS) == 48
    assert field_defs.SESSION_CLOCKS[0] == "09:35"
    assert field_defs.SESSION_CLOCKS[23] == "11:30"
    assert field_defs.SESSION_CLOCKS[24] == "13:05"
    assert field_defs.SESSION_CLOCKS[-1] == "15:00"


def test_feature_names_exclude_known_duplicates():
    names = set(field_defs.FEATURE_NAMES)
    banned = {
        "d_kmid",
        "d_klen",
        "d_kup",
        "d_klow",
        "d_ksft2",
        "d_gap_open",
        "d_gap_fill",
        "d_overnight_vs_day",
        "d_vwap_dev",
        "d_ret_open30",
        "d_vol_open30_share",
        "d_open30_vs_rest",
    }
    assert names.isdisjoint(banned)
    assert len(field_defs.FEATURE_NAMES) == 16


def test_compute_fields_matches_manual_formulas(tmp_path):
    raw = make_bars()
    bars = compute_daily_fields.load_session_bars(write_bars(tmp_path, raw))
    fields = compute_daily_fields.compute_fields(bars)
    row = fields.iloc[0]

    clocks = pd.to_datetime(raw["created_at"]).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M")
    d_open = raw["open"].iloc[0]
    close_1130 = raw.loc[clocks == "11:30", "close"].iloc[0]
    open_1305 = raw.loc[clocks == "13:05", "open"].iloc[0]
    close_1430 = raw.loc[clocks == "14:30", "close"].iloc[0]
    d_close = raw["close"].iloc[-1]
    d_volume = raw["volume"].sum()
    am_mask = clocks <= "11:30"
    close30_mask = clocks >= "14:35"

    am_ret = close_1130 / d_open - 1
    pm_ret = d_close / open_1305 - 1
    ret_close30 = d_close / close_1430 - 1
    prior_ret = close_1430 / d_open - 1

    assert list(fields.columns) == ["code"] + field_defs.FEATURE_NAMES
    assert row["code"] == "szse.000001"
    assert np.isclose(row["d_high_time"], 4 / 47)
    assert np.isclose(row["d_low_time"], 20 / 47)
    assert np.isclose(row["d_high_low_order"], 4 / 47 - 20 / 47)
    assert np.isclose(row["d_vol_peak_time"], 40 / 47)
    assert np.isclose(row["d_ret_close30"], ret_close30)
    assert np.isclose(row["d_close30_vs_prior"], ret_close30 - prior_ret)
    assert np.isclose(row["d_ret_lunch"], open_1305 / close_1130 - 1)
    assert np.isclose(row["d_pm_ret"], pm_ret)
    assert np.isclose(row["d_am_pm_ret_diff"], am_ret - pm_ret)
    assert np.isclose(row["d_pm_reversal"], am_ret * pm_ret)
    assert np.isclose(row["d_vol_close30_share"], raw.loc[close30_mask, "volume"].sum() / d_volume)
    assert np.isclose(row["d_vol_am_share"], raw.loc[am_mask, "volume"].sum() / d_volume)
    assert np.isfinite(row["d_realized_vol"])
    assert np.isfinite(row["d_rv_am_pm_ratio"])
    assert np.isfinite(row["d_corr_pv"])
    assert np.isfinite(row["d_range_am_pm_ratio"])


def test_only_session_clocks_are_kept(tmp_path):
    raw = make_bars()
    extra = raw.iloc[[-1]].copy()
    extra["created_at"] = pd.Timestamp("2026-08-20 12:00", tz="Asia/Shanghai")
    extra["close"] = 999.0
    extra["high"] = 999.0
    extra["volume"] = 1_000_000_000
    combined = pd.concat([raw, extra], ignore_index=True)
    bars = compute_daily_fields.load_session_bars(write_bars(tmp_path, combined))
    assert len(bars) == 48
    assert bars["close"].max() < 100
    assert (bars["clock"] == "12:00").sum() == 0


def test_morning_panel_is_not_accepted_as_daily_source(tmp_path):
    morning = tmp_path / "sz_morning_20260820.fea"
    morning.touch()
    assert compute_daily_fields.resolve_bar_path(tmp_path, "20260820") is None

    daily = tmp_path / "sz_daily_20260820.fea"
    daily.touch()
    assert compute_daily_fields.resolve_bar_path(tmp_path, "20260820") == daily


def test_parse_yyyymmdd_accepts_dash_or_compact():
    assert compute_daily_fields.parse_yyyymmdd("20260820") == "20260820"
    assert compute_daily_fields.parse_yyyymmdd("2026-08-20") == "20260820"
