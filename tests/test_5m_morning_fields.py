from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "5m" / "morning_v1"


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
    SCRIPT_DIR, "compute_morning_fields.py", "morning_v1"
)


def make_bars(code: str = "SZSE.000001") -> pd.DataFrame:
    rows = []
    close = 10.0
    for index, clock in enumerate(field_defs.MORNING_CLOCKS):
        hour, minute = map(int, clock.split(":"))
        stamp = datetime(2026, 8, 17, hour, minute)
        open_px = close
        high = open_px + 0.05 + (0.20 if index == 4 else 0.0)
        low = open_px - 0.04
        close = open_px + (0.02 if index < 6 else -0.01)
        volume = float(1000 + (index * 37) % 200 + (80 if close > open_px else 20))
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
    path = tmp_path / "sz_morning_20260817.fea"
    frame.to_feather(path)
    return path


def test_compute_fields_matches_manual_formulas(tmp_path):
    raw = make_bars()
    bars = compute_morning_fields.load_morning_bars(write_bars(tmp_path, raw))
    prev_close = pd.Series({"szse.000001": 9.8})
    fields = compute_morning_fields.compute_fields(bars, prev_close)
    row = fields.iloc[0]

    m_open = raw["open"].iloc[0]
    m_close = raw["close"].iloc[-1]
    m_high = raw["high"].max()
    m_low = raw["low"].min()
    m_volume = raw["volume"].sum()
    m_amount = raw["amount"].sum()
    clocks = pd.to_datetime(raw["created_at"]).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M")
    close_10 = raw.loc[clocks == "10:00", "close"].iloc[0]
    close_11 = raw.loc[clocks == "11:00", "close"].iloc[0]

    assert list(fields.columns) == ["code"] + field_defs.FEATURE_NAMES
    assert "m_gap_fill" not in fields.columns
    assert "m_overnight_vs_am" not in fields.columns
    assert "m_high_time" not in fields.columns
    assert row["code"] == "szse.000001"
    assert np.isclose(row["m_kmid"], (m_close - 9.8) / 9.8)
    assert np.isclose(row["m_klen"], (m_high - m_low) / m_open)
    assert np.isclose(row["m_gap_open"], m_open / 9.8 - 1)
    assert np.isclose(row["m_ret_open30"], close_10 / m_open - 1)
    assert np.isclose(row["m_ret_close30"], m_close / close_11 - 1)
    assert np.isclose(row["m_vwap_dev"], m_close / (m_amount / m_volume) - 1)
    close15_mask = clocks >= "11:20"
    assert np.isclose(row["m_vol_close15_share"], raw.loc[close15_mask, "volume"].sum() / m_volume)
    assert np.isfinite(row["m_realized_vol"])
    assert np.isfinite(row["m_corr_pv"])
    assert 0.0 < row["m_vol_open30_share"] < 1.0
    assert 0.0 < row["m_vol_close15_share"] < 1.0


def test_gap_fill_is_not_written(tmp_path):
    raw = make_bars()
    bars = compute_morning_fields.load_morning_bars(write_bars(tmp_path, raw))
    prev_close = pd.Series({"szse.000001": float(raw["open"].iloc[0])})
    row = compute_morning_fields.compute_fields(bars, prev_close).iloc[0]
    assert "m_gap_fill" not in row.index
    assert np.isclose(row["m_gap_open"], 0.0)


def test_afternoon_bars_are_ignored(tmp_path):
    raw = make_bars()
    extra = raw.iloc[[-1]].copy()
    extra["created_at"] = pd.Timestamp("2026-08-17 13:05", tz="Asia/Shanghai")
    extra["close"] = 999.0
    extra["high"] = 999.0
    extra["volume"] = 1_000_000_000
    combined = pd.concat([raw, extra], ignore_index=True)
    bars = compute_morning_fields.load_morning_bars(write_bars(tmp_path, combined))
    assert len(bars) == 24
    assert bars["close"].max() < 100
    assert (bars["clock"] == "13:05").sum() == 0


def test_daily_panel_is_preferred_over_provisional_morning_panel(tmp_path):
    morning = tmp_path / "sz_morning_20260817.fea"
    daily = tmp_path / "sz_daily_20260817.fea"
    morning.touch()
    daily.touch()

    assert compute_morning_fields.resolve_bar_path(tmp_path, "20260817") == daily

    daily.unlink()
    assert compute_morning_fields.resolve_bar_path(tmp_path, "20260817") == morning


def test_parse_yyyymmdd_accepts_dash_or_compact():
    assert compute_morning_fields.parse_yyyymmdd("20260817") == "20260817"
    assert compute_morning_fields.parse_yyyymmdd("2026-08-17") == "20260817"


def test_batch_name_and_layout():
    assert field_defs.BATCH_NAME == "5m/morning_v1"
    assert field_defs.FIELD_ROOT.endswith("/5m/morning_v1")
    assert field_defs.MORNING_DIR.endswith("/morning")
    assert len(field_defs.FEATURE_NAMES) == 14
    assert "m_gap_fill" not in field_defs.FEATURE_NAMES
    assert "m_overnight_vs_am" not in field_defs.FEATURE_NAMES
    assert "m_high_time" not in field_defs.FEATURE_NAMES
    assert "m_vol_close15_share" in field_defs.FEATURE_NAMES
    assert field_defs.CLOSE15_CLOCKS == {"11:20", "11:25", "11:30"}
