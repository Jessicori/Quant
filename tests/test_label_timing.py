"""Price provenance, maturity states and unchanged label values."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "label"))
import compute_label_2 as cl2
import compute_label_3 as cl3
from timing import TimingBuilder, at, label_2_schedule, read_timing, validate_timing

CAL = pd.bdate_range("2024-01-02", periods=30).strftime("%Y%m%d").tolist()


def write_day(root, day, values):
    rows = [{"symbol": "SZSE." + code, "open": price,
             "created_at": at(day, hhmm)} for code, price, hhmm in values]
    if not rows:
        rows = [{"symbol": "SZSE.999999", "open": 1.0, "created_at": at(day, 1305)}]
    cl2.write_fea(pd.DataFrame(rows), root / f"sz_daily_{day}.fea")


def builder(tmp_path, *, end=None, skip_adjust=True, delay=None):
    return TimingBuilder(CAL, end or CAL[-1], five_m_dir=tmp_path / "5m",
                         adj_dir=tmp_path / "adj", skip_adjust=skip_adjust,
                         availability_delay=delay)


def test_label2_calendar_weekend_holiday():
    cal = ["20240927", "20240930", "20241008", "20241009"]
    got = label_2_schedule(cal, cal)
    assert got.iloc[0].planned_exit_at == at("20240930")
    assert got.iloc[1].planned_exit_at == at("20241008")
    assert got.iloc[-1].status == "calendar_exhausted"
    with pytest.raises(ValueError):
        label_2_schedule(["20241001"], cal)


def test_price_provenance_preserves_first_non_null_and_invalid_exact():
    bars = pd.DataFrame({"code": ["a", "a", "a", "b", "b", "c"],
                         "hhmm": [1305, 1310, 1315, 1305, 1310, 1305],
                         "open": [np.nan, 11, 12, 0, 9, 7]})
    got = cl2.extract_1300_observations(bars)
    assert got.loc["a", "bar_hhmm"] == 1310
    assert got.loc["a", "p_entry"] == 11
    assert np.isnan(got.loc["b", "p_entry"])  # zero exact must NOT fall back
    assert not got.loc["c", "fallback"]


def test_label2_fallback_times_reconciliation_and_strict_reader(tmp_path):
    write_day(tmp_path / "5m", CAL[0], [("000001", 10, 1310)])
    write_day(tmp_path / "5m", CAL[1], [("000001", 11, 1340)])
    ref = pd.DataFrame({"date": [CAL[0]], "code": ["sz.000001"], "y": [0.1]})
    b = builder(tmp_path)
    got = b.build(CAL[0], "label_2", reference=ref)
    row = got.iloc[0]
    assert row.entry_at == at(CAL[0], 1310)
    assert row.actual_exit_at == at(CAL[1], 1340)
    assert row.value_match and row.timing_reliable
    assert pd.isna(row.label_available_at)
    path = tmp_path / "times.fea"
    cl2.write_fea(got, path)
    pd.testing.assert_frame_equal(read_timing(path), got)
    with pytest.raises(ValueError, match="cannot train"):
        read_timing(path, require_available=True)
    assumed = builder(tmp_path, delay="1D").build(CAL[0], "label_2", reference=ref)
    assert assumed.iloc[0].label_available_at == at(CAL[1], 1340) + pd.Timedelta("1D")
    cl2.write_fea(assumed, path)
    read_timing(path, require_available=True)
    ref["y"] = 0.9
    mismatch = b.build(CAL[0], "label_2", reference=ref).iloc[0]
    assert not mismatch.value_match and not mismatch.timing_reliable


def test_label3_actual_dates_and_values_match_legacy(tmp_path):
    five = tmp_path / "5m"
    write_day(five, CAL[0], [("000001", 10, 1305), ("000002", 20, 1305),
                            ("000003", 30, 1305), ("000004", 40, 1305)])
    for day in CAL[21:]:
        values = [("000001", 11, 1305)]
        if day == CAL[22]:
            values += [("000002", 24, 1305)]
        if day == CAL[24]:
            values += [("000003", 33, 1330)]
        write_day(five, day, values)
    cl3.process_date(CAL[0], CAL, five_m_dir=five, adj_dir=tmp_path / "adj",
                     out_dir=tmp_path / "old", skip_adjust=True)
    ref = cl2._read_table(tmp_path / "old" / f"{CAL[0]}.fea").to_pandas()
    ref["date"] = CAL[0]
    got = builder(tmp_path).build(CAL[0], "label_3", reference=ref).set_index("code")
    assert got.value_match.all()
    assert got.loc["sz.000001", "actual_exit_at"] == at(CAL[21])
    assert got.loc["sz.000002", "actual_exit_at"] == at(CAL[22])
    assert got.loc["sz.000003", "actual_exit_at"] == at(CAL[24], 1330)
    assert got.loc["sz.000004", "status"] == "no_exit_price"
    assert pd.isna(got.loc["sz.000004", "actual_exit_at"])
    assert got.loc["sz.000002", "status"] == "realized_extended"


def test_pending_calendar_exhausted_and_missing_source_differ(tmp_path):
    write_day(tmp_path / "5m", CAL[0], [("000001", 10, 1305)])
    got = builder(tmp_path, end=CAL[10]).build(CAL[0], "label_3")
    assert got.iloc[0].status == "pending"
    # A planned date outside calendar coverage is not proof of immaturity.
    short = TimingBuilder(CAL[:10], CAL[9], five_m_dir=tmp_path / "5m", skip_adjust=True)
    assert short.build(CAL[0], "label_3").iloc[0].status == "calendar_exhausted"
    assert builder(tmp_path).build(CAL[0], "label_3").iloc[0].status == "missing_exit_source"
    with pytest.raises(ValueError, match="observed calendar"):
        builder(tmp_path, end=CAL[0]).build(CAL[1], "label_2")


def test_source_gap_and_adjustment_fallback_cannot_be_reliable(tmp_path):
    five = tmp_path / "5m"
    write_day(five, CAL[0], [("000001", 10, 1305)])
    write_day(five, CAL[21], [])
    # Entire T+22 file missing, T+23 has a price. Legacy skips the gap.
    write_day(five, CAL[23], [("000001", 12, 1305)])
    row = builder(tmp_path).build(CAL[0], "label_3").set_index("code").loc["sz.000001"]
    assert row.status == "realized_with_source_gap"
    assert not row.timing_reliable and np.isclose(row.y_reconstructed, 0.2)
    write_day(five, CAL[1], [("000001", 11, 1305)])
    row = builder(tmp_path, skip_adjust=False).build(CAL[0], "label_2").iloc[0]
    assert row.status == "realized_with_adjustment_fallback"
    assert not row.timing_reliable


def test_adjusted_value_and_invalid_entry(tmp_path):
    five, adj = tmp_path / "5m", tmp_path / "adj"
    write_day(five, CAL[0], [("000001", 10, 1305), ("000002", 0, 1305)])
    write_day(five, CAL[1], [("000001", 11, 1305), ("000002", 12, 1305)])
    for day, factor in [(CAL[0], 2), (CAL[1], 3)]:
        cl2.write_fea(pd.DataFrame({"symbol": ["SZSE.000001"], "adj_factor_bwd_acc": [factor]}),
                      adj / f"sz_daily_{day}.fea")
    got = builder(tmp_path, skip_adjust=False).build(CAL[0], "label_2").set_index("code")
    assert np.isclose(got.loc["sz.000001", "y_reconstructed"], 0.65)
    assert got.loc["sz.000001", "timing_reliable"]
    assert got.loc["sz.000002", "status"] == "invalid_entry_price"
    with pytest.raises(ValueError, match="unique"):
        validate_timing(pd.concat([got.reset_index(), got.reset_index()]))


def test_no_known_codes_is_explicit_error(tmp_path):
    with pytest.raises(ValueError, match="no identifiable codes"):
        builder(tmp_path).build(CAL[0], "label_2")


def test_find_sell_dates_compatibility():
    px = {CAL[21]: pd.Series({"a": 11.0}), CAL[23]: pd.Series({"b": 22.0})}
    old = cl3.find_sell_prices(px, CAL, CAL[0], ["a", "b", "c"])
    new = cl3.find_sell_prices(px, CAL, CAL[0], ["a", "b", "c"], return_dates=True)
    pd.testing.assert_series_equal(old, new.p_sell)
    assert new.loc["b", "actual_exit_date"] == CAL[23]
    assert pd.isna(new.loc["c", "actual_exit_date"])


def test_reference_finite_but_reconstruction_missing_is_rejected(tmp_path):
    write_day(tmp_path / "5m", CAL[0], [("000001", 10, 1305)])
    ref = pd.DataFrame({"date": [CAL[0]], "code": ["sz.000001"], "y": [0.1]})
    got = builder(tmp_path, end=CAL[0], delay="1D").build(CAL[0], "label_2", reference=ref)
    path = tmp_path / "times.fea"
    cl2.write_fea(got, path)
    with pytest.raises(ValueError, match="cannot train"):
        read_timing(path, require_available=True)


def test_availability_cannot_precede_selected_bar(tmp_path):
    write_day(tmp_path / "5m", CAL[0], [("000001", 10, 1305)])
    write_day(tmp_path / "5m", CAL[1], [("000001", 11, 1305)])
    got = builder(tmp_path, delay="0s").build(CAL[0], "label_2")
    got.loc[0, "label_available_at"] = at(CAL[1], 1300)
    with pytest.raises(ValueError, match="availability"):
        validate_timing(got)
    with pytest.raises(ValueError, match="non-negative"):
        builder(tmp_path, delay="-1s")


def test_timing_cli_output_is_isolated_and_has_source_fingerprints(tmp_path):
    import json
    import os
    import subprocess
    write_day(tmp_path / "5m", CAL[0], [("000001", 10, 1305)])
    write_day(tmp_path / "5m", CAL[1], [("000001", 11, 1305)])
    calendar = tmp_path / "calendar.json"
    calendar.write_text(json.dumps({"dates": CAL}))
    out = tmp_path / "timing"
    cmd = [sys.executable, str(ROOT / "label" / "timing.py"), "--label", "label_2",
           "--dates", CAL[0], "--observation-end", CAL[1], "--out-dir", str(out),
           "--calendar", str(calendar), "--five-m-dir", str(tmp_path / "5m"), "--skip-adjust"]
    result = subprocess.run(cmd, capture_output=True, text=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert str(ROOT / "label" / "timing.py") in manifest["sources"]
    original = (out / f"{CAL[0]}.fea").read_bytes()
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode != 0
    assert (out / f"{CAL[0]}.fea").read_bytes() == original
