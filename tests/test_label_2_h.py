"""label_2_h: compound label_2 with skip-NaN window and endpoint push."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

QUANT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUANT_ROOT / "label"))
import compute_label_2_h as clh  # noqa: E402


def test_start_nan_stays_nan() -> None:
    y = np.array([np.nan, 0.01, 0.02, 0.03, 0.04], dtype=float)
    out = clh.compound_horizon(y, 3)
    assert not np.isfinite(out[0])
    assert np.isfinite(out[1])
    assert abs(out[1] - ((1.01 * 1.02 * 1.03) - 1.0)) < 1e-12


def test_inner_nan_skipped_as_zero() -> None:
    y = np.array([0.10, np.nan, 0.05, 0.02, 0.01], dtype=float)
    out = clh.compound_horizon(y, 3)
    # window [0.10, nan, 0.05]; skip nan → 1.10 * 1.05 - 1
    assert abs(out[0] - (1.10 * 1.05 - 1.0)) < 1e-12
    assert np.isfinite(out[0])


def test_end_nan_pushes_to_next_finite() -> None:
    y = np.array([0.10, 0.05, np.nan, 0.20, 0.01], dtype=float)
    out = clh.compound_horizon(y, 3)
    # planned end y[2] is NaN → multiply next finite y[3]=0.20
    expected = 1.10 * 1.05 * 1.20 - 1.0
    assert abs(out[0] - expected) < 1e-12


def test_end_nan_with_no_later_finite_is_nan() -> None:
    y = np.array([0.10, 0.05, np.nan], dtype=float)
    out = clh.compound_horizon(y, 3)
    assert not np.isfinite(out[0])


def test_short_calendar_is_nan() -> None:
    y = np.array([0.10, 0.05], dtype=float)
    out = clh.compound_horizon(y, 3)
    assert len(out) == 2
    assert not np.isfinite(out).any()


def test_horizon_long_table_aligns_calendar() -> None:
    src = pd.DataFrame(
        {
            "date": ["20210104", "20210105", "20210106", "20210107", "20210108"],
            "code": ["sz.000001"] * 5,
            "y": [0.01, 0.02, np.nan, 0.03, 0.04],
        }
    )
    out = clh.horizon_long_table(src, 3).set_index("date")["y"]
    assert not np.isfinite(out.loc["20210107"])  # no D+H-1
    assert not np.isfinite(out.loc["20210108"])
    expected = 1.01 * 1.02 * 1.03 - 1.0  # end 20210106 NaN → push 20210107
    assert abs(float(out.loc["20210104"]) - expected) < 1e-12
