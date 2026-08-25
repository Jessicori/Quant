"""训练标签：截面 MAD 截断后再 zscore。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mresearch"))
from scripts.data import k_made_normalize, normalize_label_series  # noqa: E402


def test_mad_clip_caps_limit_up_like_outlier() -> None:
    body = np.linspace(-0.02, 0.02, 201)
    y = pd.Series(np.concatenate([body, [0.20]]))
    clipped = k_made_normalize(y, k=5.0)
    assert float(clipped.max()) < 0.20
    assert float(clipped.iloc[-1]) == float(clipped.max())


def test_normalize_label_shrinks_outlier_z() -> None:
    body = np.linspace(-0.02, 0.02, 201)
    y = pd.Series(np.concatenate([body, [0.20]]))
    raw_z = (y - y.mean()) / y.std()
    mad_z = normalize_label_series(y, k=5.0)
    assert float(np.nanmax(np.abs(mad_z))) < float(np.nanmax(np.abs(raw_z)))


def test_normalize_label_zero_variance() -> None:
    y = pd.Series([0.01, 0.01, 0.01])
    out = normalize_label_series(y, k=5.0)
    assert np.allclose(out.values, 0.0)
