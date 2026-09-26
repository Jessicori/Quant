import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


def _load():
    path = Path(__file__).resolve().parents[1] / "factors" / "neutralize_features.py"
    spec = importlib.util.spec_from_file_location("neutralize_features", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


mod = _load()


def test_size_neutral_filename():
    assert (
        mod.size_neutral_filename("sz_22_20220101_20251231.fea")
        == "sz_M22_20220101_20251231.fea"
    )
    assert mod.size_neutral_filename("sz_22_20220104.fea") == "sz_M22_20220104.fea"
    with pytest.raises(ValueError):
        mod.size_neutral_filename("sz_M22_20220104.fea")


def test_to_feature_code_maps_field_codes():
    assert mod.to_feature_code("szse.000001") == "sz.000001"
    assert mod.to_feature_code("sz.000001") == "sz.000001"


def test_source_day_is_previous_trade_date():
    trade_dates = ["20211231", "20220104", "20220105"]
    assert mod.source_day_by_execution(["20220104"], trade_dates) == {
        "20220104": "20211231"
    }


def test_neutralize_uses_previous_source_day_market_cap(tmp_path: Path):
    fields = tmp_path / "daily"
    fields.mkdir()
    pd.DataFrame(
        {
            "code": ["szse.000001", "szse.000002", "szse.000004"],
            "f_mkt_cap": [100.0, 200.0, 400.0],
        }
    ).to_feather(fields / "20211231.fea")
    pd.DataFrame(
        {
            "code": ["szse.000001", "szse.000002", "szse.000004"],
            "f_mkt_cap": [1000.0, 2000.0, 4000.0],
        }
    ).to_feather(fields / "20220104.fea")

    trade_dates = ["20211231", "20220104"]
    log_mkt = mod.load_log_market_cap(["20220104"], trade_dates, fields)
    expected = np.log(np.array([100.0, 200.0, 400.0]))
    got = log_mkt.sort_values("code")["log_mkt"].to_numpy()
    assert np.allclose(got, expected)

    rng = np.random.default_rng(0)
    noise = rng.normal(scale=0.1, size=3)
    y = 3.0 + 2.0 * expected + noise
    frame = pd.DataFrame(
        {
            "date": ["20220104"] * 3,
            "code": ["sz.000001", "sz.000002", "sz.000004"],
            "F329": y.astype(np.float32),
        }
    )
    out = mod.neutralize_size(frame, log_mkt)
    x = torch.as_tensor(expected, dtype=torch.float64).view(1, -1)
    yy = torch.as_tensor(y, dtype=torch.float64).view(1, -1)
    residual = mod._NEUTRALIZE._apply(yy, x).numpy().ravel()
    assert np.allclose(out["F329"].to_numpy(), residual.astype(np.float32), atol=1e-6)
    assert abs(float(out["F329"].mean())) < 1e-5
