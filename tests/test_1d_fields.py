from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "1d" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
compute_daily_fields = importlib.import_module("compute_daily_fields")
field_defs = importlib.import_module("field_defs")


def make_panel(days: int = 25) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=days, freq="D")
    rows = []
    for code, offset in [("SZ.000001", 0.0), ("SH.600000", 5.0)]:
        close = 10.0 + offset + np.arange(days, dtype=float) * 0.1
        rows.extend(
            {
                "date": date,
                "code": code,
                "open": value - 0.05,
                "high": value + 0.15,
                "low": value - 0.2,
                "close": value,
                "volume": 1000.0 + np.arange(days)[i] * 10.0 + offset,
                "amount": (1000.0 + np.arange(days)[i] * 10.0 + offset) * value,
            }
            for i, (date, value) in enumerate(zip(dates, close))
        )
    return pd.DataFrame(rows)


def test_compute_fields_has_catalogued_columns_and_warmup_nan():
    panel = make_panel()
    fields = compute_daily_fields.compute_fields(panel)

    assert list(fields.columns) == ["code", "date"] + field_defs.FEATURE_NAMES
    assert fields["code"].nunique() == 2
    for code_rows in fields.groupby("code", sort=False):
        code_frame = code_rows[1]
        assert code_frame["ret_1d"].iloc[0] != code_frame["ret_1d"].iloc[0]
        assert code_frame["ret_20d"].iloc[:20].isna().all()
        assert code_frame["ret_1d"].iloc[1] > 0


def test_future_rows_do_not_change_prior_field_values():
    panel = make_panel()
    baseline = compute_daily_fields.compute_fields(panel)
    changed = panel.copy()
    changed.loc[changed["date"] == changed["date"].max(), "close"] *= 100.0
    changed.loc[changed["date"] == changed["date"].max(), "high"] *= 100.0
    changed_fields = compute_daily_fields.compute_fields(changed)

    prior = baseline["date"] < baseline["date"].max()
    pd.testing.assert_frame_equal(
        baseline.loc[prior].reset_index(drop=True),
        changed_fields.loc[prior].reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_daily_panel_loader_normalizes_codes_and_dates(tmp_path):
    panel = make_panel(days=2)
    input_path = tmp_path / "20210101.csv"
    panel.loc[panel["date"] == pd.Timestamp("2021-01-01")].drop(columns="date").to_csv(
        input_path, index=False
    )

    loaded = compute_daily_fields.load_daily_panel(tmp_path)
    assert loaded["code"].tolist() == ["sh.600000", "sz.000001"]
    assert loaded["date"].dt.strftime("%Y%m%d").unique().tolist() == ["20210101"]


def test_write_daily_outputs_creates_one_file_per_date(tmp_path):
    pytest.importorskip("pyarrow")
    fields = compute_daily_fields.compute_fields(make_panel(days=3))
    written_days, stocks = compute_daily_fields.write_daily_outputs(fields, tmp_path)

    assert (written_days, stocks) == (3, 2)
    output = pd.read_feather(tmp_path / "20210102.fea")
    assert list(output.columns) == ["code"] + field_defs.FEATURE_NAMES
    assert len(output) == 2


def test_metadata_catalog_matches_canonical_feature_list():
    meta_dir = SCRIPT_DIR.parent / "meta"
    feature_list = json.loads((meta_dir / "feature_list.json").read_text())
    catalog = json.loads((meta_dir / "field_catalog.json").read_text())

    assert feature_list["feature_names"] == field_defs.FEATURE_NAMES
    assert set(catalog["fields"]) == set(field_defs.FEATURE_NAMES)
    assert all(
        entry["source_columns"] and entry["formula"]
        for entry in catalog["fields"].values()
    )

