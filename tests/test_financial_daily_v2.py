"""daily_v2 ratios. Does not rewrite daily_v1 tests or field files."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


V2_DIR = Path(__file__).parents[1] / "data" / "fields" / "financial" / "daily_v2"
V1_DIR = V2_DIR.parent / "daily_v1"


def _load(directory: Path, prefix: str):
    defs_spec = importlib.util.spec_from_file_location(f"{prefix}_defs", directory / "field_defs.py")
    defs = importlib.util.module_from_spec(defs_spec)
    sys.modules[f"{prefix}_defs"] = defs
    previous = sys.modules.get("field_defs")
    sys.modules["field_defs"] = defs
    try:
        defs_spec.loader.exec_module(defs)
        compute_spec = importlib.util.spec_from_file_location(f"{prefix}_compute", directory / "compute_daily_fields.py")
        compute = importlib.util.module_from_spec(compute_spec)
        sys.modules[f"{prefix}_compute"] = compute
        compute_spec.loader.exec_module(compute)
    finally:
        if previous is not None:
            sys.modules["field_defs"] = previous
        else:
            sys.modules.pop("field_defs", None)
    return compute, defs


compute, field_defs = _load(V2_DIR, "fin_daily_v2")
_, v1_defs = _load(V1_DIR, "fin_daily_v1_guard")


def _row(code, st, rp, actual, **values):
    row = {"code": code, "st": str(st), "rp": rp, "ann": actual, "actual": actual}
    row.update(values)
    return row


def _income_rows(code, scale_by_year):
    rows = []
    for year, scale in scale_by_year.items():
        sqs = [10 * scale, 20 * scale, 30 * scale, 40 * scale]
        ytds = np.cumsum(sqs)
        rps = [f"{year}0331", f"{year}0630", f"{year}0930", f"{year}1231"]
        anns = [f"{year}0430", f"{year}0831", f"{year}1031", f"{year + 1}0331"]
        for rp, ytd, sq, actual in zip(rps, ytds, sqs, anns):
            rows.append(
                _row(
                    code, 1, rp, actual,
                    TOT_OPERA_REV=ytd, OPERA_REV=ytd, LESS_OPERA_COST=ytd * 0.6,
                    NET_PRO_EXCL_MIN_INT_INC=ytd / 10,
                    NET_PRO_INCL_MIN_INT_INC=ytd / 9,
                    NET_PRO_AFTER_DED_NR_GL=ytd / 12,
                    rev=ytd, sales=ytd, cogs=ytd * 0.6,
                    np_parent=ytd / 10, np_all=ytd / 9, np_deducted=ytd / 12,
                )
            )
            rows.append(
                _row(
                    code, 2, rp, actual,
                    TOT_OPERA_REV=sq, OPERA_REV=sq, LESS_OPERA_COST=sq * 0.6,
                    NET_PRO_EXCL_MIN_INT_INC=sq / 10,
                    NET_PRO_INCL_MIN_INT_INC=sq / 9,
                    NET_PRO_AFTER_DED_NR_GL=np.nan,
                    rev=sq, sales=sq, cogs=sq * 0.6,
                    np_parent=sq / 10, np_all=sq / 9, np_deducted=np.nan,
                )
            )
    return pd.DataFrame(rows)


def _balance_rows(code, scale_by_year, comp="1"):
    rows = []
    for year in scale_by_year:
        for i, (rp, actual) in enumerate(
            (
                (f"{year}0331", f"{year}0430"),
                (f"{year}0630", f"{year}0831"),
                (f"{year}0930", f"{year}1031"),
                (f"{year}1231", f"{year + 1}0331"),
            )
        ):
            eq = 1000.0 + 100 * i
            rows.append(
                _row(
                    code, 1, rp, actual,
                    COMP_TYPE_CODE=float(comp),
                    TOTAL_ASSETS=eq * 2, TOTAL_LIAB=eq,
                    TOT_SHARE_EQUITY_EXCL_MIN_INT=eq,
                    ST_BORROWING=100.0, ST_BONDS_PAYABLE=np.nan,
                    LT_LOAN=200.0, BONDS_PAYABLE=np.nan,
                    NONCUR_LIAB_DUE_WITHIN_1Y=50.0,
                )
            )
    return pd.DataFrame(rows)


def _panels(code, scale_by_year, comp="1"):
    return {
        "income": _income_rows(code, scale_by_year),
        "cash": pd.DataFrame(columns=["code", "st", "rp", "ann", "actual"]),
        "balance": _balance_rows(code, scale_by_year, comp),
        "equity": pd.DataFrame([{"code": code, "change_date": "20200101", "TOT_SHARE": 100.0}]),
    }


def test_v1_column_set_unchanged():
    assert len(v1_defs.FEATURE_NAMES) == 36
    assert "f_npm" not in v1_defs.FEATURE_NAMES
    assert field_defs.FEATURE_NAMES[:4] == ["f_npm", "f_roe_chg", "f_gpm_chg", "f_ato_chg"]
    assert "f_ato" not in field_defs.FEATURE_NAMES
    assert "f_fcfp" not in field_defs.FEATURE_NAMES


def test_levels_changes_and_acceleration():
    code = "szse.000333"
    scale = {2023: 1.0, 2024: 1.1, 2025: 1.2}
    prices = pd.DataFrame({"code": [code], "close": [10.0]})
    row = compute.compute_fields_asof(_panels(code, scale), "20250831", prices).set_index("code").loc[code]

    ttm_rev = 24 + 12 + 44 + 33  # 113
    ttm_rev_ly = 22 + 11 + 40 + 30  # 103
    yoy = (ttm_rev - ttm_rev_ly) / ttm_rev_ly
    assert np.isclose(row["f_npm"], 0.1)
    assert np.isclose(row["f_nr_share"], (1 / 10 - 1 / 12) / (1 / 10))
    assert np.isclose(row["f_gp_yoy"], yoy)
    assert np.isclose(row["f_gpm_chg"], 0.0)
    assert np.isclose(row["f_roe_chg"], yoy)
    assert np.isclose(row["f_ato_chg"], yoy)
    assert np.isclose(row["f_eq_yoy"], 0.0)
    assert np.isclose(row["f_da_chg"], 0.0)
    assert np.isclose(row["f_ibd_ta"], 350 / 2200)
    assert np.isclose(row["f_np_sq_yoy_acc"], 0.0)
    assert np.isclose(row["f_np_ded_sq_yoy_acc"], 0.0)
    assert np.isnan(row["f_sue_rev"])
    assert list(compute.compute_fields_asof(_panels(code, scale), "20250831", prices).columns) == [
        "code", *field_defs.FEATURE_NAMES
    ]


def test_sue_and_asset_vol():
    code = "szse.000333"
    prices = pd.DataFrame({"code": [code], "close": [10.0]})
    flat = compute.compute_fields_asof(
        _panels(code, {2021: 1.0, 2022: 1.0, 2023: 1.0, 2024: 1.0, 2025: 1.0}),
        "20250831",
        prices,
    ).set_index("code").loc[code]
    assert np.isclose(flat["f_asset_yoy_vol"], 0.0)
    assert np.isclose(flat["f_roe_chg"], 0.0)

    growing = compute.compute_fields_asof(
        _panels(code, {2022: 1.0, 2023: 1.1, 2024: 1.2, 2025: 1.3}),
        "20250831",
        prices,
    ).set_index("code").loc[code]
    hist_u = np.array([1.0, 4, 3, 2, 1, 4, 3, 2])
    assert np.isclose(growing["f_sue_rev"], 2.0 / hist_u.std(ddof=1))
    assert np.isclose(growing["f_sue_np_ded"], growing["f_sue_rev"])


def test_ibd_blank_for_non_industrial():
    code = "szse.000001"
    prices = pd.DataFrame({"code": [code], "close": [10.0]})
    row = compute.compute_fields_asof(
        _panels(code, {2023: 1.0, 2024: 1.1}, comp="4"),
        "20250415",
        prices,
    ).set_index("code").loc[code]
    assert np.isnan(row["f_ibd_ta"])
    assert np.isclose(row["f_da_chg"], 0.0)
