from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "financial" / "daily_v1"


def _load_batch():
    defs_spec = importlib.util.spec_from_file_location(
        "fin_daily_v1_field_defs", SCRIPT_DIR / "field_defs.py"
    )
    defs = importlib.util.module_from_spec(defs_spec)
    sys.modules["fin_daily_v1_field_defs"] = defs
    previous = sys.modules.get("field_defs")
    sys.modules["field_defs"] = defs
    try:
        defs_spec.loader.exec_module(defs)
        compute_spec = importlib.util.spec_from_file_location(
            "fin_daily_v1_compute", SCRIPT_DIR / "compute_daily_fields.py"
        )
        compute = importlib.util.module_from_spec(compute_spec)
        sys.modules["fin_daily_v1_compute"] = compute
        compute_spec.loader.exec_module(compute)
    finally:
        if previous is not None:
            sys.modules["field_defs"] = previous
        else:
            sys.modules.pop("field_defs", None)
    return compute, defs


compute, field_defs = _load_batch()


def _stmt(code, st, rp, actual, **values):
    row = {
        "code": code,
        "st": str(st),
        "rp": rp,
        "ann": actual,
        "actual": actual,
    }
    row.update(values)
    return row


def test_period_helpers():
    assert field_defs.prev_period("20250630") == "20250331"
    assert field_defs.prev_period("20250331") == "20241231"
    assert field_defs.yoy_period("20250630") == "20240630"
    assert field_defs.to_field_code("000001.SZ") == "szse.000001"
    assert field_defs.to_field_code("SZSE.000333") == "szse.000333"
    assert len(field_defs.FEATURE_NAMES) == 39


def test_sq_ttm_yoy_and_h1_proxy():
    code = "szse.000333"
    # Eight consecutive quarters of revenue YTD, Q = 10,20,30,40 pattern.
    # Q1 ytd=10, H1=30, 9M=60, FY=100 each year (sq = 10,20,30,40).
    rows = []
    for year, scale in ((2023, 1.0), (2024, 1.1), (2025, 1.2)):
        q1, h1, q3, fy = 10 * scale, 30 * scale, 60 * scale, 100 * scale
        for rp, ytd, actual in (
            (f"{year}0331", q1, f"{year}0430"),
            (f"{year}0630", h1, f"{year}0831"),
            (f"{year}0930", q3, f"{year}1031"),
            (f"{year}1231", fy, f"{year + 1}0331"),
        ):
            rows.append(
                _stmt(
                    code,
                    1,
                    rp,
                    actual,
                    rev=ytd,
                    np_parent=ytd / 10,
                    np_deducted=ytd / 12,
                    eps=ytd / 100,
                    ebit=ytd / 8,
                    TOT_OPERA_REV=ytd,
                    OPERA_REV=ytd,
                    NET_PRO_EXCL_MIN_INT_INC=ytd / 10,
                    NET_PRO_AFTER_DED_NR_GL=ytd / 12,
                    BASIC_EPS=ytd / 100,
                    EBIT=ytd / 8,
                )
            )
            rows.append(
                _stmt(
                    code,
                    2,
                    rp,
                    actual,
                    rev=ytd - (0 if rp.endswith("0331") else { "0630": 10, "0930": 30, "1231": 60 }[rp[4:]] * scale),
                    np_parent=np.nan,
                    np_deducted=np.nan,
                    eps=np.nan,
                    ebit=np.nan,
                    TOT_OPERA_REV=np.nan,
                    OPERA_REV=np.nan,
                    NET_PRO_EXCL_MIN_INT_INC=np.nan,
                    NET_PRO_AFTER_DED_NR_GL=np.nan,
                    BASIC_EPS=np.nan,
                    EBIT=np.nan,
                )
            )
    income = pd.DataFrame(rows)
    # Fix type=2 rev properly
    t2 = []
    for year, scale in ((2023, 1.0), (2024, 1.1), (2025, 1.2)):
        sqs = [10 * scale, 20 * scale, 30 * scale, 40 * scale]
        rps = [f"{year}0331", f"{year}0630", f"{year}0930", f"{year}1231"]
        anns = [f"{year}0430", f"{year}0831", f"{year}1031", f"{year + 1}0331"]
        for rp, sq, actual in zip(rps, sqs, anns):
            t2.append(
                _stmt(
                    code, 2, rp, actual,
                    rev=sq, np_parent=sq / 10, np_deducted=np.nan, eps=np.nan, ebit=np.nan,
                    TOT_OPERA_REV=sq, OPERA_REV=sq,
                    NET_PRO_EXCL_MIN_INT_INC=sq / 10,
                    NET_PRO_AFTER_DED_NR_GL=np.nan, BASIC_EPS=np.nan, EBIT=np.nan,
                )
            )
    income = pd.concat(
        [income[income["st"] == "1"], pd.DataFrame(t2)],
        ignore_index=True,
    )

    def cash_from_income(df):
        out = df.copy()
        out["cfo"] = out["rev"] * 0.2
        out["capex"] = out["rev"] * 0.05
        out["fcf"] = out["cfo"] - out["capex"]
        out["NET_CASH_FLOWS_OPERA_ACT"] = out["cfo"]
        out["CASH_PAID_PUR_CONST_FIOLTA"] = out["capex"]
        return out

    cash = cash_from_income(income)
    bs_rows = []
    for year in (2023, 2024, 2025):
        for rp, actual, eq in (
            (f"{year}0331", f"{year}0430", 1000.0),
            (f"{year}0630", f"{year}0831", 1100.0),
            (f"{year}0930", f"{year}1031", 1200.0),
            (f"{year}1231", f"{year + 1}0331", 1300.0),
        ):
            bs_rows.append(
                _stmt(
                    code, 1, rp, actual,
                    equity_parent=eq,
                    TOT_SHARE_EQUITY_EXCL_MIN_INT=eq,
                )
            )
    balance = pd.DataFrame(bs_rows)
    equity = pd.DataFrame(
        [{"code": code, "change_date": "20240101", "TOT_SHARE": 100.0}]
    )
    panels = {"income": income, "cash": cash, "balance": balance, "equity": equity}
    prices = pd.DataFrame({"code": [code], "close": [10.0]})

    # After 2025 H1 announced: TTM ending 20250630
    # sq = 2025Q2=24, Q1=12, 2024Q4=44, 2024Q3=33 → 113
    day = "20250831"
    fields = compute.compute_fields_asof(panels, day, prices)
    row = fields.set_index("code").loc[code]
    assert np.isclose(row["f_rev_sq"], 24.0)
    assert np.isclose(row["f_rev_ttm"], 113.0)
    assert np.isclose(row["f_mkt_cap"], 10.0 * 100.0 * 10000)
    assert np.isclose(row["f_rev_sq_yoy"], (24 - 22) / 22)
    assert np.isclose(row["f_rev_sq_qoq"], (24 - 12) / 12)

    early = compute.compute_fields_asof(panels, "20200102", prices)
    assert np.isnan(early.set_index("code").loc[code, "f_rev_ttm"])

    # Drop 2025 Q1 so H1 cannot form four consecutive quarters.
    # 20250831 → proxy = 2025 H1 YTD * 2 = 36 * 2.
    broken = income[~income["rp"].eq("20250331")].copy()
    panels2 = {
        "income": broken,
        "cash": cash_from_income(broken),
        "balance": balance,
        "equity": equity,
    }
    proxied = compute.compute_fields_asof(panels2, "20250831", prices).set_index("code").loc[code]
    assert np.isnan(proxied["f_rev_ttm_yoy"])
    assert np.isclose(proxied["f_rev_ttm"], 36.0 * 2)

    # 20250415 still has 2024 annual as latest report; FY YTD itself is true TTM.
    first_half = compute.compute_fields_asof(panels2, "20250415", prices).set_index("code").loc[code]
    assert np.isclose(first_half["f_rev_ttm"], 110.0)


def test_pe_nan_when_loss():
    code = "szse.000001"
    income = pd.DataFrame(
        [
            _stmt(
                code, 1, "20241231", "20250331",
                rev=100, np_parent=-10, np_deducted=-12, eps=-0.1, ebit=-8,
                TOT_OPERA_REV=100, OPERA_REV=100,
                NET_PRO_EXCL_MIN_INT_INC=-10,
                NET_PRO_AFTER_DED_NR_GL=-12, BASIC_EPS=-0.1, EBIT=-8,
            )
        ]
    )
    cash = income.copy()
    cash["cfo"] = 1.0
    cash["capex"] = 0.2
    cash["fcf"] = 0.8
    cash["NET_CASH_FLOWS_OPERA_ACT"] = 1.0
    cash["CASH_PAID_PUR_CONST_FIOLTA"] = 0.2
    balance = pd.DataFrame(
        [
            _stmt(
                code, 1, "20241231", "20250331",
                equity_parent=50,
                TOT_SHARE_EQUITY_EXCL_MIN_INT=50,
            )
        ]
    )
    equity = pd.DataFrame([{"code": code, "change_date": "20240101", "TOT_SHARE": 10.0}])
    panels = {"income": income, "cash": cash, "balance": balance, "equity": equity}
    prices = pd.DataFrame({"code": [code], "close": [5.0]})
    row = compute.compute_fields_asof(panels, "20250430", prices).set_index("code").loc[code]
    assert np.isnan(row["f_pe_ttm"])
    assert np.isclose(row["f_mkt_cap"], 5.0 * 10.0 * 10000)
    assert np.isclose(row["f_pb"], (5.0 * 10.0 * 10000) / 50.0)
