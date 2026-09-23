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


def _row(code, st, rp, actual, **values):
    row = {"code": code, "st": str(st), "rp": rp, "ann": actual, "actual": actual}
    row.update(values)
    return row


def test_period_helpers_and_field_count():
    assert field_defs.prev_period("20250630") == "20250331"
    assert field_defs.prev_period("20250331") == "20241231"
    assert field_defs.yoy_period("20250630") == "20240630"
    assert field_defs.to_field_code("000001.SZ") == "szse.000001"
    assert field_defs.to_field_code("SZSE.000333") == "szse.000333"
    assert len(field_defs.FEATURE_NAMES) == 36
    assert "f_ocf_ni" not in field_defs.FEATURE_NAMES
    assert field_defs.FEATURE_NAMES[-3:] == ["f_ind_code", "f_ind_ep", "f_ind_bp"]


def _income_rows(code, scale_by_year):
    """Build type=1 and type=2 income rows. Single quarters follow 10/20/30/40 * scale."""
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


def _cash_rows(code, scale_by_year):
    rows = []
    for year, scale in scale_by_year.items():
        sqs = [10 * scale, 20 * scale, 30 * scale, 40 * scale]
        ytds = np.cumsum(sqs)
        rps = [f"{year}0331", f"{year}0630", f"{year}0930", f"{year}1231"]
        anns = [f"{year}0430", f"{year}0831", f"{year}1031", f"{year + 1}0331"]
        for rp, ytd, sq, actual in zip(rps, ytds, sqs, anns):
            rows.append(
                _row(code, 1, rp, actual,
                     NET_CASH_FLOWS_OPERA_ACT=ytd * 0.2, CASH_PAID_PUR_CONST_FIOLTA=ytd * 0.05,
                     cfo=ytd * 0.2, capex=ytd * 0.05)
            )
            rows.append(
                _row(code, 2, rp, actual,
                     NET_CASH_FLOWS_OPERA_ACT=sq * 0.2, CASH_PAID_PUR_CONST_FIOLTA=sq * 0.05,
                     cfo=sq * 0.2, capex=sq * 0.05)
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
                _row(code, 1, rp, actual,
                     COMP_TYPE_CODE=float(comp),
                     TOTAL_ASSETS=eq * 2, TOTAL_LIAB=eq,
                     TOT_SHARE_EQUITY_EXCL_MIN_INT=eq,
                     ST_BORROWING=100.0, ST_BONDS_PAYABLE=np.nan,
                     LT_LOAN=200.0, BONDS_PAYABLE=np.nan,
                     NONCUR_LIAB_DUE_WITHIN_1Y=50.0)
            )
    return pd.DataFrame(rows)


def _panels(code, scale_by_year, comp="1"):
    return {
        "income": _income_rows(code, scale_by_year),
        "cash": _cash_rows(code, scale_by_year),
        "balance": _balance_rows(code, scale_by_year, comp),
        "equity": pd.DataFrame([{"code": code, "change_date": "20200101", "TOT_SHARE": 100.0}]),
    }


def test_ttm_annual_identity_and_growth():
    code = "szse.000333"
    scale = {2023: 1.0, 2024: 1.1, 2025: 1.2}
    panels = _panels(code, scale)
    prices = pd.DataFrame({"code": [code], "close": [10.0]})

    # As of 20250831: latest income = 2025H1. TTM rev = Q2'25+Q1'25+Q4'24+Q3'24
    day = "20250831"
    row = compute.compute_fields_asof(panels, day, prices).set_index("code").loc[code]
    ttm_rev = 24 + 12 + 44 + 33  # 113
    assert np.isclose(row["f_mkt_cap"], 10.0 * 100.0 * 10000)
    assert np.isclose(row["f_sp"], ttm_rev / (10.0 * 100.0 * 10000))
    # single-quarter yoy / qoq on revenue
    assert np.isclose(row["f_rev_sq_yoy"], (24 - 22) / 22)
    assert np.isclose(row["f_rev_sq_qoq"], (24 - 12) / 12)
    # TTM yoy: rev TTM now 113 vs one year ago (2024H1): Q2'24+Q1'24+Q4'23+Q3'23
    ttm_rev_ly = 22 + 11 + 40 + 30  # 103
    assert np.isclose(row["f_np_yoy"], (ttm_rev / 10 - ttm_rev_ly / 10) / abs(ttm_rev_ly / 10))


def test_annual_identity_fills_missing_middle_quarter():
    code = "szse.000333"
    scale = {2023: 1.0, 2024: 1.1, 2025: 1.2, 2026: 1.3}
    panels = _panels(code, scale)
    prices = pd.DataFrame({"code": [code], "close": [10.0]})

    # Drop 2025 Q2/Q3/Q4 single-quarter (type=2) rows and keep only YTD annual.
    inc = panels["income"]
    drop_mask = inc["code"].eq(code) & inc["st"].eq("2") & inc["rp"].isin(
        ["20250630", "20250930", "20251231"]
    )
    panels["income"] = inc[~drop_mask].reset_index(drop=True)

    # As of 20260501, latest = 2026Q1. Identity: YTD(2026Q1)+YTD(2025FY)-YTD(2025Q1)
    day = "20260501"
    row = compute.compute_fields_asof(panels, day, prices).set_index("code").loc[code]
    ytd_2026q1 = 10 * 1.3
    ytd_2025fy = np.cumsum([10 * 1.2, 20 * 1.2, 30 * 1.2, 40 * 1.2])[-1]
    ytd_2025q1 = 10 * 1.2
    ttm_rev = ytd_2026q1 + ytd_2025fy - ytd_2025q1
    assert np.isclose(row["f_sp"], ttm_rev / (10.0 * 100.0 * 10000))


def test_annual_only_gives_true_ttm():
    code = "szse.000333"
    scale = {2023: 1.0, 2024: 1.1}
    panels = _panels(code, scale)
    prices = pd.DataFrame({"code": [code], "close": [10.0]})
    # 20250415: latest visible = 2024 annual. TTM = FY YTD.
    row = compute.compute_fields_asof(panels, "20250415", prices).set_index("code").loc[code]
    ytd_2024fy = np.cumsum([10 * 1.1, 20 * 1.1, 30 * 1.1, 40 * 1.1])[-1]
    assert np.isclose(row["f_sp"], ytd_2024fy / (10.0 * 100.0 * 10000))
    # No prior year -> ep still computable from that TTM; before any report -> NaN
    early = compute.compute_fields_asof(panels, "20200102", prices).set_index("code").loc[code]
    assert np.isnan(early["f_sp"])
    assert np.isnan(early["f_days_since_ann"])


def test_ep_keeps_loss_bp_and_da():
    code = "szse.000001"
    income = pd.DataFrame(
        [
            _row(code, 1, "20241231", "20250331",
                 TOT_OPERA_REV=100, OPERA_REV=100, LESS_OPERA_COST=60,
                 NET_PRO_EXCL_MIN_INT_INC=-10, NET_PRO_INCL_MIN_INT_INC=-9,
                 NET_PRO_AFTER_DED_NR_GL=-12,
                 rev=100, sales=100, cogs=60,
                 np_parent=-10, np_all=-9, np_deducted=-12),
        ]
    )
    cash = pd.DataFrame(
        [
            _row(code, 1, "20241231", "20250331",
                 NET_CASH_FLOWS_OPERA_ACT=5, CASH_PAID_PUR_CONST_FIOLTA=1, cfo=5, capex=1),
        ]
    )
    balance = pd.DataFrame(
        [
            _row(code, 1, "20241231", "20250331",
                 COMP_TYPE_CODE=1.0, TOTAL_ASSETS=200, TOTAL_LIAB=150,
                 TOT_SHARE_EQUITY_EXCL_MIN_INT=50,
                 ST_BORROWING=10, ST_BONDS_PAYABLE=np.nan, LT_LOAN=20,
                 BONDS_PAYABLE=np.nan, NONCUR_LIAB_DUE_WITHIN_1Y=5),
        ]
    )
    equity = pd.DataFrame([{"code": code, "change_date": "20200101", "TOT_SHARE": 10.0}])
    panels = {"income": income, "cash": cash, "balance": balance, "equity": equity}
    prices = pd.DataFrame({"code": [code], "close": [5.0]})
    row = compute.compute_fields_asof(panels, "20250430", prices).set_index("code").loc[code]

    mkt = 5.0 * 10.0 * 10000
    assert np.isclose(row["f_mkt_cap"], mkt)
    # EP keeps the negative sign (loss not dropped)
    assert np.isclose(row["f_ep"], -10 / mkt)
    # BP from latest equity
    assert np.isclose(row["f_bp"], 50 / mkt)
    # Debt / assets
    assert np.isclose(row["f_da"], 150 / 200)
    # Market leverage: (mkt + IBD) / mkt, IBD = 10+20+5 = 35
    assert np.isclose(row["f_mlev"], (mkt + 35) / mkt)


def test_leverage_blank_for_non_industrial():
    code = "szse.000001"
    scale = {2023: 1.0, 2024: 1.1}
    panels = _panels(code, scale, comp="4")  # bank
    prices = pd.DataFrame({"code": [code], "close": [10.0]})
    row = compute.compute_fields_asof(panels, "20250415", prices).set_index("code").loc[code]
    assert np.isnan(row["f_blev"])
    assert np.isnan(row["f_mlev"])
    # da still computes for banks
    assert np.isfinite(row["f_da"])


def test_industry_columns_merge_and_default_nan():
    code = "szse.000333"
    scale = {2023: 1.0, 2024: 1.1}
    panels = _panels(code, scale)
    prices = pd.DataFrame({"code": [code], "close": [10.0]})

    # Without industry -> the three columns are NaN.
    plain = compute.compute_fields_asof(panels, "20250415", prices).set_index("code").loc[code]
    assert np.isnan(plain["f_ind_code"])
    assert np.isnan(plain["f_ind_ep"])
    assert np.isnan(plain["f_ind_bp"])

    # With industry -> membership + 1/PE, 1/PB broadcast onto the stock.
    industry = pd.DataFrame(
        {"code": [code], "f_ind_code": [801110.0], "f_ind_ep": [1 / 20.0], "f_ind_bp": [1 / 2.5]}
    )
    row = compute.compute_fields_asof(panels, "20250415", prices, industry).set_index("code").loc[code]
    assert np.isclose(row["f_ind_code"], 801110.0)
    assert np.isclose(row["f_ind_ep"], 1 / 20.0)
    assert np.isclose(row["f_ind_bp"], 1 / 2.5)


def test_load_industry_dual_industry_and_bad_ratio(tmp_path):
    wdir = tmp_path / "weight"
    ddir = tmp_path / "daily"
    wdir.mkdir()
    ddir.mkdir()
    day = "20250415"
    # 000333 sits in two L1 indices -> keep the larger weight (801110).
    pd.DataFrame(
        {
            "INDEX_CODE": ["801110.SI", "801120.SI", "801780.SI"],
            "CON_CODE": ["000333.SZ", "000333.SZ", "000001.SZ"],
            "WEIGHT": [0.8, 0.2, 1.0],
        }
    ).to_parquet(wdir / f"{day}.parquet")
    # 801780 has PE<=0 -> f_ind_ep NaN but f_ind_bp still valid.
    pd.DataFrame(
        {
            "INDEX_CODE": ["801110.SI", "801120.SI", "801780.SI"],
            "PE": [20.0, 30.0, -5.0],
            "PB": [2.5, 3.0, 0.6],
        }
    ).to_parquet(ddir / f"{day}.parquet")

    ind = compute.load_industry(tmp_path, day).set_index("code")
    assert np.isclose(ind.loc["szse.000333", "f_ind_code"], 801110.0)
    assert np.isclose(ind.loc["szse.000333", "f_ind_ep"], 1 / 20.0)
    assert np.isnan(ind.loc["szse.000001", "f_ind_ep"])  # PE<=0
    assert np.isclose(ind.loc["szse.000001", "f_ind_bp"], 1 / 0.6)

    # Missing files -> empty frame with the right columns.
    empty = compute.load_industry(tmp_path, "20200101")
    assert list(empty.columns) == ["code", "f_ind_code", "f_ind_ep", "f_ind_bp"]
    assert empty.empty
