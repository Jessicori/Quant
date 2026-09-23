from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).parents[1] / "data" / "fields" / "industry" / "daily_v1"


def _load_batch():
    defs_spec = importlib.util.spec_from_file_location(
        "ind_daily_v1_field_defs", SCRIPT_DIR / "field_defs.py"
    )
    defs = importlib.util.module_from_spec(defs_spec)
    sys.modules["ind_daily_v1_field_defs"] = defs
    previous = sys.modules.get("field_defs")
    sys.modules["field_defs"] = defs
    try:
        defs_spec.loader.exec_module(defs)
        compute_spec = importlib.util.spec_from_file_location(
            "ind_daily_v1_compute", SCRIPT_DIR / "compute_daily_fields.py"
        )
        compute = importlib.util.module_from_spec(compute_spec)
        sys.modules["ind_daily_v1_compute"] = compute
        compute_spec.loader.exec_module(compute)
    finally:
        if previous is not None:
            sys.modules["field_defs"] = previous
        else:
            sys.modules.pop("field_defs", None)
    return compute, defs


compute, field_defs = _load_batch()

IND_A = "801780.SI"
IND_B = "801180.SI"
IND_C = "801010.SI"
IND_D = "801030.SI"
IND_E = "801080.SI"
DATES = [f"2026010{i}" for i in range(1, 9)]
ALL_INDS = (IND_A, IND_B, IND_C, IND_D, IND_E)


def _daily_row(day, index_code, close, pre_close=None, amount=1e10, **extra):
    pre = close if pre_close is None else pre_close
    row = {
        "TRADE_DATE": day,
        "INDEX_CODE": index_code,
        "OPEN": close - 1.0,
        "HIGH": close + 2.0,
        "LOW": close - 2.0,
        "CLOSE": close,
        "PRE_CLOSE": pre,
        "AMOUNT": amount,
        "VOLUME": 1e9,
        "A_FLOAT_CAP": 2.5e8,
    }
    row.update(extra)
    return row


def make_panel(n_industries: int = 3) -> pd.DataFrame:
    rows = []
    starts = [100.0, 200.0, 50.0, 80.0, 120.0]
    steps = [1.0, 3.0, 0.5, 2.5, 4.0]
    amounts = [1.0e10, 2.0e10, 3.0e9, 4.0e9, 5.0e9]
    chosen = ALL_INDS[:n_industries]
    for i, day in enumerate(DATES):
        for j, index_code in enumerate(chosen):
            close = starts[j] + steps[j] * (i + 1)
            rows.append(
                _daily_row(
                    day,
                    index_code,
                    close,
                    pre_close=close - steps[j],
                    amount=amounts[j] + i,
                )
            )
    return pd.DataFrame(rows)


def test_helpers_and_feature_count():
    assert field_defs.to_field_code("000001.SZ") == "szse.000001"
    assert field_defs.to_field_code("SZSE.000333") == "szse.000333"
    assert field_defs.is_sz_con_code("000001.SZ")
    assert not field_defs.is_sz_con_code("600000.SH")
    assert len(field_defs.FEATURE_NAMES) == 21
    assert "ind_amt_vs_w" in field_defs.FEATURE_NAMES
    assert "ind_vol_ratio_20" not in field_defs.FEATURE_NAMES


def test_same_day_missing_is_nan_lookback_skips_holes():
    panel = make_panel()
    hole_day = DATES[2]
    panel.loc[
        (panel["TRADE_DATE"] == hole_day) & (panel["INDEX_CODE"] == IND_A),
        ["OPEN", "HIGH", "LOW", "CLOSE", "PRE_CLOSE", "AMOUNT"],
    ] = np.nan
    level = compute.compute_industry_level(panel).set_index(["TRADE_DATE", "INDEX_CODE"])

    hole = level.loc[(hole_day, IND_A)]
    assert np.isnan(hole["ind_ret_1d"])
    assert np.isnan(hole["ind_kmid"])
    assert np.isnan(hole["ind_turn"])

    last = DATES[-1]
    ret_5d = level.loc[(last, IND_A), "ind_ret_5d"]
    start_close = panel.loc[
        (panel["TRADE_DATE"] == DATES[3]) & (panel["INDEX_CODE"] == IND_A), "CLOSE"
    ].iloc[0]
    end_close = panel.loc[
        (panel["TRADE_DATE"] == last) & (panel["INDEX_CODE"] == IND_A), "CLOSE"
    ].iloc[0]
    assert np.isclose(ret_5d, end_close / start_close - 1.0)
    assert np.isfinite(level.loc[(last, IND_A), "ind_amt_ratio_3"])


def test_std_needs_two_finite_samples():
    short = []
    for i, day in enumerate(["20260101", "20260102"]):
        close = 100.0 + i
        short.append(_daily_row(day, IND_A, close, pre_close=close - 1.0))
        short.append(_daily_row(day, IND_B, 200.0 + i, pre_close=199.0 + i))
        short.append(_daily_row(day, IND_C, 50.0 + i, pre_close=49.5 + i))
    level = compute.compute_industry_level(pd.DataFrame(short)).set_index(
        ["TRADE_DATE", "INDEX_CODE"]
    )
    assert np.isnan(level.loc[("20260101", IND_A), "ind_ret_std_3"])
    assert np.isfinite(level.loc[("20260102", IND_A), "ind_ret_std_3"])


def test_rs_is_equal_weight_demean():
    too_few = compute.compute_industry_level(make_panel(3))
    last_few = too_few.loc[too_few["TRADE_DATE"] == DATES[-1]]
    assert last_few["ind_rs_1d"].isna().all()

    panel = make_panel(5)
    level = compute.compute_industry_level(panel)
    sub = level.loc[level["TRADE_DATE"] == DATES[-1]]
    assert np.isclose(sub["ind_rs_1d"].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        sub["ind_ret_1d"] - sub["ind_ret_1d"].mean(),
        sub["ind_rs_1d"],
        atol=1e-12,
    )


def test_dual_industry_keeps_max_weight():
    weight = pd.DataFrame(
        [
            {"CON_CODE": "000001.SZ", "INDEX_CODE": IND_A, "WEIGHT": 1.0, "TRADE_DATE": DATES[-1]},
            {"CON_CODE": "000001.SZ", "INDEX_CODE": IND_B, "WEIGHT": 3.5, "TRADE_DATE": DATES[-1]},
            {"CON_CODE": "600000.SH", "INDEX_CODE": IND_A, "WEIGHT": 9.0, "TRADE_DATE": DATES[-1]},
            {"CON_CODE": "000002.SZ", "INDEX_CODE": IND_A, "WEIGHT": 2.0, "TRADE_DATE": DATES[-1]},
            {"CON_CODE": "000002.SZ", "INDEX_CODE": IND_C, "WEIGHT": 2.0, "TRADE_DATE": DATES[-1]},
        ]
    )
    primary = compute.pick_primary_industry(weight).set_index("code")
    assert primary.loc["szse.000001", "INDEX_CODE"] == IND_B
    assert "szse.600000" not in primary.index
    # tie on WEIGHT → larger INDEX_CODE (801780 > 801010)
    assert primary.loc["szse.000002", "INDEX_CODE"] == IND_A


def test_broadcast_vs_stock_level_and_weight_scale():
    panel = make_panel()
    level = compute.compute_industry_level(panel)
    day = DATES[-1]
    weight = pd.DataFrame(
        [
            {
                "TRADE_DATE": day,
                "INDEX_CODE": IND_A,
                "CON_CODE": "000001.SZ",
                "WEIGHT": 3.7153,
            },
            {
                "TRADE_DATE": day,
                "INDEX_CODE": IND_A,
                "CON_CODE": "000333.SZ",
                "WEIGHT": 1.2,
            },
            {
                "TRADE_DATE": day,
                "INDEX_CODE": IND_B,
                "CON_CODE": "000002.SZ",
                "WEIGHT": 5.0,
            },
        ]
    )
    universe = pd.DataFrame(
        {
            "code": ["szse.000001", "szse.000333", "szse.000002", "szse.300114"],
            "amount": [1.0e9, 2.0e8, 5.0e8, 1.0e8],
        }
    )
    fields = compute.compute_fields_for_day(level, weight, universe, day).set_index("code")
    assert list(fields.columns) == field_defs.FEATURE_NAMES
    assert np.isclose(fields.loc["szse.000001", "ind_ret_1d"], fields.loc["szse.000333", "ind_ret_1d"])
    assert not np.isclose(fields.loc["szse.000001", "ind_turn"], fields.loc["szse.000002", "ind_turn"])
    assert np.isnan(fields.loc["szse.300114", "ind_ret_1d"])
    assert np.isnan(fields.loc["szse.300114", "ind_amt_vs_w"])
    industry_amt = level.loc[
        (level["TRADE_DATE"] == day) & (level["INDEX_CODE"] == IND_A), "AMOUNT"
    ].iloc[0]
    expected = 1.0e9 / industry_amt - 3.7153 / 100.0
    assert np.isclose(fields.loc["szse.000001", "ind_amt_vs_w"], expected)
    assert not np.isclose(
        fields.loc["szse.000001", "ind_amt_vs_w"],
        fields.loc["szse.000333", "ind_amt_vs_w"],
    )


def test_turn_uses_float_cap_in_wan_yuan():
    panel = make_panel()
    level = compute.compute_industry_level(panel).set_index(["TRADE_DATE", "INDEX_CODE"])
    day = DATES[0]
    row = panel[(panel["TRADE_DATE"] == day) & (panel["INDEX_CODE"] == IND_A)].iloc[0]
    expected = row["AMOUNT"] / (row["A_FLOAT_CAP"] * 10000.0)
    assert np.isclose(level.loc[(day, IND_A), "ind_turn"], expected)
