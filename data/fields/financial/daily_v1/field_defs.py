"""Canonical daily financial fields from Layer-0 statements + 1d close.

39 columns. File date T is the source trading day; no execution-day shift.
"""

from __future__ import annotations

from typing import Final


BATCH_NAME: Final = "financial/daily_v1"
FIN_ROOT: Final = "/home/wzw/Quant/data/raw_data/financial/fea"
ONE_D_ROOT: Final = "/home/wzw/Quant/data/raw_data/1d/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/financial/daily_v1"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

EPS: Final = 1e-12
DEFAULT_START: Final = "2020-01-01"
STD_MMDD: Final = frozenset({"0331", "0630", "0930", "1231"})

INCOME_YTD_COLS: Final = (
    "TOT_OPERA_REV",
    "OPERA_REV",
    "NET_PRO_EXCL_MIN_INT_INC",
    "NET_PRO_AFTER_DED_NR_GL",
    "BASIC_EPS",
    "EBIT",
)
CASH_YTD_COLS: Final = (
    "NET_CASH_FLOWS_OPERA_ACT",
    "CASH_PAID_PUR_CONST_FIOLTA",
)
BS_COLS: Final = ("TOT_SHARE_EQUITY_EXCL_MIN_INT",)
EQUITY_COLS: Final = ("TOT_SHARE",)

# Internal item keys used after sq/ttm construction.
ITEMS: Final = (
    "rev",
    "np_parent",
    "np_deducted",
    "eps",
    "ebit",
    "cfo",
    "fcf",
)

# 扣非 / EBIT / 非一季报 EPS：type=2 基本为空，强制 type=1 差分。
FORCE_T1_DIFF: Final = frozenset({"np_deducted", "ebit", "eps"})

FEATURE_NAMES: Final[list[str]] = [
    "f_rev_sq",
    "f_rev_ttm",
    "f_np_parent_sq",
    "f_np_parent_ttm",
    "f_np_deducted_sq",
    "f_np_deducted_ttm",
    "f_eps_sq",
    "f_eps_ttm",
    "f_ebit_sq",
    "f_ebit_ttm",
    "f_rev_ttm_yoy",
    "f_np_parent_ttm_yoy",
    "f_np_deducted_ttm_yoy",
    "f_eps_ttm_yoy",
    "f_ebit_ttm_yoy",
    "f_rev_sq_yoy",
    "f_np_parent_sq_yoy",
    "f_np_deducted_sq_yoy",
    "f_eps_sq_yoy",
    "f_ebit_sq_yoy",
    "f_rev_sq_qoq",
    "f_np_parent_sq_qoq",
    "f_np_deducted_sq_qoq",
    "f_eps_sq_qoq",
    "f_ebit_sq_qoq",
    "f_mkt_cap",
    "f_pe_ttm",
    "f_pb",
    "f_roe_ttm",
    "f_cfo_sq",
    "f_cfo_ttm",
    "f_fcf_sq",
    "f_fcf_ttm",
    "f_cfo_ttm_yoy",
    "f_fcf_ttm_yoy",
    "f_cfo_sq_yoy",
    "f_fcf_sq_yoy",
    "f_cfo_sq_qoq",
    "f_fcf_sq_qoq",
]

assert len(FEATURE_NAMES) == 39


def prev_period(rp: str) -> str:
    year = int(rp[:4])
    mmdd = rp[4:]
    if mmdd == "0331":
        return f"{year - 1}1231"
    if mmdd == "0630":
        return f"{year}0331"
    if mmdd == "0930":
        return f"{year}0630"
    if mmdd == "1231":
        return f"{year}0930"
    raise ValueError(f"non-standard reporting period: {rp}")


def yoy_period(rp: str) -> str:
    return f"{int(rp[:4]) - 1}{rp[4:]}"


def to_field_code(market_code: object) -> str:
    text = str(market_code).strip()
    upper = text.upper()
    if upper.endswith(".SZ") and "." in upper:
        return "szse." + upper.split(".", 1)[0].zfill(6).lower()
    if upper.startswith("SZSE."):
        return "szse." + upper.split(".", 1)[1].zfill(6).lower()
    if upper.startswith("SZ."):
        return "szse." + upper.split(".", 1)[1].zfill(6).lower()
    digits = "".join(ch for ch in text if ch.isdigit())[-6:]
    return f"szse.{digits}"


def normalize_1d_code(value: object) -> str:
    return to_field_code(value)
