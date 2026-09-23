"""Canonical daily financial ratio fields from Layer-0 statements + 1d close.

36 columns: ratio factors + market cap denominator + 2 announcement clocks
+ 3 industry columns (SW-L1 membership + industry index EP/BP).
File date T is the source trading day; no execution-day shift.

Design (see canvas financial-field-formulas):
- Currency levels never leave the panel as-is; they only feed ratios.
- true_ttm uses the annual identity YTD(P)+YTD(prevFY)-YTD(prevFY_sameQ);
  falls back to four consecutive single quarters; no half-year x2 proxy.
- Every lookup is as-of ACTUAL_ANN_DATE <= T (carry-forward previous report).
"""

from __future__ import annotations

from typing import Final

BATCH_NAME: Final = "financial/daily_v1"
FIN_ROOT: Final = "/home/wzw/Quant/data/raw_data/financial/fea"
ONE_D_ROOT: Final = "/home/wzw/Quant/data/raw_data/1d/fea"
INDUSTRY_ROOT: Final = "/home/wzw/Quant/data/raw_data/industry/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/financial/daily_v1"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

EPS: Final = 1e-12
DEFAULT_START: Final = "2019-01-01"
STD_MMDD: Final = frozenset({"0331", "0630", "0930", "1231"})

# --- Raw statement columns to load -----------------------------------------
INCOME_YTD_COLS: Final = (
    "TOT_OPERA_REV",
    "OPERA_REV",
    "LESS_OPERA_COST",
    "NET_PRO_EXCL_MIN_INT_INC",
    "NET_PRO_INCL_MIN_INT_INC",
    "NET_PRO_AFTER_DED_NR_GL",
)
CASH_YTD_COLS: Final = (
    "NET_CASH_FLOWS_OPERA_ACT",
    "CASH_PAID_PUR_CONST_FIOLTA",
)
# Balance sheet is a point-in-time snapshot; COMP_TYPE_CODE gates leverage.
BS_COLS: Final = (
    "COMP_TYPE_CODE",
    "TOTAL_ASSETS",
    "TOTAL_LIAB",
    "TOT_SHARE_EQUITY_EXCL_MIN_INT",
    "ST_BORROWING",
    "ST_BONDS_PAYABLE",
    "LT_LOAN",
    "BONDS_PAYABLE",
    "NONCUR_LIAB_DUE_WITHIN_1Y",
)
EQUITY_COLS: Final = ("TOT_SHARE",)

# Interest-bearing debt components (nansum; all-missing -> NaN). Industrials only.
IBD_COLS: Final = (
    "ST_BORROWING",
    "ST_BONDS_PAYABLE",
    "LT_LOAN",
    "BONDS_PAYABLE",
    "NONCUR_LIAB_DUE_WITHIN_1Y",
)

# --- Internal item keys (after sq/ttm construction) -------------------------
INCOME_ITEMS: Final = ("rev", "sales", "cogs", "np_parent", "np_all", "np_deducted")
CASH_ITEMS: Final = ("cfo", "capex")

# 扣非只有 type=1 累计，type=2 基本为空，强制用累计差分。
FORCE_T1_DIFF: Final = frozenset({"np_deducted"})

# --- Output field order (34) ------------------------------------------------
FEATURE_NAMES: Final[list[str]] = [
    # 估值收益率
    "f_mkt_cap",
    "f_ep",
    "f_bp",
    "f_sp",
    "f_cfp",
    "f_fcfp",
    # 盈利能力
    "f_roe",
    "f_roa",
    "f_gpm",
    "f_gpoa",
    "f_ato",
    # 盈余质量
    "f_acc",
    # 成长（TTM 同比）
    "f_rev_yoy",
    "f_np_yoy",
    "f_np_ded_yoy",
    "f_cfo_yoy",
    # 成长（单季同比）
    "f_rev_sq_yoy",
    "f_np_sq_yoy",
    "f_np_ded_sq_yoy",
    "f_cfo_sq_yoy",
    # 成长（单季环比）
    "f_rev_sq_qoq",
    "f_np_sq_qoq",
    "f_np_ded_sq_qoq",
    "f_cfo_sq_qoq",
    # 业绩超预期
    "f_sue",
    # 杠杆
    "f_da",
    "f_blev",
    "f_mlev",
    # 投资 / 股本扩张
    "f_asset_yoy",
    "f_capex_yoy",
    "f_share_yoy",
    # 公告时钟
    "f_days_since_ann",
    "f_days_since_report",
    # 行业（申万一级；归属 + 行业指数 EP/BP，供行业中性化/相对值）
    "f_ind_code",
    "f_ind_ep",
    "f_ind_bp",
]

assert len(FEATURE_NAMES) == 36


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
