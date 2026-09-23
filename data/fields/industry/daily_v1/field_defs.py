"""Canonical daily Shenwan-L1 industry fields mapped onto SZ stocks.

21 columns. File date T is the source trading day; no execution-day shift.
Industry-level series are computed first (lookback skips missing days when
n>1), then mapped with T-day max-WEIGHT membership. Only ind_amt_vs_w
differs across stocks in the same industry.
"""

from __future__ import annotations

from typing import Final


BATCH_NAME: Final = "industry/daily_v1"
INDUSTRY_ROOT: Final = "/home/wzw/Quant/data/raw_data/industry/fea"
ONE_D_ROOT: Final = "/home/wzw/Quant/data/raw_data/1d/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/industry/daily_v1"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

EPS: Final = 1e-12
DEFAULT_START: Final = "2020-01-01"
LOOKBACK_DAYS: Final = 60
WEIGHT_SCALE: Final = 100.0
RS_MIN_INDUSTRIES: Final = 5
ZSCORE_MIN_INDUSTRIES: Final = 5
MEAN_MIN: Final = 1
STD_MIN: Final = 2
CORR_MIN_PAIRS: Final = 3
FLOAT_CAP_UNIT: Final = 10000.0

INDUSTRY_DAILY_COLS: Final = (
    "TRADE_DATE",
    "INDEX_CODE",
    "OPEN",
    "HIGH",
    "LOW",
    "CLOSE",
    "PRE_CLOSE",
    "AMOUNT",
    "VOLUME",
    "A_FLOAT_CAP",
)
WEIGHT_COLS: Final = ("TRADE_DATE", "INDEX_CODE", "CON_CODE", "WEIGHT")

BROADCAST_NAMES: Final[list[str]] = [
    "ind_ret_1d",
    "ind_ret_5d",
    "ind_ret_20d",
    "ind_ret_60d",
    "ind_rs_1d",
    "ind_rs_5d",
    "ind_rs_20d",
    "ind_kmid",
    "ind_klen",
    "ind_gap",
    "ind_turn",
    "ind_amt_ratio_3",
    "ind_amt_ratio_5",
    "ind_amt_ratio_20",
    "ind_range",
    "ind_ret_std_3",
    "ind_ret_std_5",
    "ind_ret_std_20",
    "ind_pv",
    "ind_corr_pv_20",
]

STOCK_LEVEL_NAMES: Final[list[str]] = [
    "ind_amt_vs_w",
]

FEATURE_NAMES: Final[list[str]] = BROADCAST_NAMES + STOCK_LEVEL_NAMES
assert len(FEATURE_NAMES) == 21
assert len(BROADCAST_NAMES) == 20

MOMENTUM_WINDOWS: Final[tuple[int, ...]] = (5, 20, 60)
AMT_RATIO_WINDOWS: Final[tuple[int, ...]] = (3, 5, 20)
RET_STD_WINDOWS: Final[tuple[int, ...]] = (3, 5, 20)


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


def is_sz_con_code(value: object) -> bool:
    text = str(value).strip().upper()
    return text.endswith(".SZ")
