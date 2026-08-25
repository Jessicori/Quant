"""bs5m_v2 field names and metadata (40 daily features from 5m bars)."""

from __future__ import annotations

FEATURE_NAMES: list[str] = [
    # A: daily momentum
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "rev_5d",
    # B: daily volatility
    "vol_5d",
    "vol_20d",
    "vol_ratio_5_20",
    "parkinson_1d",
    # C: gap
    "gap_open",
    "gap_intraday",
    "gap_overnight_share",
    "high_break_20d",
    # D: candle structure
    "body_ratio",
    "upper_shadow",
    "lower_shadow",
    "close_loc",
    # E: intraday volume-price
    "corr_pv_intra",
    "vol_up_ratio",
    "vwap_dev",
    "price_vol_div",
    # F: liquidity
    "amihud_1d",
    "turnover_1d",
    "turnover_5d",
    "amt_per_trade",
    # G: session structure
    "am_ret",
    "pm_ret",
    "am_vol_share",
    "am_pm_ret_diff",
    # H: weekly-ish rolling
    "ret_10d",
    "vol_10d",
    "vol_trend_5d",
    "win_rate_5d",
    # I: cross-sectional ranks (filled in day pass)
    "rank_ret_1d",
    "rank_vol_1d",
    "rank_amihud",
    "rank_vwap_dev",
    # J: intraday extremes
    "max_bar_ret",
    "ret_skew_intra",
    "bar_up_cnt",
    "realized_vol_intra",
]

RANK_SOURCE_COLUMNS: dict[str, str] = {
    "rank_ret_1d": "ret_1d",
    "rank_vol_1d": "turnover_1d",
    "rank_amihud": "amihud_1d",
    "rank_vwap_dev": "vwap_dev",
}

assert len(FEATURE_NAMES) == 40

BATCH_NAME = "bs5m_v2"
BS5M_ROOT = "/home/wzw/Quant/data/BS_5m"
FIELD_ROOT = "/home/wzw/Quant/data/fields/bs5m_v2"
DAILY_DIR = f"{FIELD_ROOT}/daily"
META_DIR = f"{FIELD_ROOT}/meta"
LABEL_DIR = "/home/wzw/Quant/label/label_1"

COMPUTE_START = "2021-01-01"
COMPUTE_END = "2025-12-31"
ADJUST_REF_DATE = "2021-01-01"
ADJUST_METHOD = "forward"
FACTOR_FETCH_START = "2010-01-01"
BAR_LOAD_START = "2020-01-01"
