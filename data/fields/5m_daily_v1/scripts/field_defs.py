"""Canonical unadjusted daily fields from full-session 5-minute bars (09:35-15:00).

Only fields that require the intraday 5m path are kept. Pure daily-OHLCV geometry,
overnight gaps, and morning-window duplicates (e.g. open30 return / open30 volume
share) are intentionally excluded; those already exist as 1d or morning factors.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final


BATCH_NAME: Final = "5m_daily_v1"
FIVE_MIN_ROOT: Final = "/home/wzw/Quant/data/raw_data/5m/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/5m_daily_v1"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

EPS: Final = 1e-12
CORR_MIN_PAIRS: Final = 10
REALIZED_VOL_MIN: Final = 3
DEFAULT_START: Final = "2021-01-01"

BAR_COLUMNS: Final = (
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
)


def session_clocks() -> list[str]:
    """48 eob clocks: 09:35-11:30 (24) + 13:05-15:00 (24)."""
    out: list[str] = []
    for start_text, stop_text in (("09:35", "11:30"), ("13:05", "15:00")):
        cursor = datetime.strptime(start_text, "%H:%M")
        stop = datetime.strptime(stop_text, "%H:%M")
        while cursor <= stop:
            out.append(cursor.strftime("%H:%M"))
            cursor += timedelta(minutes=5)
    return out


SESSION_CLOCKS: Final = session_clocks()
assert len(SESSION_CLOCKS) == 48
CLOCK_INDEX: Final = {clock: index for index, clock in enumerate(SESSION_CLOCKS)}

AM_CLOCKS: Final = SESSION_CLOCKS[:24]  # 09:35-11:30
PM_CLOCKS: Final = SESSION_CLOCKS[24:]  # 13:05-15:00
CLOSE30_CLOCKS: Final = SESSION_CLOCKS[-6:]  # 14:35-15:00

CLOSE_1130: Final = "11:30"
OPEN_1305: Final = "13:05"
CLOSE_1430: Final = "14:30"
CLOSE_1500: Final = "15:00"

AM_INDEX: Final = [CLOCK_INDEX[clock] for clock in AM_CLOCKS]
PM_INDEX: Final = [CLOCK_INDEX[clock] for clock in PM_CLOCKS]
CLOSE30_INDEX: Final = [CLOCK_INDEX[clock] for clock in CLOSE30_CLOCKS]

FEATURE_NAMES: Final[list[str]] = [
    # session path timing
    "d_high_time",
    "d_low_time",
    "d_high_low_order",
    "d_vol_peak_time",
    # session returns / structure
    "d_ret_close30",
    "d_close30_vs_prior",
    "d_ret_lunch",
    "d_pm_ret",
    "d_am_pm_ret_diff",
    "d_pm_reversal",
    # volume structure
    "d_vol_close30_share",
    "d_vol_am_share",
    # range / volatility structure
    "d_range_am_pm_ratio",
    "d_realized_vol",
    "d_rv_am_pm_ratio",
    "d_corr_pv",
]

assert len(FEATURE_NAMES) == 16
