"""Unadjusted daily fields from full-session 5m bars (5m_daily_v2).

Inspired by bs5m_v2 groups E (intraday volume-price) and J (intraday extremes /
distribution), but only keeps same-day 5m-path signals that are not already in
factorZoo or 5m_daily_v1. Pure daily-OHLCV, multi-day rolling, session AM/PM
duplicates, and corr/RV twins of daily_v1 are excluded.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final


BATCH_NAME: Final = "5m_daily_v2"
FIVE_MIN_ROOT: Final = "/home/wzw/Quant/data/raw_data/5m/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/5m_daily_v2"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

EPS: Final = 1e-12
CORR_MIN_PAIRS: Final = 10
MOMENT_MIN: Final = 5
DEFAULT_START: Final = "2021-01-01"
TAIL_K: Final = 3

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

FEATURE_NAMES: Final[list[str]] = [
    # bs5m_v2 E: directional volume / amount
    "d2_vol_up_ratio",
    "d2_amt_up_ratio",
    "d2_vol_imbalance",
    # bs5m_v2 J: bar-return extremes
    "d2_max_abs_bar_ret",
    "d2_max_up_bar_ret",
    "d2_min_bar_ret",
    "d2_signed_shock",
    "d2_median_abs_bar_ret",
    "d2_tail_abs_bar_ret",
    "d2_bar_ret_iqr",
    # bs5m_v2 J: distribution / counts
    "d2_ret_skew_intra",
    "d2_ret_kurt_intra",
    "d2_bar_up_share",
    "d2_pos_ret_mass",
    "d2_large_move_vol_share",
    "d2_ret_autocorr1",
]

assert len(FEATURE_NAMES) == 16
