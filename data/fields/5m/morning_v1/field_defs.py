"""Canonical unadjusted morning fields from 5-minute bars (09:35-11:30)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final


BATCH_NAME: Final = "5m/morning_v1"
FIVE_MIN_ROOT: Final = "/home/wzw/Quant/data/raw_data/5m/fea"
DAILY_1D_ROOT: Final = "/home/wzw/Quant/data/raw_data/1d/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/5m/morning_v1"
MORNING_DIR: Final = f"{FIELD_ROOT}/morning"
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


def morning_clocks() -> list[str]:
    start = datetime.strptime("09:35", "%H:%M")
    stop = datetime.strptime("11:30", "%H:%M")
    out: list[str] = []
    cursor = start
    while cursor <= stop:
        out.append(cursor.strftime("%H:%M"))
        cursor += timedelta(minutes=5)
    return out


MORNING_CLOCKS: Final = morning_clocks()
assert len(MORNING_CLOCKS) == 24
CLOCK_INDEX: Final = {clock: index for index, clock in enumerate(MORNING_CLOCKS)}
OPEN30_CLOCKS: Final = set(MORNING_CLOCKS[:6])  # 09:35-10:00
CLOSE15_CLOCKS: Final = set(MORNING_CLOCKS[-3:])  # 11:20-11:30（11:15–11:30 共 15 分钟）
CLOSE_10: Final = "10:00"
CLOSE_11: Final = "11:00"
CLOSE_1130: Final = "11:30"

FEATURE_NAMES: Final[list[str]] = [
    "m_kmid",
    "m_klen",
    "m_kup",
    "m_klow",
    "m_ksft2",
    "m_gap_open",
    "m_ret_open30",
    "m_ret_close30",
    "m_open30_vs_rest",
    "m_vwap_dev",
    "m_realized_vol",
    "m_corr_pv",
    "m_vol_open30_share",
    "m_vol_close15_share",
]

assert len(FEATURE_NAMES) == 14
assert "m_gap_fill" not in FEATURE_NAMES
assert "m_overnight_vs_am" not in FEATURE_NAMES
assert "m_high_time" not in FEATURE_NAMES
