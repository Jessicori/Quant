"""Definitions for unadjusted tick order-book daily fields."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final


BATCH_NAME: Final = "tick_daily_v1"
TICK_ROOT: Final = "/home/wzw/Quant/data/raw_data/tick/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/tick_daily_v1"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

DEFAULT_START: Final = "2021-01-01"
AM_SESSION_START: Final = "09:30:00"
AM_SESSION_END: Final = "11:30:00"
PM_SESSION_START: Final = "13:00:00"
PM_SESSION_END: Final = "15:00:00"
GRID_SECONDS: Final = 3
EPS: Final = 1e-12
MIN_GRID_OBSERVATIONS: Final = 10
MIN_STABLE_PAIRS: Final = 30
MIN_CORR_PAIRS: Final = 30

TICK_COLUMNS: Final = (
    "symbol",
    "open",
    "high",
    "low",
    "price",
    "cum_volume",
    "cum_amount",
    "last_amount",
    "last_volume",
    "created_at",
    *(f"a{level}" for level in range(1, 6)),
    *(f"b{level}" for level in range(1, 6)),
    *(f"a{level}_v" for level in range(1, 6)),
    *(f"b{level}_v" for level in range(1, 6)),
)

STATE_COLUMNS: Final = (
    "open",
    "high",
    "low",
    "price",
    "cum_volume",
    "cum_amount",
    *(f"a{level}" for level in range(1, 6)),
    *(f"b{level}" for level in range(1, 6)),
    *(f"a{level}_v" for level in range(1, 6)),
    *(f"b{level}_v" for level in range(1, 6)),
)

BOOK_PRICE_COLUMNS: Final = tuple(
    column for level in range(1, 6) for column in (f"a{level}", f"b{level}")
)


def session_grid_size(start: str, end: str) -> int:
    start_time = datetime.strptime(start, "%H:%M:%S")
    end_time = datetime.strptime(end, "%H:%M:%S")
    return int((end_time - start_time) / timedelta(seconds=GRID_SECONDS)) + 1


N_AM_POINTS: Final = session_grid_size(AM_SESSION_START, AM_SESSION_END)
N_PM_POINTS: Final = session_grid_size(PM_SESSION_START, PM_SESSION_END)
N_GRID_POINTS: Final = N_AM_POINTS + N_PM_POINTS
assert N_AM_POINTS == 2401
assert N_PM_POINTS == 2401
assert N_GRID_POINTS == 4802

# 14:30-15:00 and 11:00-11:30 are 30 minutes = 601 inclusive 3-second points.
CLOSE30_SLICE: Final = slice(1800, N_PM_POINTS)
CLOSE30_CHURN_SLICE: Final = slice(1800, N_PM_POINTS - 1)
LUNCH_AM_SLICE: Final = slice(1800, N_AM_POINTS)
LUNCH_PM_SLICE: Final = slice(0, 601)

FEATURE_NAMES: Final[list[str]] = [
    "obd_book5_imb_tw",
    "obd_book5_imb_std",
    "obd_book5_imb_am_pm_diff",
    "obd_book5_imb_lunch_chg",
    "obd_book5_imb_close30",
    "obd_bid_top1_share_tw",
    "obd_ask_top1_share_tw",
    "obd_bid_add_rate",
    "obd_ask_add_rate",
    "obd_bid_cancel_rate",
    "obd_ask_cancel_rate",
    "obd_rel_spread_am_pm_ratio",
    "obd_rel_spread_close30",
    "obd_spread_peak_time",
    "obd_depth_lunch_chg",
    "obd_microprice_dev_close30",
    "obd_quote_churn_am_pm_ratio",
    "obd_quote_churn_close30",
    "obd_trade_imb_am_pm_diff",
    "obd_trade_imb_close30",
    "obd_flow_impact_am_pm_diff",
    "obd_pm_flow_reversal",
]

assert len(FEATURE_NAMES) == 22
assert CLOSE30_SLICE.stop - CLOSE30_SLICE.start == 601
assert LUNCH_AM_SLICE.stop - LUNCH_AM_SLICE.start == 601
assert LUNCH_PM_SLICE.stop - LUNCH_PM_SLICE.start == 601
