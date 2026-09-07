"""Canonical unadjusted daily tick fields (continuous book + close call)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final


BATCH_NAME: Final = "tick/daily_v1"
TICK_ROOT: Final = "/home/wzw/Quant/data/raw_data/tick/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/tick/daily_v1"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

DEFAULT_START: Final = "2021-01-01"
AM_SESSION_START: Final = "09:30:00"
AM_SESSION_END: Final = "11:30:00"
PM_SESSION_START: Final = "13:00:00"
PM_SESSION_END: Final = "14:57:00"
CLOSE30_START: Final = "14:30:00"
CLOSE12_START: Final = "14:45:00"
CALL_START: Final = "14:57:00"
CLOSE_TIME: Final = "15:00:00"
PANEL_START: Final = AM_SESSION_START
PANEL_END: Final = CLOSE_TIME
GRID_SECONDS: Final = 3
EPS: Final = 1e-12
PRICE_EPS: Final = 1e-6
MIN_GRID_OBSERVATIONS: Final = 10
MIN_STABLE_PAIRS: Final = 30

AM_START_SECONDS: Final = 9 * 3600 + 30 * 60
AM_END_SECONDS: Final = 11 * 3600 + 30 * 60
PM_START_SECONDS: Final = 13 * 3600
PM_END_SECONDS: Final = 14 * 3600 + 57 * 60
CLOSE30_START_SECONDS: Final = 14 * 3600 + 30 * 60
CLOSE12_START_SECONDS: Final = 14 * 3600 + 45 * 60
CALL_START_SECONDS: Final = PM_END_SECONDS
CLOSE_SECONDS: Final = 15 * 3600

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


def _pm_slot(seconds: int) -> int:
    return int((seconds - PM_START_SECONDS) / GRID_SECONDS)


N_AM_POINTS: Final = session_grid_size(AM_SESSION_START, AM_SESSION_END)
N_PM_POINTS: Final = session_grid_size(PM_SESSION_START, PM_SESSION_END)
N_GRID_POINTS: Final = N_AM_POINTS + N_PM_POINTS
CLOSE30_START_SLOT: Final = _pm_slot(CLOSE30_START_SECONDS)
CLOSE12_START_SLOT: Final = _pm_slot(CLOSE12_START_SECONDS)
CLOSE30_SLICE: Final = slice(CLOSE30_START_SLOT, N_PM_POINTS)
CLOSE12_SLICE: Final = slice(CLOSE12_START_SLOT, N_PM_POINTS)
CLOSE30_CHURN_SLICE: Final = slice(CLOSE30_START_SLOT, N_PM_POINTS - 1)
CLOSE12_RET_SLICE: Final = slice(CLOSE12_START_SLOT, N_PM_POINTS - 1)

FEATURE_NAMES: Final[list[str]] = [
    "obd_bbo_imb_tw",
    "obd_book5_imb_tw",
    "obd_book5_imb_std",
    "obd_book5_amt_imb_tw",
    "obd_bid_add_rate",
    "obd_ask_add_rate",
    "obd_bid_cancel_rate",
    "obd_ask_cancel_rate",
    "obd_rel_spread_close30",
    "obd_quote_churn_close30",
    "obd_ret_1445_1457",
    "obd_rv_1445_1457",
    "obd_vol_share_1445_1457",
    "cac_px_ret",
    "cac_unmatch_imb",
    "cac_vol_share",
]

DROPPED_FIELDS: Final[tuple[str, ...]] = (
    "obd_book5_imb_am_pm_diff",
    "obd_book5_imb_lunch_chg",
    "obd_book5_imb_close30",
    "obd_bid_top1_share_tw",
    "obd_ask_top1_share_tw",
    "obd_rel_spread_am_pm_ratio",
    "obd_spread_peak_time",
    "obd_depth_lunch_chg",
    "obd_microprice_dev_close30",
    "obd_quote_churn_am_pm_ratio",
    "obd_trade_imb_am_pm_diff",
    "obd_trade_imb_close30",
    "obd_flow_impact_am_pm_diff",
    "obd_pm_flow_reversal",
    "cac_px_range",
    "cac_px_rev_up",
    "cac_px_ret_vs_cont",
)

assert N_AM_POINTS == 2401
assert N_PM_POINTS == 2341
assert N_GRID_POINTS == 4742
assert CLOSE30_START_SLOT == 1800
assert CLOSE12_START_SLOT == 2100
assert CLOSE30_SLICE.stop - CLOSE30_SLICE.start == 541
assert CLOSE12_SLICE.stop - CLOSE12_SLICE.start == 241
assert len(FEATURE_NAMES) == 16
assert len(set(FEATURE_NAMES)) == 16
for name in DROPPED_FIELDS:
    assert name not in FEATURE_NAMES
