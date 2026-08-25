"""Definitions for unadjusted tick order-book morning fields."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final


BATCH_NAME: Final = "tick_morning_v1"
TICK_ROOT: Final = "/home/wzw/Quant/data/raw_data/tick/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/tick_morning_v1"
MORNING_DIR: Final = f"{FIELD_ROOT}/morning"
META_DIR: Final = f"{FIELD_ROOT}/meta"

DEFAULT_START: Final = "2021-01-01"
SESSION_START: Final = "09:30:00"
SESSION_END: Final = "11:30:00"
GRID_SECONDS: Final = 3
EPS: Final = 1e-12
MIN_GRID_OBSERVATIONS: Final = 10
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
BOOK_VOLUME_COLUMNS: Final = tuple(
    column for level in range(1, 6) for column in (f"a{level}_v", f"b{level}_v")
)

FEATURE_NAMES: Final[list[str]] = [
    "ob_bbo_imb_tw",
    "ob_book5_imb_tw",
    "ob_book5_imb_last",
    "ob_book5_imb_chg",
    "ob_book5_imb_std",
    "ob_rel_spread_tw",
    "ob_rel_spread_p90",
    "ob_top1_depth_share_tw",
    "ob_depth_slope_asym_tw",
    "ob_microprice_dev_last",
    "ob_quote_churn",
    "ob_trade_imb_vol",
    "ob_trade_imb_amount",
    "ob_trade_dir_vol_share",
    "ob_flow_impact_corr",
]


def session_grid_size() -> int:
    start = datetime.strptime(SESSION_START, "%H:%M:%S")
    end = datetime.strptime(SESSION_END, "%H:%M:%S")
    return int((end - start) / timedelta(seconds=GRID_SECONDS)) + 1


N_GRID_POINTS: Final = session_grid_size()
assert N_GRID_POINTS == 2401
assert len(FEATURE_NAMES) == 15
