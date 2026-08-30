"""Definitions for unadjusted SZSE open-call morning fields."""

from __future__ import annotations

from typing import Final


BATCH_NAME: Final = "tick_morning_v2"
TICK_ROOT: Final = "/home/wzw/Quant/data/raw_data/tick/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/tick_morning_v2"
MORNING_DIR: Final = f"{FIELD_ROOT}/morning"
META_DIR: Final = f"{FIELD_ROOT}/meta"

DEFAULT_START: Final = "2021-01-01"
AUCTION_START: Final = "09:15:00"
LOCK_TIME: Final = "09:20:00"
OPEN_TIME: Final = "09:25:00"
CONTINUOUS_START: Final = "09:30:00"
SESSION_END: Final = "11:30:00"
EPS: Final = 1e-12
PRICE_EPS: Final = 1e-6
MIN_FLOW_PAIRS: Final = 3
MIN_LOCK_TICKS: Final = 3

AUCTION_START_SECONDS: Final = 9 * 3600 + 15 * 60
LOCK_SECONDS: Final = 9 * 3600 + 20 * 60
OPEN_SECONDS: Final = 9 * 3600 + 25 * 60
CONTINUOUS_START_SECONDS: Final = 9 * 3600 + 30 * 60
SESSION_END_SECONDS: Final = 11 * 3600 + 30 * 60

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

FEATURE_NAMES: Final[list[str]] = [
    "auc_px_ret_pre20",
    "auc_px_range_pre20",
    "auc_px_rev_up",
    "auc_px_rev_dn",
    "auc_px_jump_std",
    "auc_px_jump_lock",
    "auc_bid_add_rate_pre20",
    "auc_bid_cnl_rate_pre20",
    "auc_bid_net_rate_pre20",
    "auc_ask_add_rate_pre20",
    "auc_ask_cnl_rate_pre20",
    "auc_ask_net_rate_pre20",
    "auc_bid_cnl_rate_lock",
    "auc_ask_cnl_rate_lock",
    "auc_px_ret_2025",
    "auc_px_rev_up_2025",
    "auc_px_rev_dn_2025",
    "auc_px_jump_open",
    "auc_bid_add_rate_2025",
    "auc_ask_add_rate_2025",
    "auc_add_imb_2025",
    "auc_unmatch_imb_2025",
    "auc_bid_add_rate_open",
    "auc_ask_add_rate_open",
    "auc_add_imb_open",
    "auc_open_vol_share_am",
]

assert len(FEATURE_NAMES) == 26
assert len(set(FEATURE_NAMES)) == 26
