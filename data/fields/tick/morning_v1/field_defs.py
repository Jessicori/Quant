"""Canonical unadjusted morning tick fields (continuous book + open call)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final


BATCH_NAME: Final = "tick/morning_v1"
TICK_ROOT: Final = "/home/wzw/Quant/data/raw_data/tick/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/tick/morning_v1"
MORNING_DIR: Final = f"{FIELD_ROOT}/morning"
META_DIR: Final = f"{FIELD_ROOT}/meta"

DEFAULT_START: Final = "2021-01-01"
AUCTION_START: Final = "09:15:00"
LOCK_TIME: Final = "09:20:00"
OPEN_TIME: Final = "09:25:00"
SESSION_START: Final = "09:30:00"
SESSION_END: Final = "11:30:00"
GRID_SECONDS: Final = 3
EPS: Final = 1e-12
PRICE_EPS: Final = 1e-6
MIN_GRID_OBSERVATIONS: Final = 10
IMPACT_NOTIONAL_10W: Final = 100_000.0
IMPACT_NOTIONAL_50W: Final = 500_000.0

AUCTION_START_SECONDS: Final = 9 * 3600 + 15 * 60
LOCK_SECONDS: Final = 9 * 3600 + 20 * 60
OPEN_SECONDS: Final = 9 * 3600 + 25 * 60
CONTINUOUS_START_SECONDS: Final = 9 * 3600 + 30 * 60
SESSION_START_SECONDS: Final = CONTINUOUS_START_SECONDS
SESSION_END_SECONDS: Final = 11 * 3600 + 30 * 60
OPEN30_END_SECONDS: Final = 10 * 3600
CLOSE15_START_SECONDS: Final = 11 * 3600 + 15 * 60
CLOSE5_START_SECONDS: Final = 11 * 3600 + 25 * 60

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

# ob_* : 09:30-11:30 continuous grid. auc_* : 09:15-09:25 call (V_am through 11:30).
FEATURE_NAMES: Final[list[str]] = [
    "ob_bbo_imb_tw",
    "ob_book5_imb_tw",
    "ob_book5_imb_last",
    "ob_book5_imb_chg",
    "ob_book5_imb_std",
    "ob_book5_amt_imb_tw",
    "ob_book5_imb_slope_tw",
    "ob_book5_amt_log_tw",
    "ob_book5_amt_log_ratio_tw",
    "ob_spread_x_depth_tw",
    "ob_rel_spread_tw",
    "ob_rel_spread_p90",
    "ob_top1_depth_share_tw",
    "ob_bid_avg_price_lvl_tw",
    "ob_ask_avg_price_lvl_tw",
    "ob_buy_slip_10w_tw",
    "ob_buy_slip_50w_tw",
    "ob_sell_slip_10w_tw",
    "ob_sell_slip_50w_tw",
    "ob_microprice_dev_tw",
    "ob_wmid15_dev_tw",
    "ob_microprice_tilt_tw",
    "ob_quote_churn",
    "ob_trade_imb_vol",
    "ob_trade_imb_amount",
    "ob_trade_dir_vol_share",
    "auc_px_ret_pre20",
    "auc_px_range_pre20",
    "auc_px_rev_up",
    "auc_px_ret_2025",
    "auc_px_rev_up_2025",
    "auc_unmatch_imb_2025",
    "auc_open_vol_share_am",
]

DROPPED_FIELDS: Final[tuple[str, ...]] = (
    "ob_depth_slope_asym_tw",
    "ob_microprice_dev_last",
    "ob_flow_impact_corr",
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
    "auc_px_rev_dn_2025",
    "auc_px_jump_open",
    "auc_bid_add_rate_2025",
    "auc_ask_add_rate_2025",
    "auc_add_imb_2025",
    "auc_bid_add_rate_open",
    "auc_ask_add_rate_open",
    "auc_add_imb_open",
)


def session_grid_size() -> int:
    start = datetime.strptime(SESSION_START, "%H:%M:%S")
    end = datetime.strptime(SESSION_END, "%H:%M:%S")
    return int((end - start) / timedelta(seconds=GRID_SECONDS)) + 1


def _slot_at(seconds: int) -> int:
    return int((seconds - SESSION_START_SECONDS) / GRID_SECONDS)


N_GRID_POINTS: Final = session_grid_size()
OPEN30_END_SLOT: Final = _slot_at(OPEN30_END_SECONDS)
CLOSE15_START_SLOT: Final = _slot_at(CLOSE15_START_SECONDS)
CLOSE5_START_SLOT: Final = _slot_at(CLOSE5_START_SECONDS)
N_MINUTE_SAMPLES: Final = 120
MINUTE_SAMPLE_SECOND: Final = 30
SLIP_SAMPLE_SLOTS: Final = tuple(
    int((minute * 60 + MINUTE_SAMPLE_SECOND) / GRID_SECONDS)
    for minute in range(N_MINUTE_SAMPLES)
)

assert N_GRID_POINTS == 2401
assert OPEN30_END_SLOT == 600
assert CLOSE15_START_SLOT == 2100
assert CLOSE5_START_SLOT == 2300
assert SLIP_SAMPLE_SLOTS[0] == 10
assert SLIP_SAMPLE_SLOTS[-1] == 2390
assert len(SLIP_SAMPLE_SLOTS) == 120
assert len(FEATURE_NAMES) == 33
assert len(set(FEATURE_NAMES)) == 33
for name in DROPPED_FIELDS:
    assert name not in FEATURE_NAMES
