"""Field feature registry for AlphaGen (variable-length batches supported via JSON)."""

from __future__ import annotations

import json
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Type

DEFAULT_FEATURE_LIST = Path("/home/wzw/Quant/data/fields/bs5m_v1/meta/feature_list.json")

FALLBACK_BS5M_V1_NAMES: List[str] = [
    "ret_1d", "ret_5d", "ret_20d", "rev_5d",
    "vol_5d", "vol_20d", "vol_ratio_5_20", "parkinson_1d",
    "gap_open", "gap_intraday", "gap_overnight_share", "high_break_20d",
    "body_ratio", "upper_shadow", "lower_shadow", "close_loc",
    "corr_pv_intra", "vol_up_ratio", "vwap_dev", "price_vol_div",
    "amihud_1d", "turnover_1d", "turnover_5d", "amt_per_trade",
    "am_ret", "pm_ret", "am_vol_share", "am_pm_ret_diff",
    "ret_10d", "vol_10d", "vol_trend_5d", "win_rate_5d",
    "rank_ret_1d", "rank_vol_1d", "rank_amihud", "rank_vwap_dev",
    "max_bar_ret", "ret_skew_intra", "bar_up_cnt", "realized_vol_intra",
]


def load_feature_names(path: Optional[Path] = None) -> List[str]:
    p = Path(path) if path else DEFAULT_FEATURE_LIST
    if not p.exists():
        raise FileNotFoundError(f"feature_list.json not found: {p}")
    meta = json.loads(p.read_text())
    names = meta["feature_names"]
    if not names:
        raise ValueError(f"empty feature_names in {p}")
    return list(names)


def build_feature_enum(names: List[str]) -> Type[IntEnum]:
    members = {n.upper(): i for i, n in enumerate(names)}
    return IntEnum("FieldFeatureType", members)  # type: ignore[misc]


# Default batch: bs5m_v1 (40 fields)
try:
    BS5M_V1_NAMES = load_feature_names()
except FileNotFoundError:
    BS5M_V1_NAMES = FALLBACK_BS5M_V1_NAMES

FieldFeatureType = build_feature_enum(BS5M_V1_NAMES)
