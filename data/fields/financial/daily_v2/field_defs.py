"""New daily financial ratios. daily_v1 is unchanged and is not imported here.

14 columns. File date T is the source trading day; no execution-day shift.
Currency levels never leave the panel. Cross-sectional size neutralization
is not applied here; that stays on the factor layer (CSNeutralize).
"""

from __future__ import annotations

from typing import Final

BATCH_NAME: Final = "financial/daily_v2"
FIN_ROOT: Final = "/home/wzw/Quant/data/raw_data/financial/fea"
ONE_D_ROOT: Final = "/home/wzw/Quant/data/raw_data/1d/fea"
FIELD_ROOT: Final = "/home/wzw/Quant/data/fields/financial/daily_v2"
DAILY_DIR: Final = f"{FIELD_ROOT}/daily"
META_DIR: Final = f"{FIELD_ROOT}/meta"

# Eight quarterly asset-growth rates. Five annual reports would stay empty
# until about 2024; eight quarters fill earlier and match the SUE history length.
ASSET_VOL_QUARTERS: Final = 8

FEATURE_NAMES: Final[list[str]] = [
    "f_npm",
    "f_roe_chg",
    "f_gpm_chg",
    "f_ato_chg",
    "f_gp_yoy",
    "f_eq_yoy",
    "f_da_chg",
    "f_ibd_ta",
    "f_nr_share",
    "f_np_sq_yoy_acc",
    "f_np_ded_sq_yoy_acc",
    "f_sue_rev",
    "f_sue_np_ded",
    "f_asset_yoy_vol",
]

assert len(FEATURE_NAMES) == 14
assert "f_ato" not in FEATURE_NAMES
assert "f_fcfp" not in FEATURE_NAMES
