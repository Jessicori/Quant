"""滞留调仓盘位。不随模型变；IS / OOS 只换分数根和窗。"""
from __future__ import annotations

from pathlib import Path

QUANT_ROOT = Path("/home/wzw/Quant")
TRADE_ROOT = QUANT_ROOT / "trade"
MRESEARCH_ROOT = QUANT_ROOT / "mresearch"
OOS_ROOT = QUANT_ROOT / "OOS"
LABEL_PATH = QUANT_ROOT / "label" / "label_2.fea"
MASK_PATH = QUANT_ROOT / "label" / "tradable_mask.fea"
MASK_META_PATH = MASK_PATH.parent / "tradable_mask_meta.json"

CAPITAL = 500_000
TOP_N = 10
KEEP_N = 500
BUY_START_RANK = 1
LOT_SIZE = 100

OPEN_COMMISSION = 0.0001
CLOSE_COMMISSION = 0.0001
CLOSE_TAX = 0.0005
MIN_COMMISSION = 5.0

BOARDS = {
    "is": {
        "model_root": MRESEARCH_ROOT / "model",
        "result_root": TRADE_ROOT / "results" / "is",
        "test_start": "20240101",
        "test_end": "20251231",
    },
    "oos": {
        "model_root": OOS_ROOT / "model",
        "result_root": TRADE_ROOT / "results" / "oos",
        "test_start": "20260101",
        "test_end": "20260831",
    },
}
