"""OOS 盘位与样本外窗。模型配方是 scripts/{Name}.py，由 run.py 按文件名加载。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

QUANT_ROOT = Path("/home/wzw/Quant")
OOS_ROOT = QUANT_ROOT / "OOS"
MRESEARCH_ROOT = QUANT_ROOT / "mresearch"
SCRIPTS_DIR = Path(__file__).resolve().parent
RESERVED_RECIPE_STEMS = {"spec", "run", "backtest"}

MODEL_ROOT = OOS_ROOT / "model"
RESULT_ROOT = OOS_ROOT / "results"
CACHE_ROOT = OOS_ROOT / "cache"
LOG_ROOT = OOS_ROOT / "logs"

# 样本外窗：2026-01-01～2026-08-31。2026Q3 只推理到 8 月底，不预测 9 月。
TEST_START = "20260101"
TEST_END = "20260831"
TEST_SEASONS = ["2026Q1", "2026Q2", "2026Q3"]
SEASON_LIST = [
    "2021Q1", "2021Q2", "2021Q3", "2021Q4",
    "2022Q1", "2022Q2", "2022Q3", "2022Q4",
    "2023Q1", "2023Q2", "2023Q3", "2023Q4",
    "2024Q1", "2024Q2", "2024Q3", "2024Q4",
    "2025Q1", "2025Q2", "2025Q3", "2025Q4",
    "2026Q1", "2026Q2", "2026Q3",
]
TRAIN_LOOKBACK_SEASONS = 8
N_VALID_FOLDS = 4

LABEL_PATH = QUANT_ROOT / "label" / "label_2.fea"
CALENDAR_PATH = QUANT_ROOT / "label" / "meta" / "trade_calendar.json"
# 已延伸到 20260831；只读，不从 OOS 重建。
MASK_PATH = QUANT_ROOT / "label" / "tradable_mask.fea"
MASK_META_PATH = QUANT_ROOT / "label" / "tradable_mask_meta.json"

# OOS 只跑一档：50 万、等权 top 10。不改 mresearch 的 10w/20w/100w。
CAPITAL_SPECS = {
    "50w": {"capital": 500_000, "top_n": 10},
}


def resolve_recipe_path(name: str) -> Path:
    """OOS/scripts/{Name}.py。可写 ResNet_314 或 ResNet_314.py。"""
    text = str(name).strip()
    if not text:
        raise SystemExit("未指定配方文件。")
    raw = Path(text).expanduser()
    if raw.suffix.lower() != ".py":
        raw = raw.with_suffix(".py")
    path = raw if raw.is_absolute() else SCRIPTS_DIR / raw.name
    if path.stem in RESERVED_RECIPE_STEMS:
        raise SystemExit(f"{path.name} 不是模型配方。")
    if not path.is_file():
        raise SystemExit(f"配方不存在: {path}")
    return path


def load_recipe(name: str) -> Any:
    path = resolve_recipe_path(name)
    loaded = importlib.util.spec_from_file_location(f"oos_recipe_{path.stem}", path)
    if loaded is None or loaded.loader is None:
        raise ImportError(f"cannot load {path}")
    recipe = importlib.util.module_from_spec(loaded)
    sys.modules[loaded.name] = recipe
    loaded.loader.exec_module(recipe)
    if not hasattr(recipe, "require_ready"):
        raise SystemExit(f"{path.name} 缺少 require_ready()。")
    recipe.require_ready()
    model_name = getattr(recipe, "MODEL_NAME", "")
    if model_name != path.stem:
        raise SystemExit(
            f"文件名 {path.stem} 与 MODEL_NAME={model_name!r} 不一致，"
            f"迁移时须保持 mresearch/model/{{Name}}/{{Name}}.py。"
        )
    return recipe


def apply_board(cfg: Any) -> Any:
    """把 Config 的输出根和滚动季切到 OOS；不改超参、不改 mresearch 源码。"""
    cfg.model_root = MODEL_ROOT
    cfg.cache_root = CACHE_ROOT
    cfg.calendar_path = CALENDAR_PATH
    cfg.label_path = LABEL_PATH
    cfg.season_list = list(SEASON_LIST)
    cfg.test_seasons = list(TEST_SEASONS)
    cfg.train_lookback_seasons = TRAIN_LOOKBACK_SEASONS
    cfg.n_valid_folds = N_VALID_FOLDS
    return cfg


def bind_backtest(bt: Any) -> None:
    """官方 backtest 的路径和测试窗切到 OOS，不改 mresearch 源码。"""
    bt.MODEL_ROOT = MODEL_ROOT
    bt.RESULT_ROOT = RESULT_ROOT
    bt.TEST_START = TEST_START
    bt.TEST_END = TEST_END
    bt.DEFAULT_LABEL_PATH = LABEL_PATH
    bt.LABEL_PATH = LABEL_PATH
    bt.MASK_PATH = MASK_PATH
    bt.MASK_META_PATH = MASK_META_PATH
    bt.CAPITAL_SPECS = dict(CAPITAL_SPECS)
    orig = bt.load_label_panel

    def load_label_panel(start=TEST_START, end=TEST_END, label_path=None):
        return orig(start=start, end=end, label_path=label_path)

    bt.load_label_panel = load_label_panel


def bind_fuse(fuse: Any) -> None:
    fuse.MODEL_ROOT = MODEL_ROOT
