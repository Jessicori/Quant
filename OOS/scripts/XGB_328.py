"""XGB_328 样本内配方，供 OOS 交接。

样本内:
  mresearch/run.py --arch xgb --devices cuda:0
    --features sz_328_20220101_20251231 --model-name XGB_328
  标签 label_2。检查点是 XGBRegressor(reg:squarederror)，
  max_depth=4, learning_rate=0.03, subsample=0.7, colsample_bytree=0.3,
  min_child_weight=20, reg_lambda=3。n_estimators 上限 500，
  早停 patience=50 棵树；某一折实际停在 360，不把 360 写成上限。

运行: python OOS/scripts/run.py XGB_328.py
run.py 对 xgb 会关多卡并行。不要把 mdl_para_*.pkl / XGB_328.pkl 拷进 OOS/model。

OOS 训练回看 8 季，FEATURES 须覆盖 20240101–20260831。
盘上已有的 sz_328_20260101_20260831 只从 20260105 起，不够回看。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

MODEL_READY = True
MODEL_NAME = "XGB_328"
ARCH = "xgb"
FEATURES = "sz_328_20240101_20260831"
FUSE_PARENTS: Optional[Sequence[Mapping[str, str]]] = None

RESNET_STEM = 256
RESNET_DIMS = [128, 64]
RESNET_DROPOUT = 0.2
LR = 5e-3
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 5
MADE_K = 5.0
SEED = 42
BATCH_SIZE = 1

MLP_HIDDEN = [256, 128, 64]
MLP_DROPOUT = 0.1
XGB_MAX_DEPTH = 4
XGB_LEARNING_RATE = 0.03
XGB_N_ESTIMATORS = 500
XGB_SUBSAMPLE = 0.7
XGB_COLSAMPLE_BYTREE = 0.3
XGB_MIN_CHILD_WEIGHT = 20.0
XGB_REG_LAMBDA = 3.0
XGB_EARLY_STOPPING_ROUNDS = 50


def require_ready() -> None:
    if not MODEL_READY:
        raise SystemExit("XGB_328 配方未就绪。")
    if not FEATURES:
        raise SystemExit("FEATURES 未填。")
    if not MODEL_NAME:
        raise SystemExit("MODEL_NAME 未填。")
    if ARCH not in {"mlp", "resnet", "xgb"}:
        raise SystemExit(f"未知 arch={ARCH!r}，须为 mlp | resnet | xgb。")


def train_jobs() -> Sequence[Mapping[str, str]]:
    return ({"name": MODEL_NAME, "arch": ARCH},)


def apply_to_config(cfg: Any, *, model_name: str, arch: str) -> Any:
    cfg.model_name = model_name
    cfg.arch = arch
    cfg.resnet_stem = RESNET_STEM
    cfg.resnet_dims = list(RESNET_DIMS)
    cfg.resnet_dropout = RESNET_DROPOUT
    cfg.lr = LR
    cfg.max_epochs = MAX_EPOCHS
    cfg.early_stop_patience = EARLY_STOP_PATIENCE
    cfg.batch_size = BATCH_SIZE
    cfg.made_k = MADE_K
    cfg.seed = SEED
    cfg.mlp_hidden = list(MLP_HIDDEN)
    cfg.mlp_dropout = MLP_DROPOUT
    cfg.xgb_max_depth = XGB_MAX_DEPTH
    cfg.xgb_learning_rate = XGB_LEARNING_RATE
    cfg.xgb_n_estimators = XGB_N_ESTIMATORS
    cfg.xgb_subsample = XGB_SUBSAMPLE
    cfg.xgb_colsample_bytree = XGB_COLSAMPLE_BYTREE
    cfg.xgb_min_child_weight = XGB_MIN_CHILD_WEIGHT
    cfg.xgb_reg_lambda = XGB_REG_LAMBDA
    cfg.xgb_early_stopping_rounds = XGB_EARLY_STOPPING_ROUNDS
    return cfg
