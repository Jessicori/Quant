"""ResNet_314 样本内配方，供 OOS 交接。

归档: mresearch/model/ResNet_314/ResNet_314.py
运行: 复制到 OOS/scripts/ResNet_314.py（文件名保持不变），
      python OOS/scripts/run.py ResNet_314.py

这是配方，不是 2024–2025 权重。OOS 仍走 mresearch 引擎：
  input → BN → Linear(314→256) → ReLU
  → ResBlock(256→128) → ResBlock(128→64)
  → Dropout(0.2) → Linear → 1
网络实现仍用 mresearch/scripts/model.py 的 ResNetModel，此处只锁定超参。
不要把 mdl_para_*.pkl / ResNet_314.pkl 拷进 OOS/model。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

MODEL_READY = True
MODEL_NAME = "ResNet_314"
ARCH = "resnet"
# IS 用 sz_314_20220101_20251231；OOS 用已就绪、覆盖到 20260831 的宽表
FEATURES = "sz_314_20240101_20260831"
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

# 下列字段本模型不用，保留配方接口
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
        raise SystemExit("ResNet_314 配方未就绪。")
    if not FEATURES:
        raise SystemExit("FEATURES 未填。")
    if not MODEL_NAME:
        raise SystemExit("MODEL_NAME 未填。")
    _check_arch(ARCH)


def _check_arch(arch: str) -> None:
    if arch not in {"mlp", "resnet", "xgb"}:
        raise SystemExit(f"未知 arch={arch!r}，须为 mlp | resnet | xgb。")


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
