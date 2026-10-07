"""MLP_22 样本内配方，供 OOS 交接。

样本内:
  mresearch/run.py --arch mlp --devices cuda:0,cuda:1
    --features sz_22_20220101_20251231 --label label_3 --model-name MLP_22
  日志: mlp_hidden=[256, 128, 64], dropout=0.1。标签是 label_3，不是 label_2。

运行: python OOS/scripts/run.py MLP_22.py

网络实现仍用 mresearch/scripts/model.py 的 MLPModel，此处只锁定超参。
input(22) → BN → 256 → 128 → 64 → 1，每层 BN / ReLU / Dropout(0.1)。
apply_to_config 会把 cfg.label_path 设回 label_3（run.py 默认先写成 label_2）。
不要把 mdl_para_*.pkl / MLP_22.pkl 拷进 OOS/model。

OOS 训练回看 8 季；label_3 历史季度前移一自然月，FEATURES 须覆盖 20231201–20260831。
当前 FEATURES 从 2024-01 起，缺 2023-12；正式重建前需补齐，training_dates.json 会记录缺项。
盘上已有的 sz_22_20260101_20260831 只从 20260105 起，不够回看。
label_3 目前到 20260820，比 OOS 窗终点 20260831 少几个交易日。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

MODEL_READY = True
MODEL_NAME = "MLP_22"
ARCH = "mlp"
FEATURES = "sz_22_20240101_20260831"
LABEL = "/home/wzw/Quant/label/label_3.fea"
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
        raise SystemExit("MLP_22 配方未就绪。")
    if not FEATURES:
        raise SystemExit("FEATURES 未填。")
    if not MODEL_NAME:
        raise SystemExit("MODEL_NAME 未填。")
    if not LABEL:
        raise SystemExit("LABEL 未填。")
    if ARCH not in {"mlp", "resnet", "xgb"}:
        raise SystemExit(f"未知 arch={ARCH!r}，须为 mlp | resnet | xgb。")


def train_jobs() -> Sequence[Mapping[str, str]]:
    return ({"name": MODEL_NAME, "arch": ARCH},)


def apply_to_config(cfg: Any, *, model_name: str, arch: str) -> Any:
    cfg.model_name = model_name
    cfg.arch = arch
    cfg.label_path = LABEL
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
