"""
模型研究统一入口（--arch 选择网络）。

输入:
  factors/features/*.fea  (长表 date,code,F*)
  label/label_2.fea  (D 13:00 → D+1 13:00)

输出:
  mresearch_new/model/{model_name}/

网络 (--arch):
  mlp     input → 256 → 128 → 64 → 1  (BN/ReLU/Dropout 0.1)
  resnet  input → BN → Linear → 256
          → ResBlock(256→128) → ResBlock(128→64)
          → Dropout(0.2) → Linear → 1
  xgb     截面 F* → XGBRegressor(MSE)；标签 MAD+zscore 连续 y（与 MLP 训练 y 相同）；
          早停与 MLP 相同（valid_criterion：IC+Top）。GPU 请单卡 --no-parallel

测试区间: 2024–2025 共 8 个季度（滚动 4 折验证集成）

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch_new/run.py --arch mlp

  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch_new/run.py --arch resnet \\
    --features bs5m_v2_GPRL --model-name ResNet_bs5m_v2_GPRL

  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch_new/run.py --arch xgb \\
    --features sz_240_20220101_20251231 --model-name XGB_240 \\
    --device cuda:0 --no-parallel

  # smoke
  .../python mresearch_new/run.py --arch xgb --smoke
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

warnings.filterwarnings("ignore")
np.seterr(divide="ignore", invalid="ignore")

from scripts.config import build_config  # noqa: E402
from scripts.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NN/XGB quarterly rolling train (bs5m_v2)")
    p.add_argument(
        "--features",
        default=None,
        help="features fea stem/path under factors/features (default: bs5m_v2_dedup)",
    )
    p.add_argument(
        "--label",
        default=None,
        help="label fea path (default: label/label_2.fea)",
    )
    p.add_argument(
        "--arch",
        default="mlp",
        choices=["mlp", "resnet", "xgb"],
        help="model: mlp | resnet | xgb (default: mlp)",
    )
    p.add_argument("--model-name", default=None, help="output subdir under mresearch_new/model")
    p.add_argument(
        "--devices",
        default="cuda:0,cuda:1",
        help="train GPUs, fold0-1→first, fold2-3→second (default: cuda:0,cuda:1)",
    )
    p.add_argument(
        "--device",
        default=None,
        help="single-GPU fallback (disables parallel); also used for infer",
    )
    p.add_argument("--no-parallel", action="store_true", help="disable multi-GPU fold parallel")
    p.add_argument("--smoke", action="store_true", help="1 season + few epochs")
    p.add_argument("--rebuild-cache", action="store_true", help="rebuild normalized day cache")
    p.add_argument("--xgb-n-estimators", type=int, default=None)
    p.add_argument("--xgb-max-depth", type=int, default=None)
    p.add_argument("--xgb-lr", type=float, default=None)
    p.add_argument("--xgb-subsample", type=float, default=None)
    p.add_argument("--xgb-colsample", type=float, default=None)
    p.add_argument("--xgb-min-child", type=float, default=None)
    p.add_argument("--xgb-reg-lambda", type=float, default=None)
    p.add_argument("--xgb-early-stopping", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = build_config(
        features=args.features,
        label=args.label,
        model_name=args.model_name,
        device=args.device,
        devices=None if args.device else args.devices,
        arch=args.arch,
        smoke=args.smoke,
        no_parallel=args.no_parallel,
    )
    if args.xgb_n_estimators is not None:
        cfg.xgb_n_estimators = args.xgb_n_estimators
    if args.xgb_max_depth is not None:
        cfg.xgb_max_depth = args.xgb_max_depth
    if args.xgb_lr is not None:
        cfg.xgb_learning_rate = args.xgb_lr
    if args.xgb_subsample is not None:
        cfg.xgb_subsample = args.xgb_subsample
    if args.xgb_colsample is not None:
        cfg.xgb_colsample_bytree = args.xgb_colsample
    if args.xgb_min_child is not None:
        cfg.xgb_min_child_weight = args.xgb_min_child
    if args.xgb_reg_lambda is not None:
        cfg.xgb_reg_lambda = args.xgb_reg_lambda
    if args.xgb_early_stopping is not None:
        cfg.xgb_early_stopping_rounds = args.xgb_early_stopping
    if args.rebuild_cache:
        import shutil

        if cfg.cache_dir.exists():
            shutil.rmtree(cfg.cache_dir)
            print(f"[cache] cleared {cfg.cache_dir}")
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
