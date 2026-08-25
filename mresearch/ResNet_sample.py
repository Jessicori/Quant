"""
兼容入口：原 ResNet_sample.py 已解耦为模块化实现。

模块:
  config.py / calendar_utils.py / data.py / model.py / losses.py
  metrics.py / trainer.py / pipeline.py
  run_resnet.py  ← 正式入口

默认:
  特征  /home/wzw/Quant/factors/features/bs5m_v2_dedup.fea
  label /home/wzw/Quant/label/label_2.fea
  输出  /home/wzw/Quant/mresearch/model/{model_name}/
  测试  2024Q1–2025Q4（8 季滚动）
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from run_resnet import main

if __name__ == "__main__":
    main()
