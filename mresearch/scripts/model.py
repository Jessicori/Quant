"""截面打分网络：默认 MLP；ResNet 可选。"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_weights(module: nn.Module, generator: torch.Generator | None = None) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, generator=generator)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


class MLPModel(nn.Module):
    """
    轻量 MLP，适配低维因子（~50–100）。
    默认: input → 256 → 128 → 64 → 1，带 BN / Dropout。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (256, 128, 64),
        dropout: float = 0.1,
        output_dim: int = 1,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dim)

        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)
        _init_weights(self, generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.input_bn(x))


class ResBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear1 = nn.Linear(in_features, out_features)
        self.bn1 = nn.BatchNorm1d(out_features)
        self.linear2 = nn.Linear(out_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.shortcut = nn.Sequential()
        if in_features != out_features:
            self.shortcut = nn.Sequential(
                nn.Linear(in_features, out_features),
                nn.BatchNorm1d(out_features),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.linear1(x)))
        x = self.bn2(self.linear2(x))
        x = F.relu(x + residual)
        return x


class ResNetModel(nn.Module):
    """
    截面 ResNet。
    默认: input → BN → Linear → 256
         → ResBlock(256→128) → ResBlock(128→64)
         → Dropout(0.2) → Linear → 1
    """

    def __init__(
        self,
        input_dim: int,
        stem_dim: int = 256,
        res_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
        output_dim: int = 1,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        if not res_dims:
            raise ValueError("res_dims must be non-empty")
        self.input_bn = nn.BatchNorm1d(input_dim)
        self.input_linear = nn.Linear(input_dim, stem_dim)
        blocks: list[nn.Module] = []
        prev = stem_dim
        for h in res_dims:
            blocks.append(ResBlock(prev, h))
            prev = h
        self.res_blocks = nn.Sequential(*blocks)
        self.output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(prev, output_dim),
        )
        _init_weights(self, generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_bn(x)
        x = F.relu(self.input_linear(x))
        x = self.res_blocks(x)
        return self.output(x)


ArchName = str


def build_model(
    arch: ArchName,
    input_dim: int,
    *,
    hidden_dims: Sequence[int] = (256, 128, 64),
    dropout: float = 0.1,
    resnet_stem: int = 256,
    resnet_dims: Sequence[int] = (128, 64),
    resnet_dropout: float = 0.2,
    generator: torch.Generator | None = None,
) -> nn.Module:
    arch = arch.lower().strip()
    if arch in ("mlp", "mlpmodel"):
        return MLPModel(input_dim, hidden_dims=hidden_dims, dropout=dropout, generator=generator)
    if arch in ("resnet", "resnetmodel"):
        return ResNetModel(
            input_dim,
            stem_dim=resnet_stem,
            res_dims=resnet_dims,
            dropout=resnet_dropout,
            generator=generator,
        )
    if arch in ("xgb", "xgboost", "xgbregressor"):
        raise ValueError(
            "arch=xgb is not a torch Module; use scripts.xgb_model.build_xgb_model "
            "and the XGB train/infer branch in trainer/pipeline"
        )
    raise ValueError(f"unknown arch={arch!r}, expect mlp|resnet|xgb")
