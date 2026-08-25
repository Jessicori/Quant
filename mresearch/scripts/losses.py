"""训练损失。"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_dis(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x - x.mean()
    y = y - y.mean()
    x = F.normalize(x.reshape([-1]), dim=-1)
    y = F.normalize(y.reshape([-1]), dim=-1)
    return 1 - torch.dot(x, y)


def wpcc(preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Weighted Pearson correlation loss（越大越好 → 取负）。"""
    _, argsort = torch.sort(preds, descending=True, dim=0)
    argsort = argsort.squeeze()
    weight = torch.zeros(preds.shape, device=preds.device)
    n = preds.shape[0]
    weight_new = torch.tensor(
        [0.5 ** ((i - 1) / (n - 1)) for i in range(1, n + 1)],
        device=preds.device,
    ).unsqueeze(dim=1)
    weight[argsort, :] = weight_new
    wcov = (preds * y * weight).sum(dim=0) / weight.sum(dim=0) - (
        (preds * weight).sum(dim=0) / weight.sum(dim=0)
    ) * ((y * weight).sum(dim=0) / weight.sum(dim=0))
    pred_std = torch.sqrt(
        ((preds - preds.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
    )
    y_std = torch.sqrt(
        ((y - y.mean(dim=0)) ** 2 * weight).sum(dim=0) / weight.sum(dim=0)
    )
    return -(wcov / (pred_std * y_std + 1e-8)).mean()
