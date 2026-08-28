"""单折训练循环。"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.utils.data as Data
from torch.autograd import Variable
from tqdm import tqdm

from .data import FeatureLabelStore
from .losses import wpcc
from .metrics import valid_criterion
from .model import build_model
from .xgb_model import build_xgb_model, save_xgb_model, xgb_predict


def _eval_xgb_valid(
    model,
    store: FeatureLabelStore,
    valid_dates: Sequence[str],
    *,
    top_pct: float,
    ic_weight: float,
    top_weight: float,
) -> tuple[float, float, float]:
    scores, ics, tops = [], [], []
    for date in valid_dates:
        try:
            x, _, codes, _ = store.get_xy(date)
        except KeyError:
            continue
        x_np = np.asarray(x, dtype=np.float32).squeeze(0)
        pred = pd.Series(xgb_predict(model, x_np), index=codes)
        real = store.label_panel.loc[date]
        sc, ic, top = valid_criterion(
            pred,
            real,
            top_pct=top_pct,
            ic_weight=ic_weight,
            top_weight=top_weight,
        )
        scores.append(sc)
        ics.append(ic)
        tops.append(top)
    if not scores:
        return -1e9, 0.0, 0.0
    return float(np.mean(scores)), float(np.mean(ics)), float(np.mean(tops))


def train_one_fold_xgb(
    store: FeatureLabelStore,
    train_dates: Sequence[str],
    valid_dates: Sequence[str],
    model_path: Path,
    *,
    device: str,
    n_estimators: int = 500,
    max_depth: int = 4,
    learning_rate: float = 0.03,
    subsample: float = 0.7,
    colsample_bytree: float = 0.3,
    min_child_weight: float = 20.0,
    reg_lambda: float = 3.0,
    early_stopping_rounds: int = 50,
    n_jobs: int = -1,
    seed: int = 42,
    objective: str = "rank:pairwise",
    relevance_bins: int = 31,
    top_pct: float = 0.10,
    ic_weight: float = 1.0,
    top_weight: float = 10.0,
    tag: str = "",
) -> object:
    """按日 group → XGBRanker(rank:pairwise) + NDCG early stop → joblib 落盘。

    训练 relevance 来自 MAD+zscore 后的日内分档；valid IC 仍对原始 y。
    """
    prefix = f"{tag} " if tag else ""
    print(
        f"{prefix}pack train_days={len(train_dates)} valid_days={len(valid_dates)} "
        f"label=MAD+zscore(k={store.made_k}) rank bins={relevance_bins} ...",
        flush=True,
    )
    x_train, y_train, train_groups, _ = store.get_xy_multi_grouped(
        train_dates, relevance_bins=relevance_bins
    )
    x_valid, y_valid, valid_groups, _ = store.get_xy_multi_grouped(
        valid_dates, relevance_bins=relevance_bins
    )
    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int32)
    x_valid = np.asarray(x_valid, dtype=np.float32)
    y_valid = np.asarray(y_valid, dtype=np.int32)
    print(
        f"{prefix}X_train={x_train.shape} groups={len(train_groups)} "
        f"X_valid={x_valid.shape} groups={len(valid_groups)} "
        f"objective={objective} bins={relevance_bins} device={device} "
        f"depth={max_depth} lr={learning_rate} subsample={subsample} "
        f"colsample={colsample_bytree} min_child={min_child_weight} "
        f"reg_lambda={reg_lambda}",
        flush=True,
    )

    model = build_xgb_model(
        objective=objective,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        early_stopping_rounds=early_stopping_rounds,
        n_jobs=n_jobs,
        device=device,
        seed=seed,
    )
    model.fit(
        x_train,
        y_train,
        group=train_groups,
        eval_set=[(x_valid, y_valid)],
        eval_group=[valid_groups],
        verbose=False,
    )
    best_iter = getattr(model, "best_iteration", None)
    if best_iter is None:
        best_iter = n_estimators - 1

    valid_score, valid_ic, valid_top = _eval_xgb_valid(
        model,
        store,
        valid_dates,
        top_pct=top_pct,
        ic_weight=ic_weight,
        top_weight=top_weight,
    )
    save_xgb_model(model, model_path)
    print(
        f"{prefix}Best valid_score={valid_score:.5f} ic={valid_ic:.5f} "
        f"top={valid_top:.5f} @ trees={best_iter + 1} → {model_path.name}",
        flush=True,
    )
    return model


def train_one_fold(
    store: FeatureLabelStore,
    train_dates: Sequence[str],
    valid_dates: Sequence[str],
    model_path: Path,
    *,
    device: str,
    lr: float,
    max_epochs: int,
    patience: int,
    batch_size: int = 1,
    top_pct: float = 0.10,
    ic_weight: float = 1.0,
    top_weight: float = 10.0,
    arch: str = "mlp",
    mlp_hidden: Sequence[int] = (256, 128, 64),
    mlp_dropout: float = 0.1,
    resnet_stem: int = 256,
    resnet_dims: Sequence[int] = (128, 64),
    resnet_dropout: float = 0.2,
    tag: str = "",
    tqdm_position: Optional[int] = None,
) -> torch.nn.Module:
    prefix = f"{tag} " if tag else ""
    train_loader = Data.DataLoader(
        dataset=list(train_dates),
        batch_size=batch_size,
        shuffle=True,
    )
    valid_loader = Data.DataLoader(
        dataset=list(valid_dates),
        batch_size=1,
        shuffle=False,
    )

    net = build_model(
        arch,
        store.input_dim,
        hidden_dims=mlp_hidden,
        dropout=mlp_dropout,
        resnet_stem=resnet_stem,
        resnet_dims=resnet_dims,
        resnet_dropout=resnet_dropout,
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    net.to(device)

    dtype = torch.FloatTensor
    best_score = -1e9
    best_epoch = 0
    best_ic = 0.0
    best_top = 0.0

    for epoch in range(1, max_epochs + 1):
        net.train()
        train_losses: List[float] = []
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        for _, batch_dates in tqdm(
            enumerate(train_loader, 1),
            total=len(train_loader),
            desc=f"{prefix}Ep{epoch} train",
            leave=False,
            position=tqdm_position if tqdm_position is not None else 0,
            dynamic_ncols=True,
        ):
            # DataLoader 对 str list 会返回 list/tuple of strings
            dates = list(batch_dates) if not isinstance(batch_dates, str) else [batch_dates]
            data_np, target_np, _ = store.get_xy_multi(dates)
            data = torch.from_numpy(data_np).type(dtype)
            target = torch.from_numpy(target_np).type(dtype).unsqueeze(1)
            data = Variable(data.to(device))
            target = Variable(target.to(device))

            output = net(data)
            loss = wpcc(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
            del data, target, output
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

        net.eval()
        scores, ics, tops = [], [], []
        with torch.no_grad():
            for _, valid_batch in tqdm(
                enumerate(valid_loader, 1),
                total=len(valid_loader),
                desc=f"{prefix}Ep{epoch} valid",
                leave=False,
                position=tqdm_position if tqdm_position is not None else 0,
                dynamic_ncols=True,
            ):
                valid_date = valid_batch[0] if not isinstance(valid_batch, str) else valid_batch
                try:
                    x, _, codes, _ = store.get_xy(valid_date)
                except KeyError:
                    continue
                x_t = torch.from_numpy(x).type(dtype).squeeze(0).to(device)
                pred = pd.Series(
                    net(x_t).flatten().detach().cpu().numpy(),
                    index=codes,
                )
                real = store.label_panel.loc[valid_date]
                sc, ic, top = valid_criterion(
                    pred,
                    real,
                    top_pct=top_pct,
                    ic_weight=ic_weight,
                    top_weight=top_weight,
                )
                scores.append(sc)
                ics.append(ic)
                tops.append(top)

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        valid_score = float(np.mean(scores)) if scores else -1e9
        valid_ic = float(np.mean(ics)) if ics else 0.0
        valid_top = float(np.mean(tops)) if tops else 0.0
        print(
            f"{prefix}[{epoch:>2}/{max_epochs}] train_loss={train_loss:.5f} "
            f"valid_score={valid_score:.5f} ic={valid_ic:.5f} top={valid_top:.5f}",
            flush=True,
        )

        if valid_score > best_score:
            best_score = valid_score
            best_ic = valid_ic
            best_top = valid_top
            best_epoch = epoch
            torch.save(net.state_dict(), model_path)

        if epoch - best_epoch >= patience:
            print(f"{prefix}early stop at epoch {epoch} (best={best_epoch})", flush=True)
            break

    print(
        f"{prefix}Best valid_score={best_score:.5f} ic={best_ic:.5f} "
        f"top={best_top:.5f} @ epoch {best_epoch} → {model_path.name}",
        flush=True,
    )
    # reload best
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    return net
