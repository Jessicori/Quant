"""单折训练循环。"""
from __future__ import annotations

import random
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
from .xgb_model import build_xgb_model, load_xgb_model, save_xgb_model, xgb_predict


def _eval_xgb_valid(
    model,
    store: FeatureLabelStore,
    valid_dates: Sequence[str],
    *,
    top_pct: float,
    ic_weight: float,
    top_weight: float,
    criterion: str = "ic_top",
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
            criterion=criterion,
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
    objective: str = "reg:squarederror",
    top_pct: float = 0.10,
    ic_weight: float = 1.0,
    top_weight: float = 10.0,
    criterion: str = "ic_top",
    tag: str = "",
) -> object:
    """XGBRegressor(MSE) + 与 MLP 相同的 valid_criterion 早停，joblib 落盘。

    训练标签与 MLP 相同：截面 MAD+zscore 连续 y；验证 IC/Top 仍对原始 y。
    每 eval_interval 棵树在验证日上算一次 valid_score，patience 按树数计。
    """
    prefix = f"{tag} " if tag else ""
    print(
        f"{prefix}pack train_days={len(train_dates)} valid_days={len(valid_dates)} "
        f"label=MAD+zscore(k={store.made_k}) objective={objective} ...",
        flush=True,
    )
    x_train, y_train, _ = store.get_xy_multi(train_dates)
    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    eval_interval = max(1, min(10, int(early_stopping_rounds)))
    print(
        f"{prefix}X_train={x_train.shape} "
        f"objective={objective} device={device} "
        f"depth={max_depth} lr={learning_rate} subsample={subsample} "
        f"colsample={colsample_bytree} min_child={min_child_weight} "
        f"reg_lambda={reg_lambda} eval_every={eval_interval} trees "
        f"patience={early_stopping_rounds} trees",
        flush=True,
    )

    model = build_xgb_model(
        objective=objective,
        n_estimators=eval_interval,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        n_jobs=n_jobs,
        device=device,
        seed=seed,
    )

    best_score = -1e9
    best_ic = 0.0
    best_top = 0.0
    best_trees = 0
    trees_done = 0
    xgb_model = None

    while trees_done < n_estimators:
        step = min(eval_interval, n_estimators - trees_done)
        # xgb_model 续训时 n_estimators = 本轮新加的树数，不是累计总数
        model.set_params(n_estimators=step)
        model.fit(
            x_train,
            y_train,
            xgb_model=xgb_model,
            verbose=False,
        )
        trees_done += step
        xgb_model = model.get_booster()
        model.set_params(n_estimators=trees_done)

        valid_score, valid_ic, valid_top = _eval_xgb_valid(
            model,
            store,
            valid_dates,
            top_pct=top_pct,
            ic_weight=ic_weight,
            top_weight=top_weight,
            criterion=criterion,
        )
        print(
            f"{prefix}[{trees_done:>3}/{n_estimators}] "
            f"valid_score={valid_score:.5f} ic={valid_ic:.5f} top={valid_top:.5f}",
            flush=True,
        )

        if valid_score > best_score:
            best_score = valid_score
            best_ic = valid_ic
            best_top = valid_top
            best_trees = trees_done
            save_xgb_model(model, model_path)

        if trees_done - best_trees >= early_stopping_rounds:
            print(
                f"{prefix}early stop at trees={trees_done} (best={best_trees})",
                flush=True,
            )
            break

    if best_trees <= 0:
        save_xgb_model(model, model_path)
        best_trees = trees_done
        best_score, best_ic, best_top = _eval_xgb_valid(
            model,
            store,
            valid_dates,
            top_pct=top_pct,
            ic_weight=ic_weight,
            top_weight=top_weight,
            criterion=criterion,
        )

    model = load_xgb_model(model_path)
    print(
        f"{prefix}Best valid_score={best_score:.5f} ic={best_ic:.5f} "
        f"top={best_top:.5f} @ trees={best_trees} → {model_path.name}",
        flush=True,
    )
    return model


def apply_train_seed(seed: int, device: str) -> tuple[torch.Generator, torch.Generator]:
    """Seed one fold from the caller seed. Parallel folds do not offset it.

    Weight init and date shuffle each get a generator started at ``seed``.
    CUDA seeding touches only ``device``, so another fold on a different GPU
    is not reseeded. ``torch.manual_seed`` is avoided because it resets every GPU.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be an integer >= 0, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    init_g = torch.Generator()
    init_g.manual_seed(seed)
    shuffle_g = torch.Generator()
    shuffle_g.manual_seed(seed)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
        with torch.cuda.device(index):
            torch.cuda.manual_seed(seed)
    return init_g, shuffle_g


def train_one_fold(
    store: FeatureLabelStore,
    train_dates: Sequence[str],
    valid_dates: Sequence[str],
    model_path: Path,
    *,
    device: str,
    seed: int = 42,
    lr: float,
    max_epochs: int,
    patience: int,
    batch_size: int = 1,
    top_pct: float = 0.10,
    ic_weight: float = 1.0,
    top_weight: float = 10.0,
    criterion: str = "ic_top",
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
    init_g, shuffle_g = apply_train_seed(seed, device)
    train_loader = Data.DataLoader(
        dataset=list(train_dates),
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_g,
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
        generator=init_g,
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
                    criterion=criterion,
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
