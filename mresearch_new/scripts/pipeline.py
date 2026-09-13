"""季度滚动训练 + 推理主流程。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .calendar_utils import (
    get_season_dates,
    get_train_dates,
    get_valid_fold_seasons,
    load_trade_days,
)
from .config import Config
from .data import FeatureLabelStore
from .model import build_model
from .trainer import train_one_fold, train_one_fold_xgb
from .xgb_model import is_xgb_arch, load_xgb_model, xgb_predict


def _model_ckpt_name(test_start: str, test_end: str, fold: int) -> str:
    return f"mdl_para_{test_start}_{test_end}_{fold}.pkl"


def _fold_device(fold_i: int, devices: Sequence[str]) -> str:
    """fold0-1 → devices[0]，fold2-3 → devices[1]（单卡则全部落到 devices[0]）。"""
    if len(devices) == 1:
        return devices[0]
    return devices[0] if fold_i < 2 else devices[1]


def _prepare_fold_jobs(
    folds: Sequence[Sequence[str]],
    train_all: Sequence[str],
    date_list: Sequence[str],
    store: FeatureLabelStore,
    cfg: Config,
    test_start: str,
    test_end: str,
    devices: Sequence[str],
) -> List[dict]:
    jobs: List[dict] = []
    for fold_i, fold_seasons in enumerate(folds):
        valid_dates: List[str] = []
        for s in fold_seasons:
            valid_dates.extend(get_season_dates(s, date_list))
        valid_dates = store.intersect_dates(valid_dates)
        train_dates = [d for d in train_all if d not in set(valid_dates)]
        ckpt = cfg.model_dir / _model_ckpt_name(test_start, test_end, fold_i)
        device = _fold_device(fold_i, devices)
        jobs.append(
            {
                "fold_i": fold_i,
                "fold_seasons": list(fold_seasons),
                "train_dates": train_dates,
                "valid_dates": valid_dates,
                "ckpt": ckpt,
                "device": device,
            }
        )
    return jobs


def _run_fold_job(store: FeatureLabelStore, cfg: Config, job: dict) -> Tuple[int, str]:
    fold_i = job["fold_i"]
    ckpt = job["ckpt"]
    device = job["device"]
    tag = f"[fold{fold_i}|{device}]"
    if ckpt.exists():
        print(f"  {tag} skip, exists: {ckpt.name}", flush=True)
        return fold_i, "skip"

    print(
        f"  {tag} start valid={job['fold_seasons']} "
        f"train={len(job['train_dates'])} valid={len(job['valid_dates'])} "
        f"@ {datetime.now()}",
        flush=True,
    )
    if is_xgb_arch(cfg.arch):
        n_estimators = cfg.xgb_n_estimators
        early_rounds = cfg.xgb_early_stopping_rounds
        if cfg.smoke:
            n_estimators = min(50, n_estimators)
            early_rounds = min(10, early_rounds)
        train_one_fold_xgb(
            store,
            job["train_dates"],
            job["valid_dates"],
            ckpt,
            device=device,
            n_estimators=n_estimators,
            max_depth=cfg.xgb_max_depth,
            learning_rate=cfg.xgb_learning_rate,
            subsample=cfg.xgb_subsample,
            colsample_bytree=cfg.xgb_colsample_bytree,
            min_child_weight=cfg.xgb_min_child_weight,
            reg_lambda=cfg.xgb_reg_lambda,
            early_stopping_rounds=early_rounds,
            n_jobs=cfg.xgb_n_jobs,
            seed=cfg.seed,
            objective=cfg.xgb_objective,
            top_pct=cfg.valid_top_pct,
            ic_weight=cfg.valid_score_ic_weight,
            top_weight=cfg.valid_score_top_weight,
            tag=tag,
        )
    else:
        train_one_fold(
            store,
            job["train_dates"],
            job["valid_dates"],
            ckpt,
            device=device,
            lr=cfg.lr,
            max_epochs=cfg.max_epochs,
            patience=cfg.early_stop_patience,
            batch_size=cfg.batch_size,
            top_pct=cfg.valid_top_pct,
            ic_weight=cfg.valid_score_ic_weight,
            top_weight=cfg.valid_score_top_weight,
            arch=cfg.arch,
            mlp_hidden=cfg.mlp_hidden,
            mlp_dropout=cfg.mlp_dropout,
            resnet_stem=cfg.resnet_stem,
            resnet_dims=cfg.resnet_dims,
            resnet_dropout=cfg.resnet_dropout,
            tag=tag,
            tqdm_position=fold_i,
        )
    print(f"  {tag} finish @ {datetime.now()}", flush=True)
    return fold_i, "ok"


def _train_season_folds_parallel(
    store: FeatureLabelStore,
    cfg: Config,
    jobs: List[dict],
    devices: Sequence[str],
) -> None:
    """
    GPU0 顺序训 fold0→1，GPU1 顺序训 fold2→3，两卡并行。
    """
    if len(devices) < 2 or len(jobs) <= 1:
        for job in jobs:
            _run_fold_job(store, cfg, job)
        return

    groups: Dict[str, List[dict]] = {d: [] for d in devices}
    for job in jobs:
        groups.setdefault(job["device"], []).append(job)
    for d in groups:
        groups[d].sort(key=lambda j: j["fold_i"])

    def _worker(device: str, device_jobs: List[dict]) -> None:
        for job in device_jobs:
            _run_fold_job(store, cfg, job)

    print(
        f"  parallel train: "
        + ", ".join(f"{d}→folds{[j['fold_i'] for j in groups.get(d, [])]}" for d in devices),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = [
            ex.submit(_worker, d, groups[d])
            for d in devices
            if groups.get(d)
        ]
        for fut in as_completed(futs):
            fut.result()  # 透传异常


def run_pipeline(cfg: Config) -> pd.DataFrame:
    cfg.ensure_dirs()
    infer_device = cfg.resolve_device()
    train_devices = cfg.resolve_train_devices()
    print(f"[cfg] arch={cfg.arch} model_dir={cfg.model_dir}")
    print(f"[cfg] train_devices={train_devices} infer_device={infer_device} parallel={len(train_devices)>=2 and cfg.parallel_folds}")
    print(f"[cfg] features={cfg.features_path}")
    print(f"[cfg] label={cfg.label_path}")
    print(f"[cfg] made_k={cfg.made_k} (features and train y; valid IC uses raw y)")
    print(f"[cfg] test_seasons={cfg.test_seasons}")
    if cfg.arch == "mlp":
        print(f"[cfg] mlp_hidden={cfg.mlp_hidden} dropout={cfg.mlp_dropout}")
    elif cfg.arch == "resnet":
        print(
            f"[cfg] resnet_stem={cfg.resnet_stem} "
            f"resnet_dims={cfg.resnet_dims} dropout={cfg.resnet_dropout}"
        )
    elif is_xgb_arch(cfg.arch):
        print(
            f"[cfg] xgb objective={cfg.xgb_objective} "
            f"train_y=MAD+zscore(k={cfg.made_k}) "
            f"early_stop=valid_criterion(ic+top) patience={cfg.xgb_early_stopping_rounds} trees "
            f"n_estimators={cfg.xgb_n_estimators} "
            f"max_depth={cfg.xgb_max_depth} lr={cfg.xgb_learning_rate} "
            f"subsample={cfg.xgb_subsample} colsample={cfg.xgb_colsample_bytree} "
            f"min_child={cfg.xgb_min_child_weight} reg_lambda={cfg.xgb_reg_lambda} "
            f"early_stopping={cfg.xgb_early_stopping_rounds}"
        )

    date_list = load_trade_days(cfg.calendar_path, start="20210101")
    store = FeatureLabelStore(
        features_path=cfg.features_path,
        label_path=cfg.label_path,
        cache_dir=cfg.cache_dir,
        made_k=cfg.made_k,
    )

    pred_path = cfg.model_dir / f"{cfg.model_name}.pkl"
    try:
        predicted_old = pd.read_pickle(pred_path)
    except Exception:
        predicted_old = pd.DataFrame()

    predicted_rows: Dict[str, pd.Series] = {}
    for d in predicted_old.index:
        predicted_rows[str(d)] = predicted_old.loc[d]

    for test_season in cfg.test_seasons:
        test_dates = store.intersect_dates(get_season_dates(test_season, date_list))
        if not test_dates:
            print(f"[skip] {test_season}: no overlapping feature/label days")
            continue
        test_start, test_end = test_dates[0], test_dates[-1]
        folds = get_valid_fold_seasons(
            test_season,
            cfg.season_list,
            lookback=cfg.train_lookback_seasons,
            n_folds=cfg.n_valid_folds if not getattr(cfg, "_smoke_single_fold", False) else 4,
        )
        if getattr(cfg, "_smoke_single_fold", False):
            folds = folds[:1]
        print(f"\n===== {test_season} test={test_start}~{test_end} =====")

        train_all = get_train_dates(
            test_season,
            cfg.season_list,
            date_list,
            lookback=cfg.train_lookback_seasons,
        )
        train_all = [d for d in train_all if d not in cfg.drop_dates]
        train_all = store.intersect_dates(train_all)

        # 预热本季训练窗标准化缓存（并行前完成，避免写缓存竞态）
        store.prefetch_normalized(train_all + test_dates)

        jobs = _prepare_fold_jobs(
            folds,
            train_all,
            date_list,
            store,
            cfg,
            test_start,
            test_end,
            train_devices,
        )
        for job in jobs:
            print(
                f"  plan fold{job['fold_i']} → {job['device']} "
                f"valid={job['fold_seasons']} "
                f"train_days={len(job['train_dates'])} valid_days={len(job['valid_dates'])}"
            )

        _train_season_folds_parallel(store, cfg, jobs, train_devices)

        # ---- 测试推理：4 折等权平均 ----
        use_xgb = is_xgb_arch(cfg.arch)
        dtype = torch.FloatTensor
        n_folds = cfg.n_valid_folds if not getattr(cfg, "_smoke_single_fold", False) else 1
        for date in tqdm(test_dates, desc=f"infer {test_season}"):
            if date in predicted_rows:
                continue
            fold_preds = []
            for fold_i in range(n_folds):
                ckpt = cfg.model_dir / _model_ckpt_name(test_start, test_end, fold_i)
                if not ckpt.exists():
                    raise FileNotFoundError(ckpt)
                x, _, codes, _ = store.get_xy(date)
                if use_xgb:
                    model = load_xgb_model(ckpt)
                    x_np = np.asarray(x, dtype=np.float32).squeeze(0)
                    s = pd.Series(
                        xgb_predict(model, x_np),
                        index=codes,
                        name=fold_i,
                    )
                else:
                    net = build_model(
                        cfg.arch,
                        store.input_dim,
                        hidden_dims=cfg.mlp_hidden,
                        dropout=cfg.mlp_dropout,
                        resnet_stem=cfg.resnet_stem,
                        resnet_dims=cfg.resnet_dims,
                        resnet_dropout=cfg.resnet_dropout,
                    ).to(infer_device)
                    net.load_state_dict(torch.load(ckpt, map_location=infer_device))
                    net.eval()
                    x_t = torch.from_numpy(x).type(dtype).squeeze(0).to(infer_device)
                    with torch.no_grad():
                        s = pd.Series(
                            net(x_t).flatten().detach().cpu().numpy(),
                            index=codes,
                            name=fold_i,
                        )
                fold_preds.append(s)
            predicted_rows[date] = pd.concat(fold_preds, axis=1).mean(axis=1).rename(date)

        # 每季落盘一次，防中断
        predicted = pd.DataFrame(predicted_rows).T.sort_index()
        predicted.to_pickle(pred_path)
        print(f"[{test_season}] saved scores days={len(test_dates)}")

    predicted = pd.DataFrame(predicted_rows).T.sort_index()
    predicted.to_pickle(pred_path)
    print(f"[save] predictions → {pred_path}")
    return predicted
