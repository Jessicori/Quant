"""季度滚动训练 + 推理主流程。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from .calendar_utils import (
    filter_normal_label_dates,
    get_season_dates,
    get_shifted_season_dates,
    get_shifted_train_dates,
    get_train_dates,
    get_valid_fold_seasons,
    load_trade_days,
)
from .config import Config
from .data import FeatureLabelStore
from .inference import (PREDICTION_PROTOCOL, check_prediction_output,
                        evaluate_predictions, predict_dates)
from .trainer import train_one_fold, train_one_fold_xgb
from .xgb_model import is_xgb_arch


LABEL2_DATE_POLICY = "label2_drop_unmatured_tail_v1"
LABEL3_DATE_POLICY = "label3_month_shift_normal21_whole_day_v1"


def _early_stop_criterion(cfg: Config) -> str:
    """label_3 early-stops on Rank IC. Other labels keep IC + top return."""
    return "rank_ic" if _uses_label3(cfg) else "ic_top"


def _model_ckpt_name(
    test_start: str, test_end: str, fold: int, *, policy: str = "", seed: int = 42,
) -> str:
    suffix = f"_{policy}" if policy else ""
    return f"mdl_para_{test_start}_{test_end}_{fold}{suffix}_seed{seed}.pkl"


def _label2_excluded_date(test_start: str, date_list: Sequence[str]) -> str:
    prior = [d for d in date_list if d < test_start]
    if not prior:
        raise ValueError(f"no prior trading day for label_2 test start {test_start}")
    return max(prior)


def _uses_label2(cfg: Config) -> bool:
    return Path(cfg.label_path).stem == "label_2"


def _uses_label3(cfg: Config) -> bool:
    return Path(cfg.label_path).stem == "label_3"


def _training_date_policy(cfg: Config) -> str:
    if _uses_label2(cfg):
        return LABEL2_DATE_POLICY
    if _uses_label3(cfg):
        return LABEL3_DATE_POLICY
    return ""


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
    policy = _training_date_policy(cfg)
    excluded_date = _label2_excluded_date(test_start, date_list) if _uses_label2(cfg) else None
    excluded_dates = {}
    if _uses_label2(cfg):
        train_all = [d for d in train_all if d != excluded_date]
        excluded_dates = {excluded_date: test_start}
    elif _uses_label3(cfg):
        train_all, excluded_dates = filter_normal_label_dates(train_all, date_list, test_start, 21)
    allowed_dates = set(train_all)
    jobs: List[dict] = []
    for fold_i, fold_seasons in enumerate(folds):
        valid_dates: List[str] = []
        for s in fold_seasons:
            valid_dates.extend(get_shifted_season_dates(s, date_list) if _uses_label3(cfg)
                               else get_season_dates(s, date_list))
        valid_dates = store.intersect_dates(valid_dates)
        if policy:
            # Validation participates in early stopping. It must use the same
            # historical pool as training, not restore the removed final day.
            valid_dates = [d for d in valid_dates if d in allowed_dates]
        train_dates = [d for d in train_all if d not in set(valid_dates)]
        if policy and (not train_dates or not valid_dates):
            raise ValueError(f"fold{fold_i}: empty train/validation after {policy}")
        ckpt = cfg.model_dir / _model_ckpt_name(
            test_start, test_end, fold_i, policy=policy, seed=cfg.seed,
        )
        device = _fold_device(fold_i, devices)
        jobs.append(
            {
                "fold_i": fold_i,
                "fold_seasons": list(fold_seasons),
                "train_dates": train_dates,
                "valid_dates": valid_dates,
                "ckpt": ckpt,
                "device": device,
                "training_date_policy": policy or "unchanged",
                "excluded_label_date": excluded_date,
                "excluded_label_dates": excluded_dates,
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
            criterion=_early_stop_criterion(cfg),
            tag=tag,
        )
    else:
        train_one_fold(
            store,
            job["train_dates"],
            job["valid_dates"],
            ckpt,
            device=device,
            seed=cfg.seed,
            lr=cfg.lr,
            max_epochs=cfg.max_epochs,
            patience=cfg.early_stop_patience,
            batch_size=cfg.batch_size,
            top_pct=cfg.valid_top_pct,
            ic_weight=cfg.valid_score_ic_weight,
            top_weight=cfg.valid_score_top_weight,
            criterion=_early_stop_criterion(cfg),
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
    pred_path = cfg.model_dir / f"{cfg.model_name}.pkl"
    check_prediction_output(pred_path)
    policy = _training_date_policy(cfg)
    if policy and pred_path.exists():
        previous = pd.read_pickle(pred_path)
        if previous.attrs.get("training_date_policy") != policy:
            raise ValueError(f"predictions predate {policy} at {pred_path}; use a new model directory")
    cfg.ensure_dirs()
    infer_device = cfg.resolve_device()
    train_devices = cfg.resolve_train_devices()
    print(f"[cfg] arch={cfg.arch} seed={cfg.seed} model_dir={cfg.model_dir}")
    print(f"[cfg] train_devices={train_devices} infer_device={infer_device} parallel={len(train_devices)>=2 and cfg.parallel_folds}")
    print(f"[cfg] features={cfg.features_path}")
    print(f"[cfg] label={cfg.label_path}")
    early_stop = _early_stop_criterion(cfg)
    if early_stop == "rank_ic":
        print("[cfg] early_stop=rank_ic (top return is logged only, not used)")
    else:
        print("[cfg] early_stop=ic+top")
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
            f"early_stop={early_stop} patience={cfg.xgb_early_stopping_rounds} trees "
            f"n_estimators={cfg.xgb_n_estimators} "
            f"max_depth={cfg.xgb_max_depth} lr={cfg.xgb_learning_rate} "
            f"subsample={cfg.xgb_subsample} colsample={cfg.xgb_colsample_bytree} "
            f"min_child={cfg.xgb_min_child_weight} reg_lambda={cfg.xgb_reg_lambda} "
            f"early_stopping={cfg.xgb_early_stopping_rounds}"
        )

    date_list = load_trade_days(cfg.calendar_path, start="20201201" if _uses_label3(cfg) else "20210101")
    store = FeatureLabelStore(
        features_path=cfg.features_path,
        label_path=cfg.label_path,
        cache_dir=cfg.cache_dir,
        made_k=cfg.made_k,
    )

    # Recompute requested predictions from current features; never resume rows
    # selected using future-label availability. Full artifact checks are step 3.
    predicted_rows: Dict[str, pd.Series] = {}
    coverage_rows = []
    checkpoint_manifest = {}
    evaluation_rows = []
    date_summaries = []
    feature_date_set = set(store.dates)
    for test_season in cfg.test_seasons:
        season_dates = get_season_dates(test_season, date_list)
        test_dates = store.feature_dates(season_dates)
        if not test_dates:
            print(f"[skip] {test_season}: no feature days")
            continue
        # Checkpoint identity follows the requested calendar window, not label
        # availability (nor the current feature tail).
        test_start, test_end = season_dates[0], season_dates[-1]
        folds = get_valid_fold_seasons(
            test_season,
            cfg.season_list,
            lookback=cfg.train_lookback_seasons,
            n_folds=cfg.n_valid_folds if not getattr(cfg, "_smoke_single_fold", False) else 4,
        )
        if getattr(cfg, "_smoke_single_fold", False):
            folds = folds[:1]
        print(f"\n===== {test_season} test={test_start}~{test_end} =====")

        history_fn = get_shifted_train_dates if _uses_label3(cfg) else get_train_dates
        train_all = history_fn(
            test_season,
            cfg.season_list,
            date_list,
            lookback=cfg.train_lookback_seasons,
        )
        requested_history = list(train_all)
        removed = {}
        if _uses_label2(cfg):
            excluded_date = _label2_excluded_date(test_start, date_list)
            train_all = [d for d in train_all if d != excluded_date]
            print(f"  label_2: exclude {excluded_date} from training and early-stop validation")
            removed = {excluded_date: test_start}
        elif _uses_label3(cfg):
            train_all, removed = filter_normal_label_dates(train_all, date_list, test_start, 21)
            print(f"  label_3: shift history -1 month; exclude whole dates {list(removed)}; stock extensions retained")
        train_all = [d for d in train_all if d not in cfg.drop_dates]
        eligible_history = list(train_all)
        train_all = store.intersect_dates(train_all)
        summary = {
            "test_season": test_season, "test_start": test_start,
            "seed": cfg.seed,
            "early_stop": early_stop,
            "training_date_policy": policy or "unchanged",
            "requested_history_start": requested_history[0],
            "requested_history_end": requested_history[-1],
            "excluded_normal_label_dates": removed,
            "missing_feature_dates": [d for d in eligible_history if d not in feature_date_set],
            "missing_label_dates": [d for d in eligible_history if d not in store.label_panel.index],
            "retained_history_dates": train_all,
        }
        if _uses_label3(cfg):
            summary["individual_exit_extensions"] = "retained_by_user_policy"
            print(f"  history coverage: {len(train_all)}/{len(eligible_history)} days; "
                  f"missing features={len(summary['missing_feature_dates'])}, "
                  f"missing labels={len(summary['missing_label_dates'])}")

        # 预热本季训练窗标准化缓存（并行前完成，避免写缓存竞态）
        store.prefetch_normalized(train_all)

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
            job["excluded_label_dates"] = removed
            print(
                f"  plan fold{job['fold_i']} → {job['device']} "
                f"valid={job['fold_seasons']} "
                f"train_days={len(job['train_dates'])} valid_days={len(job['valid_dates'])}"
            )
        summary["folds"] = [{"fold": job["fold_i"], "train_dates": job["train_dates"],
                             "valid_dates": job["valid_dates"]} for job in jobs]
        date_summaries.append(summary)
        (cfg.model_dir / "training_dates.json").write_text(
            json.dumps(date_summaries, indent=2, ensure_ascii=False), encoding="utf-8")

        _train_season_folds_parallel(store, cfg, jobs, train_devices)

        checkpoints = [job["ckpt"] for job in jobs]
        season_scores, coverage = predict_dates(store, cfg, test_dates, checkpoints, device=infer_device)
        for date in season_scores.index:
            predicted_rows[date] = season_scores.loc[date]
        # Evaluation is downstream of immutable scores, never a candidate filter.
        evaluation_labels = (store.label_panel.reindex(test_dates).rename_axis(index="date", columns="code")
                             .stack(dropna=False).rename("y").reset_index())
        evaluation_rows.append(evaluate_predictions(season_scores, evaluation_labels))
        coverage_rows.append(coverage)
        checkpoint_manifest[test_season] = [str(p) for p in checkpoints]

        # 每季落盘一次，防中断
        predicted = pd.DataFrame(predicted_rows).T.sort_index()
        predicted.attrs.update(prediction_protocol=PREDICTION_PROTOCOL,
                               feature_ids=store.f_ids, checkpoints=checkpoint_manifest.copy(),
                               seed=cfg.seed,
                               training_timing_verified=False,
                               training_date_policy=policy or "unchanged",
                               label3_individual_exit_extensions="retained_by_user_policy" if _uses_label3(cfg) else "not_applicable")
        predicted.to_pickle(pred_path)
        pd.concat(coverage_rows, ignore_index=True).to_csv(
            cfg.model_dir / "prediction_coverage.csv", index=False)
        pd.concat(evaluation_rows, ignore_index=True).to_csv(
            cfg.model_dir / "prediction_evaluation.csv", index=False)
        print(f"[{test_season}] saved scores days={len(test_dates)}")

    if not predicted_rows:
        raise ValueError("no feature dates in requested test seasons; no predictions written")
    predicted = pd.DataFrame(predicted_rows).T.sort_index()
    predicted.attrs.update(prediction_protocol=PREDICTION_PROTOCOL,
                           feature_ids=store.f_ids, checkpoints=checkpoint_manifest.copy(),
                           seed=cfg.seed,
                           training_timing_verified=False,
                           training_date_policy=policy or "unchanged",
                           label3_individual_exit_extensions="retained_by_user_policy" if _uses_label3(cfg) else "not_applicable")
    predicted.to_pickle(pred_path)
    print(f"[save] predictions → {pred_path}")
    return predicted
