"""XGBoost 截面打分封装（非 torch）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import joblib


def is_torch_arch(arch: str) -> bool:
    a = arch.lower().strip()
    return a in ("mlp", "mlpmodel", "resnet", "resnetmodel")


def is_xgb_arch(arch: str) -> bool:
    a = arch.lower().strip()
    return a in ("xgb", "xgboost", "xgbregressor", "xgbranker")


def _resolve_xgb_device(device: str) -> str:
    """map pipeline device string → xgboost device."""
    d = (device or "cpu").strip().lower()
    if d.startswith("cuda"):
        return d  # cuda:0 / cuda:1
    return "cpu"


def build_xgb_model(
    *,
    objective: str = "rank:pairwise",
    n_estimators: int = 500,
    max_depth: int = 4,
    learning_rate: float = 0.03,
    subsample: float = 0.7,
    colsample_bytree: float = 0.3,
    min_child_weight: float = 20.0,
    reg_lambda: float = 3.0,
    early_stopping_rounds: int = 50,
    n_jobs: int = -1,
    device: str = "cpu",
    seed: int = 42,
) -> Any:
    import xgboost as xgb

    xgb_device = _resolve_xgb_device(device)
    obj = objective.lower().strip()
    if obj not in ("rank:pairwise", "rank:ndcg", "rank:map"):
        raise ValueError(f"unsupported xgb objective={objective!r}")

    kwargs = dict(
        objective=obj,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        early_stopping_rounds=early_stopping_rounds,
        tree_method="hist",
        device=xgb_device,
        random_state=seed,
        verbosity=0,
    )
    if xgb_device == "cpu":
        kwargs["n_jobs"] = n_jobs
    return xgb.XGBRanker(**kwargs)


def save_xgb_model(model: Any, path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_xgb_model(path: Union[str, Path]) -> Any:
    return joblib.load(Path(path))


def xgb_predict(model: Any, x, iteration_range: Optional[tuple] = None):
    """x: (N, F) ndarray → (N,) scores."""
    if iteration_range is not None:
        return model.predict(x, iteration_range=iteration_range)
    return model.predict(x)
