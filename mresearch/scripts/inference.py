"""Fixed-weight, feature-only scoring. Evaluation is a separate post-score join."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .config import Config
from .data import FeatureStore, _day_str
from .model import build_model
from .xgb_model import is_xgb_arch, load_xgb_model, xgb_predict

PREDICTION_PROTOCOL = "feature_only_v1"


def predict_dates(store: FeatureStore, cfg: Config, dates: Sequence[str],
                  checkpoints: Sequence[Path], *, device: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use explicit weights; never load labels, train, or resume old predictions."""
    if not checkpoints:
        raise ValueError("at least one checkpoint is required")
    device = device or cfg.resolve_device()
    use_xgb = is_xgb_arch(cfg.arch)
    models = []
    for path in checkpoints:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if use_xgb:
            models.append(load_xgb_model(path))
        else:
            net = build_model(cfg.arch, store.input_dim, hidden_dims=cfg.mlp_hidden,
                              dropout=cfg.mlp_dropout, resnet_stem=cfg.resnet_stem,
                              resnet_dims=cfg.resnet_dims, resnet_dropout=cfg.resnet_dropout).to(device)
            net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            net.eval()
            models.append(net)
    rows, coverage = {}, []
    for date in tqdm(store.feature_dates(dates), desc="infer_features"):
        x, codes = store.get_x(date)
        x = np.asarray(x, dtype=np.float32).squeeze(0)
        fold_scores = []
        for model in models:
            if use_xgb:
                scores = np.asarray(xgb_predict(model, x)).reshape(-1)
            else:
                with torch.no_grad():
                    scores = model(torch.from_numpy(x).to(device)).flatten().cpu().numpy()
            if len(scores) != len(codes) or not np.isfinite(scores).all():
                raise ValueError(f"invalid model output on {date}")
            fold_scores.append(scores)
        rows[date] = pd.Series(np.mean(fold_scores, axis=0), index=codes)
        coverage.append({**store.feature_coverage(date), "n_predicted": len(codes)})
    result = pd.DataFrame(rows).T.sort_index()
    result.attrs["prediction_protocol"] = PREDICTION_PROTOCOL
    result.attrs["feature_ids"] = store.f_ids
    result.attrs["checkpoints"] = [str(Path(p).resolve()) for p in checkpoints]
    result.attrs["training_timing_verified"] = False  # Step 3 is deliberately deferred.
    return result, pd.DataFrame(coverage)


def evaluate_predictions(scores: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """IC and coverage only; no mutation of the scores or candidate universe."""
    labels = labels[["date", "code", "y"]].copy()
    labels["date"] = labels["date"].map(_day_str)
    labels["code"] = labels["code"].astype(str)
    if labels.duplicated(["date", "code"]).any():
        raise ValueError("duplicate evaluation label keys")
    panel = labels.pivot(index="date", columns="code", values="y")
    rows = []
    for date, row in scores.iterrows():
        prediction = row.replace([np.inf, -np.inf], np.nan).dropna()
        y = panel.loc[date].reindex(prediction.index) if date in panel.index else pd.Series(np.nan, index=prediction.index)
        y = pd.to_numeric(y, errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = y.notna()
        count = int(valid.sum())
        p, y = prediction[valid], y[valid]
        can_correlate = count >= 3 and p.nunique() > 1 and y.nunique() > 1
        rows.append({"date": date, "n_predicted": len(prediction), "n_evaluable": count,
                     "label_coverage": count / len(prediction) if len(prediction) else np.nan,
                     "ic": p.corr(y) if can_correlate else np.nan,
                     "rank_ic": p.rank().corr(y.rank()) if can_correlate else np.nan})
    return pd.DataFrame(rows)


def check_prediction_output(path: Path) -> None:
    """Old label-filtered scores must not silently seed the new output."""
    if path.exists():
        existing = pd.read_pickle(path)
        if existing.attrs.get("prediction_protocol") != PREDICTION_PROTOCOL:
            raise ValueError(f"legacy predictions at {path}; use a new model/output directory")
