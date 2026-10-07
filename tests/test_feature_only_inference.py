"""Fixed-weight predictions must not depend on future labels or feature days."""
import json
import os
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mresearch"))
from scripts.config import Config
from scripts.data import FeatureStore, FeatureLabelStore
from scripts.fea_io import write_fea
from scripts.inference import (PREDICTION_PROTOCOL, check_prediction_output,
                               evaluate_predictions, predict_dates)
from scripts.model import build_model
from scripts import pipeline

torch.set_num_threads(1)


class FixedTreePredictor:
    """Exercise the tree inference branch without retraining or XGBoost randomness."""
    def predict(self, x):
        return x[:, 0] * 2 - x[:, 1]


def features(days=("20240102", "20240103")):
    return pd.DataFrame([{"date": day, "code": code, "F1": a, "F2": b}
                         for day in days
                         for code, a, b in [("a", 1., 3.), ("b", 4., 2.), ("c", np.nan, np.nan)]])


def config(tmp_path, arch="mlp"):
    return Config(arch=arch, cuda_device="cpu", parallel_folds=False,
                  mlp_hidden=[4], model_root=tmp_path / "models", cache_root=tmp_path / "cache")


def checkpoint(tmp_path, cfg):
    path = tmp_path / "fixed.pkl"
    if cfg.arch == "xgb":
        joblib.dump(FixedTreePredictor(), path)
    else:
        torch.manual_seed(42)
        net = build_model(cfg.arch, 2, hidden_dims=cfg.mlp_hidden, dropout=cfg.mlp_dropout,
                          resnet_stem=cfg.resnet_stem, resnet_dims=cfg.resnet_dims,
                          resnet_dropout=cfg.resnet_dropout)
        torch.save(net.state_dict(), path)
    return path


@pytest.mark.parametrize("arch", ["mlp", "resnet", "xgb"])
def test_predictions_invariant_to_changed_missing_and_absent_labels(tmp_path, arch):
    fp, lp = tmp_path / "features.fea", tmp_path / "labels.fea"
    write_fea(features(), fp)
    cfg = config(tmp_path, arch)
    ckpt = checkpoint(tmp_path, cfg)
    pure = FeatureStore(fp, tmp_path / "pure_cache")
    expected, coverage = predict_dates(pure, cfg, pure.dates, [ckpt])
    assert expected.shape == (2, 3)
    assert coverage.n_all_features_missing.tolist() == [1, 1]
    for values in ([0.1, 0.2, 0.3], [999, -20, np.inf], [np.nan] * 3):
        write_fea(pd.DataFrame({"date": ["20240102"] * 3,
                               "code": ["a", "b", "c"], "y": values}), lp)
        store = FeatureLabelStore(fp, lp, tmp_path / "label_cache")
        got, _ = predict_dates(store, cfg, store.feature_dates(pure.dates), [ckpt])
        pd.testing.assert_frame_equal(got, expected)
    lp.unlink()
    got, _ = predict_dates(FeatureStore(fp, tmp_path / "no_label_cache"), cfg, pure.dates, [ckpt])
    pd.testing.assert_frame_equal(got, expected)


def test_future_features_and_stale_training_cache_do_not_change_earlier_scores(tmp_path):
    fp = tmp_path / "features.fea"
    write_fea(features(), fp)
    cfg = config(tmp_path)
    ckpt = checkpoint(tmp_path, cfg)
    store = FeatureStore(fp, tmp_path / "cache")
    expected, _ = predict_dates(store, cfg, ["20240102"], [ckpt])
    # A stale cache with mismatched factors must never seed inference.
    pd.DataFrame({"WRONG": [999]}, index=["a"]).to_pickle(tmp_path / "cache" / "20240102.pkl")
    changed = features()
    changed.loc[changed.date == "20240103", ["F1", "F2"]] = 1e10
    changed.loc[len(changed)] = ["20240103", "future_only", 1., -1.]
    write_fea(changed, fp)
    got, _ = predict_dates(FeatureStore(fp, tmp_path / "cache"), cfg, ["20240102"], [ckpt])
    pd.testing.assert_frame_equal(got, expected)


def test_training_still_filters_missing_infinite_labels_and_groups(tmp_path):
    fp, lp = tmp_path / "features.fea", tmp_path / "labels.fea"
    write_fea(features(), fp)
    write_fea(pd.DataFrame({"date": ["20240102"] * 4, "code": ["a", "b", "c", "outside"],
                           "y": [0.1, np.nan, np.inf, 1.]}), lp)
    store = FeatureLabelStore(fp, lp, tmp_path / "cache")
    assert store.valid_codes("20240102") == ["a"]
    assert store.valid_codes("20240103") == []
    assert store.get_xy("20240102")[2] == ["a"]
    assert store.get_xy_multi_grouped(store.dates)[2] == [1]
    assert store.get_x("20240103")[1] == ["a", "b", "c"]
    assert store.intersect_dates(store.dates) == ["20240102"]


def test_evaluation_reports_coverage_without_mutating_scores():
    scores = pd.DataFrame([[3., 2., 1.], [1., 3., 2.]],
                          index=["20240102", "20240103"], columns=["a", "b", "c"])
    before = scores.copy(deep=True)
    labels = pd.DataFrame({"date": ["20240102"] * 3, "code": ["a", "b", "c"],
                           "y": [0.1, np.nan, np.inf]})
    result = evaluate_predictions(scores, labels)
    assert result.n_predicted.tolist() == [3, 3]
    assert result.n_evaluable.tolist() == [1, 0]
    assert result.label_coverage.tolist() == [1 / 3, 0]
    pd.testing.assert_frame_equal(before, scores)


def test_old_predictions_rejected_before_pipeline_writes(tmp_path):
    cfg = config(tmp_path)
    cfg.model_dir.mkdir(parents=True)
    path = cfg.model_dir / f"{cfg.model_name}.pkl"
    pd.DataFrame({"a": [1.0]}, index=["20240102"]).to_pickle(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="legacy predictions"):
        pipeline.run_pipeline(cfg)
    assert path.read_bytes() == original
    assert not cfg.cache_root.exists()


def test_pipeline_includes_unlabelled_tail_and_calendar_checkpoint_names(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg.features_path, cfg.label_path = tmp_path / "features.fea", tmp_path / "label.fea"
    cfg.calendar_path = tmp_path / "calendar.json"
    cfg.season_list = ["2023Q3", "2023Q4", "2024Q1"]
    cfg.test_seasons = ["2024Q1"]
    cfg.train_lookback_seasons = cfg.n_valid_folds = 2
    days = ["20230703", "20231009", "20240102", "20240103"]
    cfg.calendar_path.write_text(json.dumps({"dates": days + ["20240329"]}))
    write_fea(features(days), cfg.features_path)
    labs = features(days[:-1])[["date", "code"]]
    labs["y"] = 0.1
    write_fea(labs, cfg.label_path)
    fixed = checkpoint(tmp_path, cfg)
    seen = []

    def fixed_jobs(store, config, jobs, devices):
        for job in jobs:
            seen.append(job)
            job["ckpt"].write_bytes(fixed.read_bytes())

    monkeypatch.setattr(pipeline, "_train_season_folds_parallel", fixed_jobs)
    got = pipeline.run_pipeline(cfg)
    assert list(got.index) == ["20240102", "20240103"]
    assert len(seen) == 2
    assert all("20240102_20240329" in job["ckpt"].name for job in seen)
    assert got.attrs["prediction_protocol"] == PREDICTION_PROTOCOL
    assert not got.attrs["training_timing_verified"]
    check_prediction_output(cfg.model_dir / f"{cfg.model_name}.pkl")
    assert pd.read_csv(cfg.model_dir / "prediction_coverage.csv").n_predicted.tolist() == [3, 3]
    assert pd.read_csv(cfg.model_dir / "prediction_evaluation.csv").n_evaluable.tolist() == [3, 0]


def test_feature_only_cli_without_label_file(tmp_path):
    cfg = config(tmp_path)
    ckpt = checkpoint(tmp_path, cfg)
    fp, calendar = tmp_path / "features.fea", tmp_path / "calendar.json"
    write_fea(features(), fp)
    calendar.write_text(json.dumps({"dates": ["20240102", "20240103"]}))
    out = tmp_path / "inference"
    cmd = [sys.executable, str(ROOT / "mresearch" / "predict.py"), "--features", str(fp),
           "--checkpoints", str(ckpt), "--out-dir", str(out), "--start", "20240102", "--end", "20240103",
           "--calendar", str(calendar), "--arch", "mlp", "--mlp-hidden", "4"]
    result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert pd.read_pickle(out / "scores.pkl").shape == (2, 3)
    second = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    assert second.returncode != 0
    assert "out-dir exists" in second.stderr
