"""The final historical label_2 day must not enter fitting or early stopping."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mresearch"))
from scripts.calendar_utils import get_train_dates, get_valid_fold_seasons, load_trade_days
from scripts.config import Config
from scripts.fea_io import write_fea
from scripts.inference import PREDICTION_PROTOCOL
from scripts.model import build_model
from scripts.pipeline import LABEL2_DATE_POLICY, _prepare_fold_jobs, run_pipeline
from scripts import pipeline

torch.set_num_threads(1)
CAL = load_trade_days(ROOT / "label" / "meta" / "trade_calendar.json")
SEASONS = [f"{year}Q{q}" for year in (2024, 2025) for q in range(1, 5)] + ["2026Q1"]


class AvailableDates:
    def __init__(self, dates):
        self.dates = set(dates)

    def intersect_dates(self, dates):
        return sorted(set(dates) & self.dates)


def setup_jobs(tmp_path, label="label_2", *, omitted=()):
    cfg = Config(label_path=tmp_path / f"{label}.fea", model_root=tmp_path / "models",
                 season_list=SEASONS, test_seasons=["2026Q1"])
    all_dates = get_train_dates("2026Q1", SEASONS, CAL)
    store = AvailableDates(set(all_dates) - set(omitted))
    pool = store.intersect_dates(all_dates)
    folds = get_valid_fold_seasons("2026Q1", SEASONS)
    first = next(d for d in CAL if d.startswith("202601"))
    jobs = _prepare_fold_jobs(folds, pool, CAL, store, cfg, first, "20260331", ["cpu"])
    return cfg, all_dates, pool, jobs


def test_last_day_removed_from_all_four_training_and_validation_folds(tmp_path):
    _, all_dates, _, jobs = setup_jobs(tmp_path)
    last = all_dates[-1]
    assert last == "20251231"
    expected = set(all_dates[:-1])
    assert len(jobs) == 4
    for job in jobs:
        assert last not in job["train_dates"] and last not in job["valid_dates"]
        assert set(job["train_dates"]) | set(job["valid_dates"]) == expected
        assert not set(job["train_dates"]) & set(job["valid_dates"])
        assert job["training_date_policy"] == LABEL2_DATE_POLICY
        assert job["excluded_label_date"] == last
    assert "20251230" in jobs[-1]["valid_dates"]
    assert jobs[-1]["fold_seasons"] == ["2025Q3", "2025Q4"]


def test_missing_last_day_does_not_remove_an_extra_mature_day(tmp_path):
    _, _, pool, jobs = setup_jobs(tmp_path, omitted=["20251231"])
    for job in jobs:
        assert set(job["train_dates"]) | set(job["valid_dates"]) == set(pool)
    assert "20251230" in jobs[-1]["valid_dates"]


def test_removed_history_dates_cannot_return_through_validation(tmp_path):
    _, _, _, jobs = setup_jobs(tmp_path, omitted=["20251128"])
    for job in jobs:
        assert "20251128" not in job["train_dates"] + job["valid_dates"]


def test_other_label_dates_and_checkpoint_names_remain_unchanged(tmp_path):
    _, all_dates, _, jobs = setup_jobs(tmp_path, label="label_other")
    assert all_dates[-1] in jobs[-1]["valid_dates"]
    assert all(job["training_date_policy"] == "unchanged" for job in jobs)
    assert jobs[0]["ckpt"].name == "mdl_para_20260105_20260331_0_seed42.pkl"
    assert "label2" not in jobs[0]["ckpt"].name


def test_new_policy_cannot_silently_reuse_old_weights(tmp_path):
    cfg, _, _, jobs = setup_jobs(tmp_path)
    cfg.model_dir.mkdir(parents=True)
    old = cfg.model_dir / "mdl_para_20260105_20260331_0.pkl"
    old.write_bytes(b"old weights")
    assert jobs[0]["ckpt"] != old
    assert not jobs[0]["ckpt"].exists()
    assert old.read_bytes() == b"old weights"


def test_previous_feature_only_scores_rejected_before_mutation(tmp_path):
    cfg = Config(label_path=tmp_path / "label_2.fea", model_root=tmp_path / "models",
                 cache_root=tmp_path / "cache")
    cfg.model_dir.mkdir(parents=True)
    path = cfg.model_dir / f"{cfg.model_name}.pkl"
    scores = pd.DataFrame({"a": [1.]}, index=["20260105"])
    scores.attrs["prediction_protocol"] = PREDICTION_PROTOCOL
    scores.to_pickle(path)
    previous = path.read_bytes()
    with pytest.raises(ValueError, match="predate"):
        run_pipeline(cfg)
    assert path.read_bytes() == previous and not cfg.cache_root.exists()


def test_empty_validation_after_removing_tail_is_explicit_error(tmp_path):
    cfg, _, _, _ = setup_jobs(tmp_path)
    with pytest.raises(ValueError, match="empty train/validation"):
        _prepare_fold_jobs([["2025Q4"]], ["20250102", "20251231"], CAL,
                           AvailableDates(["20250102", "20251231"]), cfg,
                           "20260105", "20260331", ["cpu"])


def test_pipeline_applies_policy_and_preserves_test_dates(tmp_path, monkeypatch):
    cfg = Config(label_path=tmp_path / "label_2.fea", features_path=tmp_path / "features.fea",
                 calendar_path=tmp_path / "calendar.json", model_root=tmp_path / "models",
                 cache_root=tmp_path / "cache", cuda_device="cpu", parallel_folds=False,
                 mlp_hidden=[4], season_list=SEASONS, test_seasons=["2026Q1"])
    history = []
    for season in SEASONS[:-1]:
        year, q = season.split("Q")
        days = [d for d in CAL if d[:4] == year and 3 * int(q) - 2 <= int(d[4:6]) <= 3 * int(q)]
        history.extend([days[0], *days[-2:]])
    test = [d for d in CAL if d.startswith("202601")][:2]
    cfg.calendar_path.write_text(json.dumps({"dates": CAL}))
    rows = [{"date": day, "code": code, "F1": value, "F2": 3 - value}
            for day in history + test for code, value in [("a", 1.), ("b", 2.)]]
    write_fea(pd.DataFrame(rows), cfg.features_path)
    labels = pd.DataFrame(rows).loc[lambda x: x.date.isin(history), ["date", "code"]]
    labels["y"] = 0.1  # finite future tail must still be excluded
    write_fea(labels, cfg.label_path)
    model = build_model("mlp", 2, hidden_dims=cfg.mlp_hidden, dropout=cfg.mlp_dropout)
    fixed = tmp_path / "fixed.pkl"
    torch.save(model.state_dict(), fixed)
    seen = []

    def fixed_jobs(store, config, jobs, devices):
        seen.extend(jobs)
        for job in jobs:
            job["ckpt"].write_bytes(fixed.read_bytes())

    monkeypatch.setattr(pipeline, "_train_season_folds_parallel", fixed_jobs)
    scores = run_pipeline(cfg)
    assert list(scores.index) == test
    for job in seen:
        assert "20251231" not in job["train_dates"] + job["valid_dates"]
    assert "20251230" in seen[-1]["valid_dates"]
    assert scores.attrs["training_date_policy"] == LABEL2_DATE_POLICY
    assert not scores.attrs["training_timing_verified"]
