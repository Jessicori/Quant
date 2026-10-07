"""Whole-day scheduled-horizon isolation, without stock-level exit filtering."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mresearch"))
from scripts.calendar_utils import (filter_normal_label_dates, get_season_dates,
                                   get_shifted_season_dates, get_shifted_train_dates,
                                   get_valid_fold_seasons, load_trade_days)
from scripts.config import Config
from scripts.fea_io import write_fea
from scripts.inference import PREDICTION_PROTOCOL
from scripts.model import build_model
from scripts.pipeline import LABEL3_DATE_POLICY, _prepare_fold_jobs, run_pipeline
from scripts import pipeline

torch.set_num_threads(1)
CAL = load_trade_days(ROOT / "label" / "meta" / "trade_calendar.json", start="20201201")
SEASONS = [f"{year}Q{q}" for year in range(2021, 2027) for q in range(1, 5)]


class AvailableDates:
    def __init__(self, dates):
        self.dates = set(dates)

    def intersect_dates(self, dates):
        return sorted(set(dates) & self.dates)


@pytest.mark.parametrize("season,start,end", [
    ("2025Q1", "20241201", "20250301"),
    ("2025Q2", "20250301", "20250601"),
    ("2025Q3", "20250601", "20250901"),
    ("2025Q4", "20250901", "20251201"),
])
def test_shifted_quarter_selects_original_dates(season, start, end):
    got = get_shifted_season_dates(season, CAL)
    assert got == [d for d in CAL if start <= d < end]


def test_eight_shifted_quarters_keep_earliest_added_month_and_no_gaps():
    got = get_shifted_train_dates("2026Q1", SEASONS, CAL)
    assert got == [d for d in CAL if "20231201" <= d < "20251201"]
    assert got[0] == "20231201" and got[-1] == "20251128"


@pytest.mark.parametrize("test_season,removed", [
    ("2024Q3", {"20240530", "20240531"}),
    ("2024Q4", {"20240829", "20240830"}),
    ("2025Q3", {"20250530"}),
    ("2026Q1", set()),
])
def test_real_calendar_removes_entire_scheduled_unmatured_days(test_season, removed):
    first = get_season_dates(test_season, CAL)[0]
    requested = get_shifted_train_dates(test_season, SEASONS, CAL)
    kept, exclusions = filter_normal_label_dates(requested, CAL, first, 21)
    assert set(exclusions) == removed
    positions = {d: i for i, d in enumerate(CAL)}
    assert all(CAL[positions[d] + 21] < first for d in kept)
    assert all(CAL[positions[d] + 21] >= first for d in exclusions)


def test_exit_exactly_on_test_first_day_is_removed():
    kept, excluded = filter_normal_label_dates(["20250529", "20250530"], CAL, "20250701", 21)
    assert kept == ["20250529"]
    assert excluded == {"20250530": "20250701"}


def test_calendar_exhaustion_removes_whole_day_without_inventing_exit():
    kept, excluded = filter_normal_label_dates(CAL[-3:], CAL, CAL[-1], 21)
    assert not kept and set(excluded.values()) == {None}


def test_both_fold_pools_use_shifted_quarters_and_cannot_restore_deleted_days(tmp_path):
    cfg = Config(label_path=tmp_path / "label_3.fea", model_root=tmp_path / "models")
    requested = get_shifted_train_dates("2024Q3", SEASONS, CAL)
    store = AvailableDates(requested)
    folds = get_valid_fold_seasons("2024Q3", SEASONS)
    jobs = _prepare_fold_jobs(folds, requested, CAL, store, cfg, "20240701", "20240930", ["cpu"])
    expected, removed = filter_normal_label_dates(requested, CAL, "20240701", 21)
    assert len(jobs) == 4
    for job in jobs:
        assert set(job["train_dates"]) | set(job["valid_dates"]) == set(expected)
        assert not set(job["train_dates"]) & set(job["valid_dates"])
        assert job["valid_dates"] == sorted(set(d for s in job["fold_seasons"]
                                                for d in get_shifted_season_dates(s, CAL)) & set(expected))
        assert not set(removed) & set(job["train_dates"] + job["valid_dates"])
        assert job["training_date_policy"] == LABEL3_DATE_POLICY
        assert LABEL3_DATE_POLICY in job["ckpt"].name
    assert "20220601" in jobs[0]["valid_dates"]  # earliest added June belongs to shifted Q3


def test_historical_shift_does_not_use_oos_inference_calendar_clipping(tmp_path, monkeypatch):
    requested = get_shifted_train_dates("2026Q3", SEASONS, CAL)
    cfg = Config(label_path=tmp_path / "label_3.fea", model_root=tmp_path / "models")
    # OOS overrides this name to clip inference windows; history must bypass it.
    def reject_history(*args):
        raise AssertionError("history reached inference-only calendar selector")
    monkeypatch.setattr(pipeline, "get_season_dates", reject_history)
    jobs = _prepare_fold_jobs(get_valid_fold_seasons("2026Q3", SEASONS), requested,
                             CAL, AvailableDates(requested), cfg, "20260701", "20260831", ["cpu"])
    assert "20260302" in jobs[-1]["valid_dates"]  # March is in shifted historical Q2


def test_existing_label3_scores_rejected_before_any_output_change(tmp_path):
    cfg = Config(label_path=str(tmp_path / "label_3.fea"), model_root=tmp_path / "models",
                 cache_root=tmp_path / "cache")
    cfg.model_dir.mkdir(parents=True)
    path = cfg.model_dir / f"{cfg.model_name}.pkl"
    old = pd.DataFrame({"a": [1.]}, index=["20260701"])
    old.attrs.update(prediction_protocol=PREDICTION_PROTOCOL, training_date_policy="unchanged")
    old.to_pickle(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="predate"):
        run_pipeline(cfg)
    assert path.read_bytes() == original and not cfg.cache_root.exists()


def test_pipeline_keeps_all_finite_stock_labels_ignores_extensions_and_keeps_test_dates(tmp_path, monkeypatch):
    cfg = Config(label_path=tmp_path / "label_3.fea", features_path=tmp_path / "features.fea",
                 calendar_path=tmp_path / "calendar.json", model_root=tmp_path / "models",
                 cache_root=tmp_path / "cache", cuda_device="cpu", parallel_folds=False,
                 mlp_hidden=[4], season_list=SEASONS, test_seasons=["2024Q3"])
    prior_seasons = SEASONS[SEASONS.index("2024Q3") - 8:SEASONS.index("2024Q3")]
    history = []
    for season in prior_seasons:
        dates = get_shifted_season_dates(season, CAL)
        history.extend([dates[0], *dates[-3:]])
    test = get_season_dates("2024Q3", CAL)[:2]
    cfg.calendar_path.write_text(json.dumps({"dates": CAL}))
    # Omit first added month from features to exercise explicit coverage reporting.
    represented = [d for d in history if not d.startswith("202206")]
    rows = [{"date": d, "code": code, "F1": x, "F2": 3 - x}
            for d in represented + test for code, x in [("a", 1.), ("b", 2.)]]
    write_fea(pd.DataFrame(rows), cfg.features_path)
    labels = pd.DataFrame(rows).loc[lambda x: x.date.isin(represented), ["date", "code"]]
    labels["y"] = labels.code.map({"a": 0.1, "b": 0.2})
    # Extra provenance intentionally says stock b exits in the test quarter.
    # The approved policy must never inspect this field or remove only stock b.
    labels["actual_exit_at"] = labels.code.map({"a": "2024-06-28", "b": "2024-07-10"})
    write_fea(labels, cfg.label_path)
    net = build_model("mlp", 2, hidden_dims=cfg.mlp_hidden, dropout=cfg.mlp_dropout)
    fixed = tmp_path / "fixed.pkl"
    torch.save(net.state_dict(), fixed)
    seen = []

    def fixed_jobs(store, config, jobs, devices):
        seen.extend(jobs)
        for job in jobs:
            assert "20240530" not in job["train_dates"] + job["valid_dates"]
            assert "20240531" not in job["train_dates"] + job["valid_dates"]
            assert "20240529" in job["train_dates"] + job["valid_dates"]
            _, _, codes, y = store.get_xy("20240529")
            assert codes == ["a", "b"] and list(y) == [0.1, 0.2]
            job["ckpt"].write_bytes(fixed.read_bytes())

    monkeypatch.setattr(pipeline, "_train_season_folds_parallel", fixed_jobs)
    scores = run_pipeline(cfg)
    assert list(scores.index) == test and len(seen) == 4
    assert scores.attrs["training_date_policy"] == LABEL3_DATE_POLICY
    assert scores.attrs["label3_individual_exit_extensions"] == "retained_by_user_policy"
    assert not scores.attrs["training_timing_verified"]
    summary = json.loads((cfg.model_dir / "training_dates.json").read_text())[0]
    assert summary["requested_history_start"] == "20220601"
    assert set(summary["excluded_normal_label_dates"]) == {"20240530", "20240531"}
    assert "20220601" in summary["missing_feature_dates"]
    assert summary["individual_exit_extensions"] == "retained_by_user_policy"
