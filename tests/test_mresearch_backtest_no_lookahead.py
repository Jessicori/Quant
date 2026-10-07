"""研究回测选股只使用分数和当前可买信息，收益缺口保持可见。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

QUANT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUANT_ROOT / "mresearch"))
import backtest as bt  # noqa: E402


CODES = ["sz.000001", "sz.000002", "sz.000003", "sz.000004"]
DATES = ["20240102", "20240103", "20240104"]
DECISION_COLUMNS = ["date", "code", "rank", "score", "can_buy", "weight"]


def _panels():
    scores = pd.DataFrame(
        [[4.0, 3.0, 2.0, 1.0], [1.0, 4.0, 3.0, 2.0], [2.0, 1.0, 4.0, 3.0]],
        index=DATES,
        columns=CODES,
    )
    label = pd.DataFrame(
        [[0.10, 0.02, -0.03, 0.04], [0.01, -0.02, 0.03, 0.04], [0.01, 0.02, -0.03, 0.04]],
        index=DATES,
        columns=CODES,
    )
    amounts = pd.DataFrame(10_000.0, index=DATES, columns=CODES)
    return scores, label, amounts


def _backtest(scores, label, amounts, **kwargs):
    holdings = []
    daily, metrics = bt.backtest_one(
        scores, label, amounts, capital=100_000, top_n=2,
        holdings_out=holdings, **kwargs,
    )
    return daily, metrics, pd.DataFrame(holdings)


@pytest.mark.parametrize("change", ["values", "nan", "infinity", "remove_date", "remove_code", "extra_code"])
def test_future_label_changes_do_not_change_selection_or_weights(change):
    scores, label, amounts = _panels()
    baseline_daily, _, baseline_holdings = _backtest(scores, label, amounts)
    changed = label.copy()
    if change == "values":
        changed = changed * -20 + 2
    elif change == "nan":
        changed.loc[DATES[0], CODES[0]] = np.nan
    elif change == "infinity":
        changed.loc[DATES[0], CODES[0]] = np.inf
    elif change == "remove_date":
        changed = changed.drop(index=DATES[1])
    elif change == "remove_code":
        changed = changed.drop(columns=CODES[0])
    else:
        changed["sz.999999"] = 1_000.0

    daily, _, holdings = _backtest(scores, changed, amounts)
    assert list(daily.index) == list(baseline_daily.index) == DATES
    pd.testing.assert_frame_equal(
        holdings[DECISION_COLUMNS], baseline_holdings[DECISION_COLUMNS],
    )
    assert holdings.groupby("date")["weight"].sum().eq(1.0).all()
    if change == "values":
        assert not daily["daily_return"].equals(baseline_daily["daily_return"])
    elif change != "extra_code":
        assert daily["daily_return"].isna().any()


def test_no_label_dates_preserves_every_prediction_day_and_selected_holding():
    scores, label, amounts = _panels()
    _, _, baseline_holdings = _backtest(scores, label, amounts)
    daily, metrics, holdings = _backtest(scores, label.iloc[:0], amounts)
    assert list(daily.index) == DATES
    pd.testing.assert_frame_equal(holdings[DECISION_COLUMNS], baseline_holdings[DECISION_COLUMNS])
    assert set(holdings["return_status"]) == {"missing_label_date"}
    assert daily["daily_return"].isna().all()
    assert daily["n_return_available"].eq(0).all()
    assert daily["missing_weight"].eq(1.0).all()
    assert metrics["n_days"] == 3


@pytest.mark.parametrize("unavailable", [np.nan, np.inf, -np.inf])
def test_top_ranked_missing_return_is_not_replaced_and_ic_has_own_coverage(unavailable):
    scores, label, amounts = _panels()
    label.loc[DATES[0], CODES[0]] = unavailable
    daily, _, holdings = _backtest(scores.iloc[:1], label, amounts)
    assert list(holdings["code"]) == CODES[:2]
    assert list(holdings["weight"]) == [0.5, 0.5]
    assert list(holdings["return_available"]) == [False, True]
    assert not holdings["return_status"].isna().any()
    row = daily.loc[DATES[0]]
    assert row["n_predicted"] == 4
    assert row["n_eligible"] == 4
    assert row["n_ic_evaluable"] == 3
    assert row["n_return_available"] == 1
    assert row["stk_num"] == 2
    assert row["missing_weight"] == pytest.approx(0.5)
    assert not row["return_complete"]
    assert pd.isna(row["daily_return"])
    assert pd.isna(row["pnl"])
    expected_ic = scores.loc[DATES[0], CODES[1:]].corr(label.loc[DATES[0], CODES[1:]])
    assert row["ic"] == pytest.approx(expected_ic)


def test_score_nan_and_infinity_are_excluded_without_using_returns():
    scores, label, amounts = _panels()
    scores.loc[DATES[0], CODES[:2]] = [np.nan, np.inf]
    label.loc[DATES[0], CODES[:2]] = [-100.0, 100.0]
    daily, _, holdings = _backtest(scores.iloc[:1], label, amounts)
    assert list(holdings["code"]) == CODES[2:]
    assert daily.iloc[0]["n_predicted"] == 2
    assert daily.iloc[0]["daily_return"] == pytest.approx(0.005)


def test_known_all_unbuyable_is_cash_but_missing_whole_mask_day_is_error():
    scores, label, amounts = _panels()
    amounts.loc[DATES[0]] = 0.0
    daily, metrics, holdings = _backtest(scores.iloc[:1], label, amounts)
    row = daily.loc[DATES[0]]
    assert row["daily_return"] == 0.0
    assert row["pnl"] == 0.0
    assert row["stk_num"] == 0
    assert row["n_eligible"] == 0
    assert row["missing_weight"] == 0.0
    assert bool(row["return_complete"])
    assert row["Nav"] == 100_000
    assert metrics["n_days"] == 1
    assert holdings.empty
    with pytest.raises(ValueError):
        _backtest(scores, label, amounts.drop(index=DATES[1]))
    unknown = amounts.copy()
    unknown.loc[DATES[1]] = np.nan
    with pytest.raises(ValueError):
        _backtest(scores, label, unknown)


def test_missing_individual_mask_record_is_reported_and_never_filled_with_label():
    scores, label, amounts = _panels()
    amounts.loc[DATES[0], CODES[0]] = np.nan
    daily, _, holdings = _backtest(scores.iloc[:1], label, amounts)
    assert list(holdings["code"]) == CODES[1:3]
    assert daily.iloc[0]["mask_missing_count"] == 1
    assert daily.iloc[0]["n_eligible"] == 3
    assert bool(daily.iloc[0]["decision_complete"])
    assert bool(daily.iloc[0]["return_complete"])
    assert daily.iloc[0]["daily_return"] == pytest.approx(-0.005)
    assert daily.iloc[0]["pnl"] == pytest.approx(-500)


def test_no_finite_prediction_is_no_signal_and_not_assumed_cash_return():
    scores, label, amounts = _panels()
    scores.loc[DATES[0]] = [np.nan, np.inf, -np.inf, np.nan]
    daily, _, holdings = _backtest(scores.iloc[:1], label, amounts)
    assert holdings.empty
    assert daily.iloc[0]["n_predicted"] == 0
    assert daily.iloc[0]["stk_num"] == 0
    assert pd.isna(daily.iloc[0]["daily_return"])
    assert pd.isna(daily.iloc[0]["pnl"])
    assert not bool(daily.iloc[0]["return_complete"])


def test_missing_return_stops_continuous_nav_and_invalidates_full_period_statistics():
    scores, label, amounts = _panels()
    label.loc[DATES[1], CODES[1]] = np.nan
    daily, metrics, _ = _backtest(scores, label, amounts)
    assert daily.iloc[0]["Nav"] == pytest.approx(106_000)
    assert daily.iloc[0]["Nav_compound"] == pytest.approx(106_000)
    assert daily.iloc[1:][["Nav", "Nav_compound"]].isna().all().all()
    # 缺口以后仍保留独立可评价的逐日收益，不能恢复一条貌似连续的净值。
    assert daily.iloc[2]["daily_return"] == pytest.approx(0.005)
    assert daily.iloc[1:]["drawdown"].isna().all()
    for key in ["ann_ret", "ann_vol", "max_drawdown", "sharpe_rf4pct",
                "total_pnl_cumsum", "final_nav_cumsum", "final_nav_compound"]:
        assert pd.isna(metrics[key]), key
    q = bt.quarterly_stats(daily)
    assert q.iloc[0]["n_days"] == 3
    assert pd.isna(q.iloc[0]["mean_ret"])
    assert pd.isna(q.iloc[0]["sum_ret"])
    assert not bool(q.iloc[0]["evaluation_complete"])


def test_complete_input_preserves_equal_weight_zero_cost_reference_and_old_api():
    scores, label, amounts = _panels()
    # Highest scorer is explicitly unbuyable on day one; only current information matters.
    amounts.loc[DATES[0], CODES[0]] = 0.0
    daily, metrics = bt.backtest_one(scores, label, amounts, 100_000, top_n=2)
    expected = pd.Series([-0.005, 0.005, 0.005], index=DATES)
    np.testing.assert_allclose(daily["daily_return"], expected)
    np.testing.assert_allclose(daily["pnl"], expected * 100_000)
    np.testing.assert_allclose(daily["Nav"], 100_000 * (1 + expected.cumsum()))
    np.testing.assert_allclose(daily["Nav_compound"], 100_000 * (1 + expected).cumprod())
    assert metrics["n_days"] == 3
    assert metrics["mean_stk_num"] == 2
    assert metrics["final_nav_cumsum"] == pytest.approx(100_500)
    assert daily["return_complete"].all()
    q = bt.quarterly_stats(daily)
    assert q.iloc[0]["sum_ret"] == pytest.approx(0.005)
    assert bool(q.iloc[0]["evaluation_complete"])


def _write_mask(module, tmp_path, mask, monkeypatch, *, version=4):
    mask_path = tmp_path / "tradable_mask.fea"
    meta_path = tmp_path / "tradable_mask_meta.json"
    monkeypatch.setattr(module, "MASK_PATH", mask_path)
    monkeypatch.setattr(module, "MASK_META_PATH", meta_path)
    module.write_fea(mask, mask_path)
    meta_path.write_text(
        json.dumps({"version": version, "columns": list(mask.columns)}), encoding="utf-8",
    )
    return mask_path, meta_path


def _amount_mask(dates=DATES):
    return pd.DataFrame([
        {"date": date, "code": code, "can_buy": 10_000.0, "can_sell": 20_000.0}
        for date in dates for code in CODES
    ])


def test_research_mask_loader_is_read_only_and_preserves_raw_amounts(monkeypatch, tmp_path):
    mask = _amount_mask()
    mask.loc[0, "can_buy"] = 12_345.67
    mask.loc[1, "can_buy"] = 0.0
    paths = _write_mask(bt, tmp_path, mask, monkeypatch)
    before = [path.read_bytes() for path in paths]
    loaded = bt.load_research_mask()
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), mask)
    assert [path.read_bytes() for path in paths] == before


def test_research_mask_loader_missing_file_does_not_build(monkeypatch, tmp_path):
    monkeypatch.setattr(bt, "MASK_PATH", tmp_path / "absent.fea")
    monkeypatch.setattr(bt, "MASK_META_PATH", tmp_path / "absent_meta.json")
    monkeypatch.setattr(bt, "build_tradable_mask", lambda *a, **k: pytest.fail("must not build"))
    with pytest.raises(FileNotFoundError):
        bt.load_research_mask()
    assert not (tmp_path / "absent.fea").exists()


@pytest.mark.parametrize("bad_mask", ["legacy", "boolean_only", "duplicate"])
def test_research_mask_loader_rejects_legacy_and_duplicate_keys(monkeypatch, tmp_path, bad_mask):
    mask = _amount_mask()
    version = 4
    if bad_mask == "legacy":
        mask["can_buy"] = True
        mask["has_label"] = True
        mask["not_limit_up"] = True
        mask["not_st"] = True
        version = 3
    elif bad_mask == "boolean_only":
        mask["can_buy"] = True
    else:
        mask = pd.concat([mask, mask.iloc[:1]], ignore_index=True)
    paths = _write_mask(bt, tmp_path, mask, monkeypatch, version=version)
    before = [path.read_bytes() for path in paths]
    with pytest.raises((ValueError, RuntimeError)):
        bt.load_research_mask()
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("column", ["can_buy", "can_sell"])
@pytest.mark.parametrize("bad_amount", [np.nan, np.inf, -1.0])
def test_research_mask_loader_rejects_invalid_amounts_without_writing(
    monkeypatch, tmp_path, column, bad_amount,
):
    mask = _amount_mask()
    mask.loc[0, column] = bad_amount
    paths = _write_mask(bt, tmp_path, mask, monkeypatch)
    before = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError, match="finite nonnegative"):
        bt.load_research_mask()
    assert [path.read_bytes() for path in paths] == before


def _disable_plots(module, monkeypatch):
    monkeypatch.setattr(module, "save_nav_png", lambda *a, **k: None)
    monkeypatch.setattr(module, "save_nav_all_png", lambda *a, **k: None)
    monkeypatch.setattr(module, "save_score_label_heatmap", lambda *a, **k: None)


def _write_inputs(module, tmp_path, scores, label, monkeypatch):
    model_name = "synthetic_step4"
    monkeypatch.setattr(module, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(module, "RESULT_ROOT", tmp_path / "results")
    model_dir = module.MODEL_ROOT / model_name
    model_dir.mkdir(parents=True)
    scores.attrs["prediction_protocol"] = "feature_only_v1"
    scores.to_pickle(model_dir / f"{model_name}.pkl")
    label_path = tmp_path / "label.fea"
    label_long = label.rename_axis("date").reset_index().melt(
        id_vars="date", var_name="code", value_name="y",
    )
    module.write_fea(label_long, label_path)
    return model_name, label_path


def test_run_writes_original_layout_updates_existing_results_and_omits_diagnostics(monkeypatch, tmp_path):
    scores, label, _ = _panels()
    model_name, label_path = _write_inputs(bt, tmp_path, scores, label, monkeypatch)
    _write_mask(bt, tmp_path, _amount_mask(), monkeypatch)
    _disable_plots(bt, monkeypatch)
    output = bt.RESULT_ROOT / model_name
    output.mkdir(parents=True)
    (output / "daily_10w.pkl").write_bytes(b"old backtest result")
    for name in ["holdings_10w.csv", "coverage_10w.csv", "heatmap_evaluation.json"]:
        (output / name).write_text("old diagnostic")
    monkeypatch.setattr(bt, "CAPITAL_SPECS", {"10w": {"capital": 100_000, "top_n": 2}})
    original_backtest = bt.backtest_one
    selections = []

    def capture_selection(*args, **kwargs):
        holdings = []
        result = original_backtest(*args, **kwargs, holdings_out=holdings)
        selections.append(pd.DataFrame(holdings)[DECISION_COLUMNS])
        return result

    monkeypatch.setattr(bt, "backtest_one", capture_selection)
    out = bt.run(model_name, label_path=label_path)
    assert out == output
    assert not (output / "research_selection_v2").exists()
    daily = pd.read_pickle(out / "daily_10w.pkl")
    assert list(daily.index) == DATES
    assert daily["daily_return"].notna().all()
    assert (out / "summary.csv").is_file()
    assert (out / "quarterly.csv").is_file()
    assert (out / f"{model_name}_score.csv").is_file()
    assert not list(out.glob("holdings_*.csv"))
    assert not list(out.glob("coverage_*.csv"))
    assert not (out / "heatmap_evaluation.json").exists()
    assert bt.run(model_name, label_path=label_path) == out
    pd.testing.assert_frame_equal(pd.read_pickle(out / "daily_10w.pkl"), daily)

    # Label coverage can change evaluation, never upstream selection.
    changed = label.drop(index=DATES[1], columns=CODES[0])
    bt.write_fea(changed.rename_axis("date").reset_index().melt(
        id_vars="date", var_name="code", value_name="y",
    ), label_path)
    out = bt.run(model_name, label_path=label_path, out_dir=tmp_path / "changed_label_results")
    pd.testing.assert_frame_equal(selections[-1], selections[0])
    daily = pd.read_pickle(out / "daily_10w.pkl")
    assert list(daily.index) == DATES
    assert pd.isna(daily.loc[DATES[1], "daily_return"])
    assert not daily["return_complete"].all()
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["research_protocol"] == "research_selection_v2"
    assert meta["prediction_protocol"] == "feature_only_v1"
    assert not list(out.glob("holdings_*.csv"))
    assert not list(out.glob("coverage_*.csv"))


@pytest.mark.parametrize("bad_input", ["missing_mask_day", "nan_amount", "infinite_amount", "negative_amount"])
def test_run_rejects_incomplete_or_invalid_mask_before_creating_results(monkeypatch, tmp_path, bad_input):
    scores, label, _ = _panels()
    model_name, label_path = _write_inputs(bt, tmp_path, scores, label, monkeypatch)
    mask = _amount_mask()
    if bad_input == "missing_mask_day":
        mask = mask.loc[mask["date"] != DATES[1]]
    else:
        values = {"nan_amount": np.nan, "infinite_amount": np.inf, "negative_amount": -1.0}
        mask.loc[0, "can_buy"] = values[bad_input]
    paths = _write_mask(bt, tmp_path, mask, monkeypatch)
    _disable_plots(bt, monkeypatch)
    before = [path.read_bytes() for path in paths]
    out = bt.RESULT_ROOT / model_name
    with pytest.raises(ValueError):
        bt.run(model_name, label_path=label_path)
    assert not out.exists()
    assert not bt.RESULT_ROOT.exists()
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("keep_columns", [True, False])
def test_empty_predictions_return_no_predictions_and_full_daily_schema(keep_columns):
    scores, label, amounts = _panels()
    scores = scores.iloc[:0] if keep_columns else pd.DataFrame()
    holdings = []
    daily, metrics = bt.backtest_one(
        scores, label, amounts, capital=100_000, top_n=2, holdings_out=holdings,
    )
    assert daily.empty
    assert holdings == []
    assert daily.index.name == "date"
    assert {
        "daily_return", "pnl", "stk_num", "ic", "n_predicted", "n_eligible",
        "mask_missing_count", "decision_complete", "n_ic_evaluable", "n_return_available",
        "missing_weight", "return_complete", "return_coverage", "evaluation_status",
        "Nav", "Nav_compound", "Max_Nav", "drawdown",
    }.issubset(daily.columns)
    assert metrics["n_days"] == 0
    assert metrics["n_complete_days"] == 0
    assert metrics["evaluation_status"] == "no_predictions"
    assert not metrics["evaluation_complete"]
    assert metrics["complete_prefix_days"] == 0
    assert metrics["complete_prefix_end"] is None
    assert pd.isna(metrics["ann_ret"])
    assert pd.isna(metrics["final_nav_cumsum"])


def _load_source(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_oos_binding_uses_oos_window_capital_and_versioned_root_with_missing_label(monkeypatch, tmp_path):
    isolated_bt = _load_source(QUANT_ROOT / "mresearch" / "backtest.py", "step4_oos_backtest")
    spec = _load_source(QUANT_ROOT / "OOS" / "scripts" / "spec.py", "step4_oos_spec")
    dates = ["20251231", "20260105", "20260831", "20260901"]
    scores = pd.DataFrame([range(4)] * len(dates), index=dates, columns=CODES, dtype=float)
    label = pd.DataFrame([range(4)] * 2, index=dates[:2], columns=CODES, dtype=float) / 100
    model_name, label_path = _write_inputs(isolated_bt, tmp_path, scores, label, monkeypatch)
    mask_path, meta_path = _write_mask(isolated_bt, tmp_path, _amount_mask(dates), monkeypatch)
    monkeypatch.setattr(spec, "MODEL_ROOT", isolated_bt.MODEL_ROOT)
    monkeypatch.setattr(spec, "RESULT_ROOT", tmp_path / "oos_results")
    monkeypatch.setattr(spec, "LABEL_PATH", label_path)
    monkeypatch.setattr(spec, "MASK_PATH", mask_path)
    monkeypatch.setattr(spec, "MASK_META_PATH", meta_path)
    spec.bind_backtest(isolated_bt)
    _disable_plots(isolated_bt, monkeypatch)
    out = isolated_bt.run(model_name)
    assert out == spec.RESULT_ROOT / model_name
    daily = pd.read_pickle(out / "daily_50w.pkl")
    assert list(daily.index) == ["20260105", "20260831"]
    assert list(daily["stk_num"]) == [4, 4]
    assert pd.isna(daily.loc["20260831", "daily_return"])
    summary = pd.read_csv(out / "summary.csv")
    assert list(summary["tag"]) == ["50w"]
    assert list(summary["capital"]) == [500_000]
    assert list(summary["top_n"]) == [10]
    exported_scores = pd.read_csv(out / f"{model_name}_score.csv", dtype={"date": str})
    assert sorted(exported_scores["date"].unique()) == ["20260105", "20260831"]
    assert bt.TEST_START == "20240101"
    assert "50w" not in bt.CAPITAL_SPECS


def test_oos_cli_forwards_optional_new_output_directory(monkeypatch, tmp_path):
    isolated_bt = _load_source(QUANT_ROOT / "mresearch" / "backtest.py", "step4_cli_backtest")
    spec = _load_source(QUANT_ROOT / "OOS" / "scripts" / "spec.py", "step4_cli_spec")
    scores, label, _ = _panels()
    model_name, label_path = _write_inputs(isolated_bt, tmp_path, scores, label, monkeypatch)
    monkeypatch.setattr(spec, "MODEL_ROOT", isolated_bt.MODEL_ROOT)
    monkeypatch.setattr(spec, "RESULT_ROOT", tmp_path / "oos_cli_results")
    monkeypatch.setattr(spec, "LABEL_PATH", label_path)
    monkeypatch.setitem(sys.modules, "spec", spec)
    entry = _load_source(QUANT_ROOT / "OOS" / "scripts" / "backtest.py", "step4_cli_entry")
    monkeypatch.setattr(entry, "_load_mresearch_py", lambda *args: isolated_bt)
    calls = []
    monkeypatch.setattr(isolated_bt, "run", lambda model, **kwargs: calls.append((model, kwargs)))
    custom_out = tmp_path / "custom_oos_run"
    monkeypatch.setattr(sys, "argv", ["oos-backtest", model_name, "--out-dir", str(custom_out)])
    entry.main()
    assert calls == [(model_name, {
        "rebuild_mask": False, "label_path": label_path, "out_dir": custom_out,
    })]
    assert isolated_bt.CAPITAL_SPECS == {"50w": {"capital": 500_000, "top_n": 10}}
    assert not custom_out.exists()


@pytest.mark.parametrize("coverage", ["no_label_days", "too_few_stocks", "available"])
def test_heatmap_reports_evaluation_coverage_and_renders_no_data_explicitly(tmp_path, coverage):
    scores, label, _ = _panels()
    scores = scores.iloc[:1]
    label = label.iloc[:1]
    if coverage == "no_label_days":
        label = label.iloc[:0]
    elif coverage == "too_few_stocks":
        label = label.iloc[:, :2]
    status = {}
    path = bt.save_score_label_heatmap(
        scores, label, tmp_path, model_name="synthetic_heatmap", nbins=3, min_stocks=3,
        evaluation_out=status,
    )
    assert path == tmp_path / "heatmap.png"
    assert path.is_file() and path.stat().st_size > 0
    assert not (tmp_path / "heatmap_evaluation.json").exists()
    assert status["minimum_stocks"] == 3
    assert status["bins"] == 3
    assert status["status"] == ("available" if coverage == "available" else "no_evaluable_days")
    assert status["n_evaluable_days"] == (1 if coverage == "available" else 0)
