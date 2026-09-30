import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_library.validate_candidate import (
    CandidateValidationError,
    _parse_formula,
    _normalise_formula_for_parser,
    apply_direction_adjustment,
    compute_monthly_metrics,
    discover_tmp_candidates,
    evaluate_factor_values,
    has_complete_validation,
    run_validation,
    validate_tmp_candidates,
)
from factor_library.ingest_candidate import ingest_candidate
from factor_library.registry import expression_hash
from alphagen.data.gp_operators import make_gp_parser
from alphagen_qlib.field_features import build_feature_enum


def _write_sample(
    tmp_path: Path,
    *,
    availability: str = "daily",
    formula: str = "high/close",
) -> Path:
    raw_dir = tmp_path / "data" / "raw_data" / "1d" / "fea"
    factor_dir = tmp_path / "data" / "raw_data" / "adj_factor" / "fea"
    raw_dir.mkdir(parents=True)
    factor_dir.mkdir(parents=True)
    label_path = tmp_path / "label.fea"
    codes = [f"sz.{i:06d}" for i in range(1, 13)]
    dates = pd.date_range("2021-01-04", "2021-02-15", freq="D")
    label_rows = []
    for day_i, date in enumerate(dates):
        values = np.arange(1, len(codes) + 1, dtype=float) + day_i / 100
        high_values = values + 2.0 if day_i % 2 == 0 else values[::-1] + 2.0
        raw = pd.DataFrame(
            {
                "symbol": [code.replace("sz.", "SZSE.") for code in codes],
                "high": high_values,
                "low": values,
                "close": np.full(len(codes), 10.0),
                "amount": np.full(len(codes), 100.0),
                "volume": np.full(len(codes), 50.0),
            }
        )
        if day_i == 0:
            raw = raw.iloc[1:].reset_index(drop=True)
        raw.to_feather(raw_dir / f"sz_{availability}_{date:%Y%m%d}.fea")
        pd.DataFrame(
            {
                "symbol": [code.replace("sz.", "SZSE.") for code in codes],
                "adj_factor_bwd": np.ones(len(codes)),
                "adj_factor_bwd_acc": np.arange(1, len(codes) + 1, dtype=float),
            }
        ).to_feather(factor_dir / f"sz_daily_{date:%Y%m%d}.fea")
        label_rows.extend(
            {"date": date.strftime("%Y%m%d"), "code": code, "y": value / 100}
            for code, value in zip(codes, values)
        )
    pd.DataFrame(label_rows).to_feather(label_path)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "source_candidate_id": "TMP-TEST-001",
                "name": "sample",
                "formula": formula,
                "source_type": "manual",
                "expression_hash": "",
                "raw_data": "1d",
                "field_batch": None,
                "availability": availability,
                "label_definition": {"path": "label.fea"},
                "validation_config": {
                    "validation_start": "2021-01-04",
                    "validation_end": "2021-02-12",
                },
            }
        ),
        encoding="utf-8",
    )
    return metadata_path


def test_raw_values_use_cumulative_backward_adjustment(tmp_path: Path) -> None:
    metadata_path = _write_sample(tmp_path, formula="close")
    result = run_validation(
        metadata_path,
        output_dir=tmp_path / "out",
        quant_root=tmp_path,
        plots=False,
    )
    value = result.values[
        (result.values["date"] == "20210105")
        & (result.values["code"] == "sz.000002")
    ]["value"].iloc[0]
    # Daily values shift source D-1 to execution D.  On 2021-01-04,
    # sz.000002 has raw close=10 and cumulative backward factor=2.
    assert np.isclose(value, 20.0)


def test_raw_amount_and_volume_are_not_backward_adjusted(tmp_path: Path) -> None:
    for formula, expected in (("amount", 100.0), ("volume", 50.0)):
        case = tmp_path / formula
        metadata_path = _write_sample(case, formula=formula)
        result = run_validation(
            metadata_path,
            output_dir=case / "out",
            quant_root=case,
            plots=False,
        )
        value = result.values[
            (result.values["date"] == "20210105")
            & (result.values["code"] == "sz.000002")
        ]["value"].iloc[0]
        # Same source day as the close test: adj_factor_bwd_acc=2.
        assert np.isclose(value, expected)


def test_derived_vwap_uses_price_adjustment_not_amount(tmp_path: Path) -> None:
    metadata_path = _write_sample(tmp_path, formula="vwap")
    result = run_validation(
        metadata_path,
        output_dir=tmp_path / "out",
        quant_root=tmp_path,
        plots=False,
    )
    value = result.values[
        (result.values["date"] == "20210105")
        & (result.values["code"] == "sz.000002")
    ]["value"].iloc[0]
    # Raw amount=100, volume=50, adj=2 → unadjusted VWAP=2, adjusted=4.
    assert np.isclose(value, 4.0)


def test_raw_values_require_adjustment_panel(tmp_path: Path) -> None:
    metadata_path = _write_sample(tmp_path)
    factor_path = (
        tmp_path / "data" / "raw_data" / "adj_factor" / "fea" / "sz_daily_20210104.fea"
    )
    factor_path.unlink()
    with np.testing.assert_raises_regex(
        CandidateValidationError,
        "missing cumulative backward-adjustment panels",
    ):
        run_validation(
            metadata_path,
            output_dir=tmp_path / "out",
            quant_root=tmp_path,
            plots=False,
        )


def test_candidate_validation_outputs(tmp_path: Path) -> None:
    metadata_path = _write_sample(tmp_path)
    result = run_validation(
        metadata_path,
        output_dir=tmp_path / "out",
        quant_root=tmp_path,
        plots=False,
    )
    assert len(result.values) == 40 * 12
    # ``daily`` values use the prior source day, so the first execution day
    # has no eligible source value in this fixture.
    assert len(result.daily_metrics) == 39
    assert result.daily_metrics["date"].min() == "20210105"
    first_daily_value = result.values[
        (result.values["date"] == "20210105")
        & (result.values["code"] == "sz.000002")
    ]["value"].iloc[0]
    assert np.isclose(first_daily_value, 0.4)
    assert set(result.monthly_metrics["month"]) == {"2021-01", "2021-02"}
    assert np.isfinite(result.monthly_metrics["ic"]).all()
    assert result.report["factor_total_rows"] == 39 * 12 - 1
    assert result.report["factor_unavailable_rows"] == 13
    assert result.report["factor_missing_probability"] == 0.0
    assert result.report["factor_direction_sign"] == 1
    validation_values = pd.read_feather(tmp_path / "out" / "validation_values.fea")
    assert len(validation_values) == result.report["factor_total_rows"]
    assert validation_values["date"].min() == "20210105"
    assert (
        (validation_values["date"] == "20210105")
        & (validation_values["code"] == "sz.000001")
    ).sum() == 0
    assert (tmp_path / "out" / "validation_report.json").exists()


def test_monthly_icir_uses_sample_std() -> None:
    daily = pd.DataFrame(
        {
            "date": ["20210101", "20210102", "20210201"],
            "ic": [1.0, 3.0, 2.0],
            "rank_ic": [1.0, 3.0, 2.0],
            "top10pct_return": [0.1, 0.2, 0.3],
            "bottom10pct_return": [-0.1, -0.2, -0.3],
            "top10_return": [0.1, 0.2, 0.3],
            "bottom10_return": [-0.1, -0.2, -0.3],
        }
    )
    monthly = compute_monthly_metrics(daily)
    assert np.isclose(monthly.loc[0, "ic"], 2.0)
    assert np.isclose(monthly.loc[0, "icir"], np.sqrt(2.0))


def test_negative_ic_swaps_portfolio_returns_only() -> None:
    daily = pd.DataFrame(
        {
            "date": ["20210101"],
            "ic": [-0.2],
            "top10pct_return": [-0.03],
            "bottom10pct_return": [0.02],
            "top10_return": [-0.04],
            "bottom10_return": [0.03],
        }
    )
    adjusted, sign, mean_ic = apply_direction_adjustment(daily)
    assert sign == -1
    assert np.isclose(mean_ic, -0.2)
    assert np.isclose(adjusted.loc[0, "top10pct_return_adjusted"], 0.02)
    assert np.isclose(adjusted.loc[0, "bottom10pct_return_adjusted"], -0.03)
    assert np.isclose(adjusted.loc[0, "top10_return_adjusted"], 0.03)


def test_ingest_candidate_reuses_validation_values(tmp_path: Path) -> None:
    metadata_path = _write_sample(tmp_path)
    candidate_dir = metadata_path.parent
    run_validation(
        metadata_path,
        output_dir=candidate_dir,
        quant_root=tmp_path,
        plots=False,
    )
    active = ingest_candidate(
        candidate_dir,
        library_root=tmp_path / "library",
        calc_start="2021-01-01",
        calc_end="2021-02-15",
        quant_root=tmp_path,
    )
    assert active["factor_id"] == "FL000001"
    assert active["status"] == "active"
    assert active["validation_ic"] is not None
    assert active["validation_icir"] is not None
    assert active["validation_missing_rate"] == 0.0
    assert "validation_config" not in active
    assert "calc_start" not in active and "calc_end" not in active
    values = pd.read_parquet(tmp_path / "library" / active["value_store_path"])
    # 42 execution days (2021-01-05~2021-02-15), with the first source
    # day's missing code filtered during materialization.
    assert len(values) == 42 * 12 - 1
    assert values["date"].max() == "20210215"


def test_morning_values_remain_on_execution_day(tmp_path: Path) -> None:
    metadata_path = _write_sample(tmp_path, availability="morning")
    result = run_validation(
        metadata_path,
        output_dir=tmp_path / "out",
        quant_root=tmp_path,
        plots=False,
    )

    # Morning fields are available on the execution day, so no date shift is
    # applied. The fixture's first source-file code is intentionally missing.
    assert len(result.daily_metrics) == 40
    assert result.daily_metrics["date"].min() == "20210104"
    first_morning_value = result.values[
        (result.values["date"] == "20210104")
        & (result.values["code"] == "sz.000002")
    ]["value"].iloc[0]
    assert np.isclose(first_morning_value, 0.4)
    assert result.report["factor_total_rows"] == 40 * 12 - 1
    assert result.report["factor_unavailable_rows"] == 1


def test_discover_tmp_candidates_excludes_example_zero(tmp_path: Path) -> None:
    for name, has_metadata in (
        ("000", True),
        ("001", True),
        ("010", True),
        ("002", False),
        ("notes", True),
    ):
        candidate = tmp_path / name
        candidate.mkdir()
        if has_metadata:
            (candidate / "metadata.json").write_text("{}", encoding="utf-8")
    assert [path.name for path in discover_tmp_candidates(tmp_path)] == ["001", "010"]


def test_has_complete_validation_requires_matching_report(tmp_path: Path) -> None:
    candidate = tmp_path / "001"
    candidate.mkdir()
    formula = "high/close"
    hashed = expression_hash(formula)
    metadata = {
        "source_candidate_id": "TMP-TEST-001",
        "formula": formula,
        "expression_hash": hashed,
    }
    (candidate / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (candidate / "validation_values.fea").write_bytes(b"placeholder")
    report = {
        "source_candidate_id": "TMP-TEST-001",
        "expression_hash": hashed,
        "monthly_mean_ic": 0.01,
        "monthly_mean_icir": 0.02,
        "factor_missing_probability": 0.0,
    }
    (candidate / "validation_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert has_complete_validation(candidate)

    report["expression_hash"] = "deadbeef"
    (candidate / "validation_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert not has_complete_validation(candidate)

    (candidate / "validation_values.fea").unlink()
    report["expression_hash"] = hashed
    (candidate / "validation_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert not has_complete_validation(candidate)


def test_validate_tmp_candidates_skips_existing_and_excludes_zero(
    tmp_path: Path, monkeypatch
) -> None:
    tmp_root = tmp_path / "tmp"
    formula = "high/close"
    hashed = expression_hash(formula)
    metadata = {
        "source_candidate_id": "TMP-TEST-001",
        "name": "sample",
        "formula": formula,
        "expression_hash": hashed,
    }
    example = tmp_root / "000"
    skipped = tmp_root / "001"
    pending = tmp_root / "002"
    for directory in (example, skipped, pending):
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (skipped / "validation_values.fea").write_bytes(b"placeholder")
    (skipped / "validation_report.json").write_text(
        json.dumps(
            {
                "source_candidate_id": "TMP-TEST-001",
                "expression_hash": hashed,
                "monthly_mean_ic": 0.11,
                "monthly_mean_icir": 0.22,
                "factor_missing_probability": 0.0,
            }
        ),
        encoding="utf-8",
    )

    calls: list[str] = []

    def fake_run(metadata_path, **kwargs):
        calls.append(Path(metadata_path).parent.name)
        report = {
            "monthly_mean_ic": 0.03,
            "monthly_mean_icir": 0.04,
            "monthly_mean_rank_ic": 0.05,
        }
        output = Path(kwargs["output_dir"]) if kwargs.get("output_dir") else Path(metadata_path).parent
        output.mkdir(parents=True, exist_ok=True)
        (output / "validation_report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )
        return type(
            "Result",
            (),
            {
                "output_dir": output,
                "report": report,
                "daily_metrics": pd.DataFrame({"date": ["20210104"]}),
                "monthly_metrics": pd.DataFrame({"month": ["2021-01"]}),
            },
        )()

    monkeypatch.setattr(
        "factor_library.validate_candidate.run_validation", fake_run
    )
    summary = validate_tmp_candidates(tmp_root=tmp_root, plots=False)
    assert calls == ["002"]
    assert summary["counts"] == {"ok": 1, "skipped": 1, "error": 0}
    statuses = {item["candidate"]: item["status"] for item in summary["results"]}
    assert statuses == {"001": "skipped", "002": "ok"}
    assert (tmp_root / "validate_batch_summary.json").is_file()


def test_validate_tmp_candidates_force_and_output_subdir(
    tmp_path: Path, monkeypatch
) -> None:
    tmp_root = tmp_path / "tmp"
    formula = "high/close"
    hashed = expression_hash(formula)
    metadata = {
        "source_candidate_id": "TMP-TEST-001",
        "name": "sample",
        "formula": formula,
        "expression_hash": hashed,
    }
    candidate = tmp_root / "001"
    candidate.mkdir(parents=True)
    (candidate / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (candidate / "validation_values.fea").write_bytes(b"placeholder")
    (candidate / "validation_report.json").write_text(
        json.dumps(
            {
                "source_candidate_id": "TMP-TEST-001",
                "expression_hash": hashed,
                "monthly_mean_ic": 0.11,
                "monthly_mean_icir": 0.22,
                "factor_missing_probability": 0.0,
            }
        ),
        encoding="utf-8",
    )
    calls: list[str] = []

    def fake_run(metadata_path, **kwargs):
        calls.append(str(kwargs.get("output_dir")))
        report = {
            "monthly_mean_ic": 0.03,
            "monthly_mean_icir": 0.04,
            "monthly_mean_rank_ic": 0.05,
        }
        output = Path(kwargs["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "validation_report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )
        return type(
            "Result",
            (),
            {
                "output_dir": output,
                "report": report,
                "daily_metrics": pd.DataFrame({"date": ["20210104"]}),
                "monthly_metrics": pd.DataFrame({"month": ["2021-01"]}),
            },
        )()

    monkeypatch.setattr("factor_library.validate_candidate.run_validation", fake_run)
    skipped = validate_tmp_candidates(tmp_root=tmp_root, plots=False)
    assert skipped["counts"]["skipped"] == 1
    assert calls == []

    sub = validate_tmp_candidates(
        tmp_root=tmp_root, plots=False, output_subdir="h21"
    )
    assert sub["counts"] == {"ok": 1, "skipped": 0, "error": 0}
    assert Path(calls[0]).name == "h21"
    assert (candidate / "validation_report.json").is_file()
    assert (candidate / "h21" / "validation_report.json").is_file()

    forced = validate_tmp_candidates(tmp_root=tmp_root, plots=False, force=True)
    assert forced["counts"]["ok"] == 1
    assert len(calls) == 2


def test_alpha191_field_catalog_formulas_parse() -> None:
    root = Path(__file__).parents[1]
    feature_list = json.loads(
        (root / "data/fields/1d/meta/feature_list.json").read_text()
    )
    catalog = json.loads(
        (root / "data/fields/1d/meta/field_catalog.json").read_text()
    )["fields"]
    raw_names = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "vwap",
        "ret_1d",
        "ret_3d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "vol_5d",
        "vol_10d",
        "vol_20d",
        "vwap_dev",
        "amihud_1d",
    ]
    parser = make_gp_parser(
        feature_enum=build_feature_enum(raw_names + feature_list["feature_names"]),
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )

    for field_name in feature_list["feature_names"]:
        formula = catalog[field_name]["formula"]
        assert _normalise_formula_for_parser(formula)
        _parse_formula(parser, formula)


def test_cs_neutralize_residual_strips_size_exposure() -> None:
    import torch
    from alphagen.data.gp_operators import CSNeutralize

    parser = make_gp_parser(
        feature_enum=build_feature_enum(
            ["f_np_yoy", "f_sue", "f_days_since_report", "f_mkt_cap"]
        ),
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )
    # Both functional and cs_ alias forms resolve to the same operator.
    assert str(_parse_formula(parser, "CSNeutralize(f_np_yoy,Log(f_mkt_cap))")) == (
        "CSNeutralize($f_np_yoy,Log($f_mkt_cap))"
    )
    assert str(_parse_formula(parser, "cs_neutralize(f_sue,Log(f_mkt_cap))")) == (
        "CSNeutralize($f_sue,Log($f_mkt_cap))"
    )
    _parse_formula(
        parser,
        "CSNeutralize(Mul(f_sue,Pow(0.99342034,f_days_since_report)),Log(f_mkt_cap))",
    )

    torch.manual_seed(0)
    days, stocks = 4, 60
    x = torch.randn(days, stocks)
    noise = torch.randn(days, stocks)
    y = 3.0 + 2.0 * x + noise  # size slope 2.0 that must be removed
    op = CSNeutralize.__new__(CSNeutralize)
    resid = op._apply(y, x)
    for i in range(days):
        row, xi = resid[i], x[i]
        assert abs(float(row.mean())) < 1e-5  # residual is de-meaned per day
        corr_x = torch.corrcoef(torch.stack([row, xi]))[0, 1]
        assert abs(float(corr_x)) < 1e-4  # orthogonal to size

    # NaN inputs are masked; a size column without variation cannot identify
    # the slope, so the whole cross-section becomes NaN.
    y2, x2 = y.clone(), x.clone()
    y2[0, 0] = float("nan")
    x2[0, 1] = float("nan")
    resid2 = op._apply(y2, x2)
    assert torch.isnan(resid2[0, 0]) and torch.isnan(resid2[0, 1])
    assert int(torch.isfinite(resid2[0]).sum()) == stocks - 2
    x3 = x.clone()
    x3[2, :] = 5.0
    assert torch.isnan(op._apply(y, x3)[2]).all()


def _write_field_day(
    root: Path,
    batch: str,
    day: str,
    frame: pd.DataFrame,
) -> None:
    directory = root / "data" / "fields" / batch / "daily"
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_feather(directory / f"{day}.fea")


def test_multiple_field_batches_are_merged(tmp_path: Path) -> None:
    day = "20210104"
    _write_field_day(
        tmp_path,
        "financial/daily_v1",
        day,
        pd.DataFrame({"code": ["sz.000001"], "f_mkt_cap": [10.0]}),
    )
    _write_field_day(
        tmp_path,
        "financial/daily_v2",
        day,
        pd.DataFrame({"code": ["sz.000001"], "f_npm": [4.0]}),
    )
    values = evaluate_factor_values(
        {
            "formula": "f_npm+f_mkt_cap",
            "raw_data": None,
            "field_batch": ["financial/daily_v1", "financial/daily_v2"],
            "availability": "daily",
            "validation_config": {
                "validation_start": day,
                "validation_end": day,
            },
        },
        quant_root=tmp_path,
        window_start=day,
        window_end=day,
        daily_execution_date="20210105",
    )
    row = values[values["source_available"]].iloc[0]
    assert row["date"] == "20210105"
    assert row["code"] == "sz.000001"
    assert np.isclose(row["value"], 14.0)


def test_overlapping_field_batch_columns_raise(tmp_path: Path) -> None:
    day = "20210104"
    shared = pd.DataFrame({"code": ["sz.000001"], "f_npm": [1.0]})
    _write_field_day(tmp_path, "financial/daily_v1", day, shared)
    _write_field_day(tmp_path, "financial/daily_v2", day, shared.copy())
    with np.testing.assert_raises_regex(
        CandidateValidationError,
        "duplicate factor fields across sources on 20210104: f_npm",
    ):
        evaluate_factor_values(
            {
                "formula": "f_npm",
                "raw_data": None,
                "field_batch": ["financial/daily_v1", "financial/daily_v2"],
                "availability": "daily",
                "validation_config": {
                    "validation_start": day,
                    "validation_end": day,
                },
            },
            quant_root=tmp_path,
            window_start=day,
            window_end=day,
            daily_execution_date="20210105",
        )


def test_eps_constant_replace_keeps_field_names() -> None:
    assert _normalise_formula_for_parser("f_eps_sq") == "f_eps_sq"
    assert _normalise_formula_for_parser("f_eps_ttm_yoy") == "f_eps_ttm_yoy"
    assert (
        _normalise_formula_for_parser("volume/(Mean(volume,5)+eps)")
        == "volume/(Mean(volume,5)+0.000000000001)"
    )
    parser = make_gp_parser(
        feature_enum=build_feature_enum(["f_eps_sq", "f_eps_ttm", "volume"]),
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )
    _parse_formula(parser, "f_eps_sq")
    _parse_formula(parser, "volume/(Mean(volume,5)+eps)")
