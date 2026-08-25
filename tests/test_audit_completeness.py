import json
from pathlib import Path

import pandas as pd

from factor_library.audit_completeness import audit_factor_completeness
from factor_library.library import FactorLibrary


def _write_calendar(root: Path, dates: list[str]) -> Path:
    path = root / "calendar.json"
    path.write_text(json.dumps({"dates": dates}), encoding="utf-8")
    return path


def _create_active_factor(
    root: Path,
    *,
    factor_id: str,
    availability: str,
    values: pd.DataFrame,
) -> FactorLibrary:
    library = FactorLibrary(root / "factorZoo")
    candidate_id = f"TMP-{factor_id}"
    metadata = {
        "name": f"sample-{factor_id}",
        "formula": "close",
        "source_type": "manual",
        "raw_data": "1d",
        "field_batch": None,
        "availability": availability,
        "label_definition": {"name": "label_1", "path": "label.fea"},
    }
    library.register_candidate(metadata, candidate_id=candidate_id)
    library.record_validation(candidate_id, metrics={}, config={}, passed=True)
    library.promote_candidate(candidate_id, factor_id, values)
    return library


def test_audit_reports_start_and_fully_missing_dates(tmp_path: Path) -> None:
    library = _create_active_factor(
        tmp_path,
        factor_id="FLAUDIT01",
        availability="daily",
        values=pd.DataFrame(
            {
                "date": ["20210104", "20210106"],
                "code": ["sz.000001", "sz.000001"],
                "value": [1.0, 2.0],
            }
        ),
    )
    report = audit_factor_completeness(
        start="2021-01-04",
        library_root=library.root,
        calendar_path=_write_calendar(
            tmp_path,
            ["2021-01-04", "2021-01-05", "2021-01-06"],
        ),
    )

    assert report["counts"] == {
        "factors": 1,
        "complete": 0,
        "missing": 1,
        "empty": 0,
        "missing_date_total": 1,
    }
    result = report["results"][0]
    assert result["start_date"] == "2021-01-04"
    assert result["first_present_date"] == "2021-01-04"
    assert result["end_date"] == "2021-01-06"
    assert result["missing_dates"] == ["2021-01-05"]
    assert result["audit_status"] == "missing"
    assert Path(report["report_path"]).is_file()


def test_manual_start_is_used_as_audit_window_start(tmp_path: Path) -> None:
    library = _create_active_factor(
        tmp_path,
        factor_id="FLAUDIT01B",
        availability="daily",
        values=pd.DataFrame(
            {
                "date": ["20210105", "20210106"],
                "code": ["sz.000001", "sz.000001"],
                "value": [1.0, 2.0],
            }
        ),
    )
    report = audit_factor_completeness(
        start="2021-01-04",
        end="2021-01-06",
        library_root=library.root,
        calendar_path=_write_calendar(
            tmp_path,
            ["2021-01-04", "2021-01-05", "2021-01-06"],
        ),
    )

    result = report["results"][0]
    assert result["start_date"] == "2021-01-04"
    assert result["first_present_date"] == "2021-01-05"
    assert result["missing_dates"] == ["2021-01-04"]
    assert result["audit_status"] == "missing"


def test_partial_stock_coverage_is_not_a_missing_day(tmp_path: Path) -> None:
    library = _create_active_factor(
        tmp_path,
        factor_id="FLAUDIT02",
        availability="morning",
        values=pd.DataFrame(
            {
                "date": ["20210104", "20210105"],
                "code": ["sz.000001", "sz.000002"],
                "value": [1.0, 3.0],
            }
        ),
    )
    report = audit_factor_completeness(
        start="2021-01-04",
        library_root=library.root,
        calendar_path=_write_calendar(
            tmp_path,
            ["2021-01-04", "2021-01-05"],
        ),
        availability="morning",
    )

    result = report["results"][0]
    assert result["missing_dates"] == []
    assert result["audit_status"] == "complete"
    assert report["counts"]["complete"] == 1


def test_nan_only_day_counts_as_missing(tmp_path: Path) -> None:
    library = _create_active_factor(
        tmp_path,
        factor_id="FLAUDIT03",
        availability="daily",
        values=pd.DataFrame(
            {
                "date": ["20210104", "20210105", "20210106"],
                "code": ["sz.000001", "sz.000001", "sz.000001"],
                "value": [1.0, float("nan"), 2.0],
            }
        ),
    )
    report = audit_factor_completeness(
        start="2021-01-04",
        library_root=library.root,
        calendar_path=_write_calendar(
            tmp_path,
            ["2021-01-04", "2021-01-05", "2021-01-06"],
        ),
        end="2021-01-06",
    )

    result = report["results"][0]
    assert result["start_date"] == "2021-01-04"
    assert result["first_present_date"] == "2021-01-04"
    assert result["missing_dates"] == ["2021-01-05"]
