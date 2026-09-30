import json
from pathlib import Path

import pandas as pd

from factor_library.export import export_fea
from factor_library.library import FactorLibrary
from factor_library.update_daily_values import update_daily_values


def _write_calendar(root: Path) -> Path:
    path = root / "calendar.json"
    path.write_text(
        json.dumps({"dates": ["2021-01-04", "2021-01-05"]}),
        encoding="utf-8",
    )
    return path


def _create_active_factor(
    root: Path,
    *,
    availability: str,
    factor_id: str = "FLTEST001",
    candidate_suffix: str | None = None,
    library: FactorLibrary | None = None,
    codes: list[str] | None = None,
    date: str = "20210104",
) -> tuple[FactorLibrary, dict]:
    library = library or FactorLibrary(root / "factorZoo")
    suffix = candidate_suffix or f"{availability.upper()}-{factor_id}"
    candidate_id = f"TMP-TEST-{suffix}"
    metadata = {
        "name": f"sample-{availability}-{factor_id}",
        "formula": "close",
        "source_type": "manual",
        "raw_data": "1d",
        "field_batch": None,
        "availability": availability,
        "label_definition": {"name": "label_1", "path": "label.fea"},
    }
    library.register_candidate(metadata, candidate_id=candidate_id)
    library.record_validation(
        candidate_id,
        metrics={},
        config={},
        passed=True,
    )
    codes = codes or ["sz.000001"]
    return (
        library,
        library.promote_candidate(
            candidate_id,
            factor_id,
            pd.DataFrame(
                {
                    "date": [date] * len(codes),
                    "code": list(codes),
                    "value": [1.0] * len(codes),
                }
            ),
        ),
    )


def _write_raw_source(root: Path, *, availability: str, day: str) -> None:
    raw_dir = root / "data" / "raw_data" / "1d" / "fea"
    factor_dir = root / "data" / "raw_data" / "adj_factor" / "fea"
    raw_dir.mkdir(parents=True, exist_ok=True)
    factor_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "symbol": ["SZSE.000001"],
            "close": [10.0],
        }
    ).to_feather(raw_dir / f"sz_{availability}_{day}.fea")
    pd.DataFrame(
        {
            "symbol": ["SZSE.000001"],
            "adj_factor_bwd_acc": [2.0],
        }
    ).to_feather(factor_dir / f"sz_daily_{day}.fea")


def test_daily_update_uses_t_minus_one_without_target_day_file(tmp_path: Path) -> None:
    library, active = _create_active_factor(tmp_path, availability="daily")
    # A real update has historical panels for rolling operators. This ensures
    # the explicit execution-date mapping does not also emit the final history
    # row under the same target date.
    _write_raw_source(tmp_path, availability="daily", day="20210101")
    _write_raw_source(tmp_path, availability="daily", day="20210104")
    report = update_daily_values(
        "2021-01-05",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )

    assert report["counts"] == {
        "updated": 1,
        "skipped_existing": 0,
        "skipped_incomplete_data": 0,
        "error": 0,
    }
    values = library.read_values(
        factor_ids=[active["factor_id"]],
        versions=[active["version"]],
        availability="daily",
        start="20210105",
        end="20210105",
    )
    assert values["value"].tolist() == [20.0]
    assert not values.duplicated(["date", "code", "factor_id", "version"]).any()

    rerun = update_daily_values(
        "20210105",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )
    assert rerun["counts"]["skipped_existing"] == 1


def test_update_skips_daily_factor_when_t_minus_one_is_missing(tmp_path: Path) -> None:
    library, _ = _create_active_factor(tmp_path, availability="daily")
    report = update_daily_values(
        "20210105",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )

    assert report["counts"]["skipped_incomplete_data"] == 1
    result = report["results"][0]
    assert result["status"] == "skipped_incomplete_data"
    assert result["source_date"] == "20210104"
    assert any("sz_daily_20210104.fea" in path for path in result["missing_paths"])


def test_update_skips_morning_factor_when_target_morning_data_is_missing(
    tmp_path: Path,
) -> None:
    library, _ = _create_active_factor(tmp_path, availability="morning")
    report = update_daily_values(
        "20210105",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )

    result = report["results"][0]
    assert result["status"] == "skipped_incomplete_data"
    assert result["source_date"] == "20210105"
    assert any("sz_morning_20210105.fea" in path for path in result["missing_paths"])


def test_existing_factor_versions_on_date_matches_base_and_updates(
    tmp_path: Path,
) -> None:
    library, active = _create_active_factor(tmp_path, availability="daily")
    factor_id = active["factor_id"]
    version = active["version"]
    library.store.write_base(
        factor_id,
        version,
        pd.DataFrame(
            {
                "date": ["20210105"],
                "code": ["sz.000001"],
                "value": [1.0],
            }
        ),
        "daily",
        overwrite=True,
    )
    library.append_daily_values(
        "20210105",
        pd.DataFrame(
            {
                "date": ["20210105", "20210105"],
                "code": ["sz.000001", "sz.000002"],
                "factor_id": [factor_id, factor_id],
                "version": [version, version],
                "value": [2.0, 3.0],
            }
        ),
        "daily",
    )

    counts = library.store.existing_factor_versions_on_date("20210105", "daily")
    assert counts == {(factor_id, version): 2}


def test_compact_updates_merges_into_base_and_clears_parts(tmp_path: Path) -> None:
    library, active = _create_active_factor(tmp_path, availability="daily")
    factor_id = active["factor_id"]
    version = active["version"]
    library.append_daily_values(
        "20210105",
        pd.DataFrame(
            {
                "date": ["20210105"],
                "code": ["sz.000002"],
                "factor_id": [factor_id],
                "version": [version],
                "value": [9.0],
            }
        ),
        "daily",
    )
    update_parts = list(library.store.updates_root.glob("*/*/part-*.parquet"))
    assert update_parts

    compacted = library.compact_updates("daily")
    assert compacted == len(update_parts)
    assert list(library.store.updates_root.glob("*/*/part-*.parquet")) == []

    values = library.read_values(
        factor_ids=[factor_id],
        versions=[version],
        availability="daily",
    )
    assert set(values["date"]) == {"20210104", "20210105"}
    assert set(values["code"]) == {"sz.000001", "sz.000002"}
    base = library.store.base_path(factor_id, version, "daily")
    base_values = pd.read_parquet(base)
    assert set(base_values["date"]) == {"20210104", "20210105"}


def _restore_index_to_dates(library: FactorLibrary, availability: str, dates: set[str]) -> None:
    index = library.store.read_index(availability)
    index = index[index["date"].astype(str).isin(dates)][["date", "code"]]
    library.store.write_index(index, availability, overwrite=True)


def test_daily_update_upserts_index_without_dropping_history(tmp_path: Path) -> None:
    library, _ = _create_active_factor(tmp_path, availability="daily")
    _write_raw_source(tmp_path, availability="daily", day="20210101")
    _write_raw_source(tmp_path, availability="daily", day="20210104")
    report = update_daily_values(
        "2021-01-05",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )

    assert report["counts"]["updated"] == 1
    index = library.store.read_index("daily")
    assert set(index["date"]) == {"20210104", "20210105"}
    assert set(index.loc[index["date"] == "20210105", "code"]) == {"sz.000001"}


def test_rerun_after_interrupted_index_refresh_keeps_all_stored_codes(
    tmp_path: Path,
) -> None:
    library, first = _create_active_factor(tmp_path, availability="daily")
    _, second = _create_active_factor(
        tmp_path,
        availability="daily",
        factor_id="FLTEST002",
        library=library,
        codes=["sz.000001"],
    )
    library.append_daily_values(
        "20210105",
        pd.DataFrame(
            {
                "date": ["20210105"],
                "code": ["sz.000001"],
                "factor_id": [first["factor_id"]],
                "version": [first["version"]],
                "value": [2.0],
            }
        ),
        "daily",
        rebuild_index=False,
    )
    library.append_daily_values(
        "20210105",
        pd.DataFrame(
            {
                "date": ["20210105", "20210105"],
                "code": ["sz.000001", "sz.000002"],
                "factor_id": [second["factor_id"], second["factor_id"]],
                "version": [second["version"], second["version"]],
                "value": [3.0, 4.0],
            }
        ),
        "daily",
        rebuild_index=False,
    )
    _restore_index_to_dates(library, "daily", {"20210104"})
    assert "20210105" not in set(library.store.read_index("daily")["date"])

    report = update_daily_values(
        "20210105",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )
    assert report["counts"]["skipped_existing"] == 2
    assert report["counts"]["updated"] == 0

    index = library.store.read_index("daily")
    assert set(index["date"]) == {"20210104", "20210105"}
    assert set(index.loc[index["date"] == "20210105", "code"]) == {
        "sz.000001",
        "sz.000002",
    }

    wide = export_fea(
        library,
        members=[
            (first["factor_id"], first["version"]),
            (second["factor_id"], second["version"]),
        ],
        availability="daily",
        start="20210105",
        end="20210105",
    )
    assert set(wide["code"]) == {"sz.000001", "sz.000002"}
    assert wide.loc[wide["code"] == "sz.000002", "F002"].tolist() == [4.0]


def test_missing_index_falls_back_to_full_rebuild(tmp_path: Path) -> None:
    library, active = _create_active_factor(tmp_path, availability="daily")
    library.append_daily_values(
        "20210105",
        pd.DataFrame(
            {
                "date": ["20210105"],
                "code": ["sz.000003"],
                "factor_id": [active["factor_id"]],
                "version": [active["version"]],
                "value": [8.0],
            }
        ),
        "daily",
        rebuild_index=False,
    )
    library.store.index_path("daily").unlink()

    report = update_daily_values(
        "20210105",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )
    assert report["counts"]["skipped_existing"] == 1

    index = library.store.read_index("daily")
    assert set(index["date"]) == {"20210104", "20210105"}
    assert set(index.loc[index["date"] == "20210105", "code"]) == {"sz.000003"}


def test_daily_update_reads_every_field_batch(tmp_path: Path) -> None:
    library = FactorLibrary(tmp_path / "factorZoo")
    candidate_id = "TMP-TEST-MULTI"
    registered = library.register_candidate(
        {
            "name": "npm-plus-cap",
            "formula": "f_npm+f_mkt_cap",
            "source_type": "manual",
            "raw_data": None,
            "field_batch": ["financial/daily_v1", "financial/daily_v2"],
            "availability": "daily",
            "label_definition": {"name": "label_3", "path": "label/label_3.fea"},
        },
        candidate_id=candidate_id,
    )
    assert registered["field_batch"] == ["financial/daily_v1", "financial/daily_v2"]
    library.record_validation(candidate_id, metrics={}, config={}, passed=True)
    active = library.promote_candidate(
        candidate_id,
        "FLTESTMULTI",
        pd.DataFrame({"date": ["20210104"], "code": ["sz.000001"], "value": [1.0]}),
    )
    assert library.list_factors(status="active")[0]["field_batch"] == [
        "financial/daily_v1",
        "financial/daily_v2",
    ]

    def _write(batch: str, column: str, value: float) -> None:
        directory = tmp_path / "data" / "fields" / batch / "daily"
        directory.mkdir(parents=True)
        pd.DataFrame({"code": ["sz.000001"], column: [value]}).to_feather(
            directory / "20210104.fea"
        )

    _write("financial/daily_v2", "f_npm", 4.0)
    report = update_daily_values(
        "2021-01-05",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )
    assert report["counts"]["skipped_incomplete_data"] == 1
    assert any(
        "daily_v1" in path
        for path in report["results"][0]["missing_paths"]
    )

    _write("financial/daily_v1", "f_mkt_cap", 10.0)
    report = update_daily_values(
        "2021-01-05",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )
    assert report["counts"]["updated"] == 1
    values = library.read_values(
        factor_ids=[active["factor_id"]],
        versions=[active["version"]],
        availability="daily",
        start="20210105",
        end="20210105",
    )
    assert values["value"].tolist() == [14.0]


def test_single_field_batch_stays_a_string(tmp_path: Path) -> None:
    library = FactorLibrary(tmp_path / "factorZoo")
    registered = library.register_candidate(
        {
            "name": "bp",
            "formula": "f_bp",
            "source_type": "manual",
            "raw_data": None,
            "field_batch": "financial/daily_v1",
            "availability": "daily",
            "label_definition": {"name": "label_3", "path": "label/label_3.fea"},
        },
        candidate_id="TMP-TEST-ONE",
    )
    assert registered["field_batch"] == "financial/daily_v1"


def test_incremental_index_upsert_does_not_scan_full_history(
    tmp_path: Path, monkeypatch
) -> None:
    library, _ = _create_active_factor(tmp_path, availability="daily")
    _write_raw_source(tmp_path, availability="daily", day="20210101")
    _write_raw_source(tmp_path, availability="daily", day="20210104")

    def _forbid_full_read(self, *args, **kwargs):
        raise AssertionError("read_values must not run during incremental index upsert")

    monkeypatch.setattr(
        "factor_library.store.ParquetValueStore.read_values",
        _forbid_full_read,
    )
    report = update_daily_values(
        "2021-01-05",
        library_root=library.root,
        calendar_path=_write_calendar(tmp_path),
        quant_root=tmp_path,
    )
    assert report["counts"]["updated"] == 1
    index = library.store.read_index("daily")
    assert set(index["date"]) == {"20210104", "20210105"}
