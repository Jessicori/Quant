import importlib.util
from pathlib import Path

import pytest


def _load():
    path = Path(__file__).resolve().parents[1] / "factors" / "export_library_features.py"
    spec = importlib.util.spec_from_file_location("export_library_features", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


mod = _load()


def _member(factor_id: str) -> dict:
    return {
        "factor_id": factor_id,
        "version": 1,
        "availability": "daily",
        "column_name": mod.column_from_factor_id(factor_id),
    }


def test_parse_factor_bound_accepts_common_forms():
    assert mod.parse_factor_bound("001") == 1
    assert mod.parse_factor_bound("328") == 328
    assert mod.parse_factor_bound("F329") == 329
    assert mod.parse_factor_bound("FL000350") == 350


def test_filter_keeps_original_columns_and_count():
    members = [_member(f"FL{n:06d}") for n in range(1, 351)]
    price = mod.filter_members_by_id_range(members, 1, 328)
    financial = mod.filter_members_by_id_range(members, 329, 350)
    assert [item["column_name"] for item in price] == [f"F{n:03d}" for n in range(1, 329)]
    assert [item["factor_id"] for item in financial] == [
        f"FL{n:06d}" for n in range(329, 351)
    ]
    assert mod.output_filename(len(price), "20220101", "20251231") == (
        "sz_328_20220101_20251231.fea"
    )
    assert mod.output_filename(len(financial), "20220101", "20251231") == (
        "sz_22_20220101_20251231.fea"
    )


def test_unbounded_filter_returns_every_member():
    members = [_member("FL000001"), _member("FL000002")]
    assert mod.filter_members_by_id_range(members, None, None) == members


def test_filter_skips_deprecated_numbers_and_keeps_columns():
    members = [_member("FL000001"), _member("FL000003")]
    kept = mod.filter_members_by_id_range(members, 1, 3, skip_numbers={2})
    assert [item["factor_id"] for item in kept] == ["FL000001", "FL000003"]
    assert [item["column_name"] for item in kept] == ["F001", "F003"]


def test_filter_rejects_gaps_and_reversed_bounds():
    members = [_member("FL000001"), _member("FL000003")]
    with pytest.raises(RuntimeError, match="FL000002"):
        mod.filter_members_by_id_range(members, 1, 3)
    with pytest.raises(ValueError, match="after end"):
        mod.filter_members_by_id_range(members, 3, 1)
    with pytest.raises(ValueError, match="together"):
        mod.filter_members_by_id_range(members, 1, None)
