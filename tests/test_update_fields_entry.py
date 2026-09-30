import importlib.util
from pathlib import Path

SCRIPT = Path("/home/wzw/Quant/data/fields/update_fields.py")


def _load():
    spec = importlib.util.spec_from_file_location("fields_update_fields", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_morning_is_two_noon_panels():
    update_fields = _load()
    names = [name for name, _script, _extra in update_fields.jobs_for("morning", "20260923")]
    assert names == ["5m/morning_v1", "tick/morning_v1"]


def test_daily_adds_missing_morning_panels(tmp_path, monkeypatch):
    update_fields = _load()
    monkeypatch.setitem(
        update_fields.MORNING_FEA_DIR,
        "5m/morning_v1",
        tmp_path / "5m",
    )
    monkeypatch.setitem(
        update_fields.MORNING_FEA_DIR,
        "tick/morning_v1",
        tmp_path / "tick",
    )
    (tmp_path / "5m").mkdir()
    (tmp_path / "5m" / "20260923.fea").write_bytes(b"")

    names = [name for name, _script, _extra in update_fields.jobs_for("daily", "2026-09-23")]
    assert names == [
        "tick/morning_v1",
        "5m/daily_v1",
        "tick/daily_v1",
        "financial/daily_v1",
        "financial/daily_v2",
        "industry/daily_v1",
    ]

    (tmp_path / "tick").mkdir()
    (tmp_path / "tick" / "20260923.fea").write_bytes(b"")
    names = [name for name, _script, _extra in update_fields.jobs_for("daily", "20260923")]
    assert names == [
        "5m/daily_v1",
        "tick/daily_v1",
        "financial/daily_v1",
        "financial/daily_v2",
        "industry/daily_v1",
    ]


def test_commands_forward_date_and_overwrite():
    update_fields = _load()
    python = Path("/usr/bin/python3")
    morning = update_fields.build_command(
        python,
        "5m/scripts/update_fields.py",
        ["--panel", "morning_v1", "--overwrite"],
        "20260923",
    )
    daily = update_fields.build_command(
        python,
        "industry/scripts/update_fields.py",
        ["--panel", "daily_v1", "--overwrite"],
        "20260923",
    )
    assert morning == [
        "/usr/bin/python3",
        "/home/wzw/Quant/data/fields/5m/scripts/update_fields.py",
        "--panel",
        "morning_v1",
        "--overwrite",
        "--date",
        "20260923",
    ]
    assert daily == [
        "/usr/bin/python3",
        "/home/wzw/Quant/data/fields/industry/scripts/update_fields.py",
        "--panel",
        "daily_v1",
        "--overwrite",
        "--date",
        "20260923",
    ]
