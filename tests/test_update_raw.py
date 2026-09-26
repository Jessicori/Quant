import importlib.util
from pathlib import Path

SCRIPT = Path("/home/wzw/Quant/data/raw_data/update_raw.py")


def _load():
    spec = importlib.util.spec_from_file_location("update_raw", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_morning_skips_daily_only_datasets():
    update_raw = _load()
    names = [name for name, _script, _extra in update_raw.jobs_for("morning")]
    assert names == ["5m", "tick"]


def test_daily_calls_every_dataset_in_order():
    update_raw = _load()
    names = [name for name, _script, _extra in update_raw.jobs_for("daily")]
    assert names == ["1d", "5m", "tick", "adj_factor", "financial", "industry"]


def test_commands_forward_a_single_date():
    update_raw = _load()
    python = Path("/usr/bin/python3")
    morning = update_raw.build_command(python, "xy_sz_5m.py", ["morning"], "2026-09-24")
    daily_adj = update_raw.build_command(python, "xy_sz_adj_factor.py", [], "2026-09-24")
    daily_fin = update_raw.build_command(
        python, "xy_sz_financial.py", ["daily"], "2026-09-24",
    )
    assert morning == [
        "/usr/bin/python3",
        "/home/wzw/Quant/scripts/xy_sz_5m.py",
        "morning",
        "--date",
        "2026-09-24",
    ]
    assert daily_adj == [
        "/usr/bin/python3",
        "/home/wzw/Quant/scripts/xy_sz_adj_factor.py",
        "--date",
        "2026-09-24",
    ]
    assert daily_fin == [
        "/usr/bin/python3",
        "/home/wzw/Quant/scripts/xy_sz_financial.py",
        "daily",
        "--date",
        "2026-09-24",
    ]
