"""早盘末卖一/买一挂单金额 → tradable_mask 日文件。"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa

QUANT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUANT_ROOT / "label"))
import compute_tradable_mask as ctm  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")


def _ts(clock: str) -> datetime:
    h, m, s = (int(x) for x in clock.split(":"))
    return datetime(2024, 1, 2, h, m, s, tzinfo=TZ)


def _table(rows: list[dict]) -> pa.Table:
    df = pd.DataFrame(rows)
    return pa.Table.from_pandas(df, preserve_index=False)


def test_to_sz_code() -> None:
    assert ctm.to_sz_code("SZSE.000001") == "sz.000001"
    assert ctm.to_sz_code("sz.300001") == "sz.300001"


def test_last_tick_is_1130_not_1129() -> None:
    rows = [
        {
            "symbol": "SZSE.000001",
            "created_at": _ts("11:29:57"),
            "a1": 9.20,
            "a1_v": 100.0,
            "b1": 9.10,
            "b1_v": 200.0,
        },
        {
            "symbol": "SZSE.000001",
            "created_at": _ts("11:30:00"),
            "a1": 9.28,
            "a1_v": 1_051_300.0,
            "b1": 9.27,
            "b1_v": 1_524_469.0,
        },
        {
            "symbol": "SZSE.000001",
            "created_at": _ts("13:00:00"),
            "a1": 1.0,
            "a1_v": 1.0,
            "b1": 1.0,
            "b1_v": 1.0,
        },
    ]
    out = ctm.last_morning_book_from_table(_table(rows))
    assert len(out) == 1
    row = out.iloc[0]
    assert row["code"] == "sz.000001"
    assert abs(float(row["can_buy"]) - 9.28 * 1_051_300.0) < 1e-6
    assert abs(float(row["can_sell"]) - 9.27 * 1_524_469.0) < 1e-6


def test_missing_or_nonpositive_book_is_zero() -> None:
    rows = [
        {
            "symbol": "SZSE.000002",
            "created_at": _ts("11:30:00"),
            "a1": 0.0,
            "a1_v": 100.0,
            "b1": 10.0,
            "b1_v": 0.0,
        },
        {
            "symbol": "SZSE.000003",
            "created_at": _ts("11:30:00"),
            "a1": np.nan,
            "a1_v": 100.0,
            "b1": 10.0,
            "b1_v": np.nan,
        },
    ]
    out = ctm.last_morning_book_from_table(_table(rows)).set_index("code")
    assert float(out.loc["sz.000002", "can_buy"]) == 0.0
    assert float(out.loc["sz.000002", "can_sell"]) == 0.0
    assert float(out.loc["sz.000003", "can_buy"]) == 0.0
    assert float(out.loc["sz.000003", "can_sell"]) == 0.0


def test_tick_path_prefers_daily(tmp_path: Path) -> None:
    daily = tmp_path / "sz_daily_20240102.fea"
    morning = tmp_path / "sz_morning_20240102.fea"
    daily.write_bytes(b"d")
    morning.write_bytes(b"m")
    path, source = ctm.tick_path("20240102", tmp_path)
    assert path == daily
    assert source == "daily"
    daily.unlink()
    path, source = ctm.tick_path("20240102", tmp_path)
    assert path == morning
    assert source == "morning"


def test_process_date_writes_fea(tmp_path: Path) -> None:
    tick_dir = tmp_path / "tick"
    out_dir = tmp_path / "out"
    tick_dir.mkdir()
    rows = [
        {
            "symbol": "SZSE.000001",
            "created_at": _ts("11:30:00"),
            "a1": 10.0,
            "a1_v": 100.0,
            "b1": 9.0,
            "b1_v": 50.0,
            "open": 10.0,
        }
    ]
    table = _table(rows)
    src = tick_dir / "sz_morning_20240102.fea"
    with pa.OSFile(str(src), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    info = ctm.process_date("2024-01-02", tick_dir=tick_dir, out_dir=out_dir)
    assert info["status"] == "ok"
    assert info["source"] == "morning"
    got = pa.ipc.open_file(pa.memory_map(str(out_dir / "20240102.fea"), "r")).read_all().to_pandas()
    assert list(got.columns) == ["code", "can_buy", "can_sell"]
    assert float(got.iloc[0]["can_buy"]) == 1000.0
    assert float(got.iloc[0]["can_sell"]) == 450.0
    skip = ctm.process_date(
        "20240102", tick_dir=tick_dir, out_dir=out_dir, skip_existing=True
    )
    assert skip["status"] == "skip"
