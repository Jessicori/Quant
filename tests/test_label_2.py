"""label_2: D 13:00 买入、D+1 13:00 卖出；池子含退市票。"""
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
import compute_label  # noqa: E402
import compute_label_2 as cl2  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")


def _ts(day: str, clock: str) -> datetime:
    y, m, d = int(day[:4]), int(day[4:6]), int(day[6:])
    h, mi, s = (int(x) for x in clock.split(":"))
    return datetime(y, m, d, h, mi, s, tzinfo=TZ)


def _table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)


def _write_fea(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = _table(rows)
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def test_extract_5m_uses_1305_open_as_1300() -> None:
    rows = [
        {"symbol": "SZSE.000001", "open": 9.1, "created_at": _ts("20240102", "09:35:00")},
        {"symbol": "SZSE.000001", "open": 9.2, "created_at": _ts("20240102", "11:30:00")},
        {"symbol": "SZSE.000001", "open": 9.3, "created_at": _ts("20240102", "13:05:00")},
        {"symbol": "SZSE.000001", "open": 9.4, "created_at": _ts("20240102", "15:00:00")},
    ]
    out = cl2.extract_1300_open_from_5m_day(pd.DataFrame(rows))
    assert abs(float(out.loc["sz.000001"]) - 9.3) < 1e-12


def test_build_y_union_and_nan() -> None:
    p_buy = pd.Series({"sz.000001": 10.0, "sz.000005": 1.0, "sz.000023": np.nan})
    p_sell = pd.Series({"sz.000001": 11.0, "sz.000413": 2.0})
    y = cl2.build_y(p_buy, p_sell).set_index("code")["y"]
    assert abs(float(y.loc["sz.000001"]) - 0.1) < 1e-12
    assert not np.isfinite(y.loc["sz.000005"])
    assert not np.isfinite(y.loc["sz.000023"])
    assert not np.isfinite(y.loc["sz.000413"])
    assert set(y.index) == {"sz.000001", "sz.000005", "sz.000023", "sz.000413"}


def test_apply_adj_uses_day_factor() -> None:
    px = pd.Series({"sz.000001": 10.0, "sz.000002": 8.0})
    adj = pd.Series({"sz.000001": 2.0})
    out = cl2.apply_adj(px, adj)
    assert abs(float(out.loc["sz.000001"]) - 20.0) < 1e-12
    assert abs(float(out.loc["sz.000002"]) - 8.0) < 1e-12


def test_process_date_includes_delisted(tmp_path: Path) -> None:
    five_dir = tmp_path / "5m"
    adj_dir = tmp_path / "adj"
    out_dir = tmp_path / "out"
    _write_fea(
        five_dir / "sz_daily_20240102.fea",
        [
            {
                "symbol": "SZSE.000001",
                "open": 10.0,
                "created_at": _ts("20240102", "13:05:00"),
            },
            {
                "symbol": "SZSE.000005",
                "open": 1.0,
                "created_at": _ts("20240102", "13:05:00"),
            },
        ],
    )
    _write_fea(
        five_dir / "sz_daily_20240103.fea",
        [
            {
                "symbol": "SZSE.000001",
                "open": 11.0,
                "created_at": _ts("20240103", "13:05:00"),
            },
            {
                "symbol": "SZSE.000005",
                "open": 1.2,
                "created_at": _ts("20240103", "13:05:00"),
            },
            {
                "symbol": "SZSE.000023",
                "open": 3.0,
                "created_at": _ts("20240103", "13:05:00"),
            },
        ],
    )
    info = cl2.process_date(
        "20240102",
        "20240103",
        five_m_dir=five_dir,
        adj_dir=adj_dir,
        out_dir=out_dir,
        skip_adjust=True,
    )
    assert info["status"] == "ok"
    got = pa.ipc.open_file(pa.memory_map(str(out_dir / "20240102.fea"), "r")).read_all().to_pandas()
    assert list(got.columns) == ["code", "y"]
    got = got.set_index("code")["y"]
    assert abs(float(got.loc["sz.000001"]) - 0.1) < 1e-12
    assert abs(float(got.loc["sz.000005"]) - 0.2) < 1e-12
    assert "sz.000023" in got.index
    assert not np.isfinite(got.loc["sz.000023"])
    skip = cl2.process_date(
        "20240102",
        "20240103",
        five_m_dir=five_dir,
        adj_dir=adj_dir,
        out_dir=out_dir,
        skip_existing=True,
        skip_adjust=True,
    )
    assert skip["status"] == "skip"


def test_resolve_io_does_not_clobber_label_1_spec() -> None:
    out_dir, spec = compute_label._resolve_io("label_2", "/home/wzw/Quant/label/label_1")
    assert out_dir == QUANT_ROOT / "label" / "label_2"
    assert spec.name == "label_2_spec.json"
    out1, spec1 = compute_label._resolve_io("label_1", "/home/wzw/Quant/label/label_1")
    assert spec1.name == "label_spec.json"
    assert out1 == Path("/home/wzw/Quant/label/label_1")
