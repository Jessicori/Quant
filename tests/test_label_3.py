"""label_3: T 13:00 买入、T+H 13:00 卖出（价比）；T+H 停牌则卖出日顺延。"""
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
import compute_label_3 as cl3  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
CAL = [
    "20240102",
    "20240103",
    "20240104",
    "20240105",
    "20240108",
    "20240109",
]


def _ts(day: str, clock: str) -> datetime:
    y, m, d = int(day[:4]), int(day[4:6]), int(day[6:])
    h, mi, s = (int(x) for x in clock.split(":"))
    return datetime(y, m, d, h, mi, s, tzinfo=TZ)


def _write_fea(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def _bar(day: str, symbol: str, open_: float) -> dict:
    return {
        "symbol": symbol,
        "open": open_,
        "created_at": _ts(day, "13:05:00"),
    }


def _write_day(five_dir: Path, day: str, rows: list[dict]) -> None:
    _write_fea(five_dir / f"sz_daily_{day}.fea", rows)


def test_planned_sell_date_is_t_plus_horizon() -> None:
    assert cl3.planned_sell_date("20240102", CAL, 1) == "20240103"
    assert cl3.planned_sell_date("20240102", CAL, 3) == "20240105"
    assert cl3.planned_sell_date("20240105", CAL, 3) is None


def test_find_sell_skips_halt_and_uses_next_day() -> None:
    px = {
        "20240102": pd.Series({"sz.000001": 10.0}),
        "20240103": pd.Series({"sz.000001": 10.1}),
        "20240104": pd.Series({"sz.000001": 10.2}),
        "20240105": pd.Series(dtype=float),
        "20240108": pd.Series({"sz.000001": 12.0}),
    }
    out = cl3.find_sell_prices(px, CAL, "20240102", ["sz.000001"], horizon=3)
    assert abs(float(out.loc["sz.000001"]) - 12.0) < 1e-12


def test_find_sell_never_resumes_is_nan() -> None:
    px = {
        "20240102": pd.Series({"sz.000001": 10.0}),
        "20240105": pd.Series(dtype=float),
        "20240108": pd.Series(dtype=float),
        "20240109": pd.Series(dtype=float),
    }
    out = cl3.find_sell_prices(px, CAL, "20240102", ["sz.000001"], horizon=3)
    assert not np.isfinite(out.loc["sz.000001"])


def test_process_date_price_ratio_and_adj(tmp_path: Path) -> None:
    five_dir = tmp_path / "5m"
    adj_dir = tmp_path / "adj"
    out_dir = tmp_path / "out"
    _write_day(five_dir, "20240102", [_bar("20240102", "SZSE.000001", 10.0)])
    _write_day(five_dir, "20240103", [_bar("20240103", "SZSE.000001", 10.5)])
    _write_day(five_dir, "20240104", [_bar("20240104", "SZSE.000001", 10.8)])
    _write_day(five_dir, "20240105", [_bar("20240105", "SZSE.000001", 11.0)])
    _write_fea(
        adj_dir / "sz_daily_20240102.fea",
        [{"symbol": "SZSE.000001", "adj_factor_bwd_acc": 2.0}],
    )
    _write_fea(
        adj_dir / "sz_daily_20240105.fea",
        [{"symbol": "SZSE.000001", "adj_factor_bwd_acc": 3.0}],
    )
    info = cl3.process_date(
        "20240102",
        CAL,
        five_m_dir=five_dir,
        adj_dir=adj_dir,
        out_dir=out_dir,
        horizon=3,
    )
    assert info["status"] == "ok"
    assert info["next"] == "20240105"
    assert info["n_extended"] == 0
    got = (
        pa.ipc.open_file(pa.memory_map(str(out_dir / "20240102.fea"), "r"))
        .read_all()
        .to_pandas()
        .set_index("code")["y"]
    )
    # (11*3) / (10*2) - 1 = 0.65
    assert abs(float(got.loc["sz.000001"]) - 0.65) < 1e-12


def test_process_date_postpone_halt_and_ignore_inner_gap(tmp_path: Path) -> None:
    five_dir = tmp_path / "5m"
    adj_dir = tmp_path / "adj"
    out_dir = tmp_path / "out"
    _write_day(
        five_dir,
        "20240102",
        [
            _bar("20240102", "SZSE.000001", 10.0),
            _bar("20240102", "SZSE.000002", 20.0),
            _bar("20240102", "SZSE.000003", 8.0),
        ],
    )
    # inner halt on 000001 does not matter; 000002 missing on T+3 then back
    _write_day(five_dir, "20240103", [_bar("20240103", "SZSE.000002", 21.0)])
    _write_day(five_dir, "20240104", [_bar("20240104", "SZSE.000002", 21.5)])
    _write_day(
        five_dir,
        "20240105",
        [
            _bar("20240105", "SZSE.000001", 11.0),
            _bar("20240105", "SZSE.000003", 9.0),
        ],
    )
    _write_day(
        five_dir,
        "20240108",
        [
            _bar("20240108", "SZSE.000002", 24.0),
            _bar("20240108", "SZSE.000004", 1.0),
        ],
    )
    info = cl3.process_date(
        "20240102",
        CAL,
        five_m_dir=five_dir,
        adj_dir=adj_dir,
        out_dir=out_dir,
        skip_adjust=True,
        horizon=3,
    )
    assert info["status"] == "ok"
    assert info["n_extended"] == 1
    got = (
        pa.ipc.open_file(pa.memory_map(str(out_dir / "20240102.fea"), "r"))
        .read_all()
        .to_pandas()
        .set_index("code")["y"]
    )
    assert list(got.index) == ["sz.000001", "sz.000002", "sz.000003"]
    assert abs(float(got.loc["sz.000001"]) - 0.1) < 1e-12
    assert abs(float(got.loc["sz.000002"]) - 0.2) < 1e-12
    assert abs(float(got.loc["sz.000003"]) - 0.125) < 1e-12
    assert "sz.000004" not in got.index


def test_process_date_missing_buy_or_never_sell_is_nan(tmp_path: Path) -> None:
    five_dir = tmp_path / "5m"
    out_dir = tmp_path / "out"
    _write_day(
        five_dir,
        "20240102",
        [
            _bar("20240102", "SZSE.000001", 10.0),
            _bar("20240102", "SZSE.000005", 1.0),
        ],
    )
    _write_day(
        five_dir,
        "20240105",
        [
            _bar("20240105", "SZSE.000001", 11.0),
            _bar("20240105", "SZSE.000413", 2.0),
        ],
    )
    info = cl3.process_date(
        "20240102",
        CAL,
        five_m_dir=five_dir,
        adj_dir=tmp_path / "adj",
        out_dir=out_dir,
        skip_adjust=True,
        horizon=3,
    )
    assert info["status"] == "ok"
    got = (
        pa.ipc.open_file(pa.memory_map(str(out_dir / "20240102.fea"), "r"))
        .read_all()
        .to_pandas()
        .set_index("code")["y"]
    )
    assert abs(float(got.loc["sz.000001"]) - 0.1) < 1e-12
    assert not np.isfinite(got.loc["sz.000005"])
    assert not np.isfinite(got.loc["sz.000413"])
    skip = cl3.process_date(
        "20240102",
        CAL,
        five_m_dir=five_dir,
        adj_dir=tmp_path / "adj",
        out_dir=out_dir,
        skip_existing=True,
        skip_adjust=True,
        horizon=3,
    )
    assert skip["status"] == "skip"


def test_process_date_does_not_write_label_2(tmp_path: Path) -> None:
    five_dir = tmp_path / "5m"
    out_dir = tmp_path / "label_3"
    _write_day(five_dir, "20240102", [_bar("20240102", "SZSE.000001", 10.0)])
    _write_day(five_dir, "20240105", [_bar("20240105", "SZSE.000001", 11.0)])
    cl3.process_date(
        "20240102",
        CAL,
        five_m_dir=five_dir,
        adj_dir=tmp_path / "adj",
        out_dir=out_dir,
        skip_adjust=True,
        horizon=3,
    )
    assert (out_dir / "20240102.fea").exists()
    assert not (tmp_path / "label_2").exists()
    assert cl3.OUT_DIR.name == "label_3"
    assert cl3.SPEC_PATH.name == "label_3_spec.json"
    assert cl3.LABEL_SPEC_BASE["name"] == "ret_1300_buy_d21_1300"
