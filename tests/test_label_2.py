from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

QUANT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUANT_ROOT / "label"))
import compute_label  # noqa: E402


def _panel() -> pd.DataFrame:
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    rows = []
    for i, date in enumerate(dates):
        rows.append(
            {
                "date": date,
                "code": "sz.000001",
                "open_day": 9.0 + i,
                "p_entry": 10.0 + i,
            }
        )
        rows.append(
            {
                "date": date,
                "code": "sz.000002",
                "open_day": 19.0 + i,
                "p_entry": 20.0 + i,
            }
        )
    return pd.DataFrame(rows)


def test_label_2_uses_next_day_1305_not_open():
    calendar = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    panel = _panel()
    y1 = compute_label.build_labels(panel, calendar, variant="label_1")
    y2 = compute_label.build_labels(panel, calendar, variant="label_2")

    assert set(y1["date"]) == {"2024-01-03", "2024-01-04"}
    assert set(y2["date"]) == {"2024-01-03", "2024-01-04"}

    row1 = y1[(y1["date"] == "2024-01-03") & (y1["code"] == "sz.000001")].iloc[0]
    row2 = y2[(y2["date"] == "2024-01-03") & (y2["code"] == "sz.000001")].iloc[0]
    # label_1: open(01-04) / p_entry(01-03) - 1 = 11 / 11 - 1
    assert abs(row1["y"] - (11.0 / 11.0 - 1.0)) < 1e-12
    # label_2: p_entry(01-04) / p_entry(01-03) - 1 = 12 / 11 - 1
    assert abs(row2["y"] - (12.0 / 11.0 - 1.0)) < 1e-12
    assert row1["y"] != row2["y"]


def test_label_2_nan_when_exit_price_missing():
    panel = _panel()
    panel.loc[(panel["date"] == "2024-01-04") & (panel["code"] == "sz.000002"), "p_entry"] = np.nan
    y2 = compute_label.build_labels(
        panel, ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"], variant="label_2"
    )
    hit = y2[(y2["date"] == "2024-01-03") & (y2["code"] == "sz.000002")].iloc[0]
    assert not np.isfinite(hit["y"])


def test_extract_5m_day_uses_1305_open():
    tz = ZoneInfo("Asia/Shanghai")
    rows = []
    for clock, px in [("09:35", 9.1), ("11:30", 9.2), ("13:05", 9.3), ("15:00", 9.4)]:
        hour, minute = map(int, clock.split(":"))
        rows.append(
            {
                "symbol": "SZSE.000001",
                "open": px,
                "created_at": datetime(2024, 1, 2, hour, minute, tzinfo=tz),
            }
        )
    out = compute_label.extract_label_prices_from_5m_day(pd.DataFrame(rows), "2024-01-02")
    assert len(out) == 1
    assert out.iloc[0]["code"] == "sz.000001"
    assert out.iloc[0]["open_day"] == 9.1
    assert out.iloc[0]["p_entry"] == 9.3


def test_resolve_io_does_not_clobber_label_1_spec():
    out_dir, spec = compute_label._resolve_io("label_2", "/home/wzw/Quant/label/label_1")
    assert out_dir == QUANT_ROOT / "label" / "label_2"
    assert spec.name == "label_2_spec.json"
    out1, spec1 = compute_label._resolve_io("label_1", "/home/wzw/Quant/label/label_1")
    assert spec1.name == "label_spec.json"
    assert out1 == Path("/home/wzw/Quant/label/label_1")


if __name__ == "__main__":
    test_label_2_uses_next_day_1305_not_open()
    test_label_2_nan_when_exit_price_missing()
    test_extract_5m_day_uses_1305_open()
    test_resolve_io_does_not_clobber_label_1_spec()
    print("ok")
