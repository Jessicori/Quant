#!/usr/bin/env python3
"""
从 label_2.fea 乘算 H 日标签（h21 / h63）。

  y_H(D) = ∏ (1 + y) − 1，窗口 [D, D+H)

NaN 规则：
  1. y(D) 非有限 → y_H(D) 为 NaN
  2. 窗口内 NaN 跳过（当日收益当 0），窗口长度不延长
  3. 计划终点 y(D+H-1) 为 NaN：从该日起往后找第一个有限 y 乘进去；
     直到 label_2 末尾都没有 → y_H(D) 为 NaN
  4. 日历上不够 H 天（没有 D+H-1）→ NaN

不读 5m，不覆盖 label_2 / label_2.fea。

Usage:
  python3 /home/wzw/Quant/label/compute_label_2_h.py --horizon 21
  python3 /home/wzw/Quant/label/compute_label_2_h.py --horizon 21,63
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

QUANT_ROOT = Path("/home/wzw/Quant")
LABEL_ROOT = Path(__file__).resolve().parent
DEFAULT_SRC = LABEL_ROOT / "label_2.fea"
META_DIR = LABEL_ROOT / "meta"

HORIZONS = (21, 63)


def _day_str(value: object) -> str:
    return str(value).replace("-", "").replace("/", "")[:8]


def compound_horizon(y: np.ndarray, h: int) -> np.ndarray:
    """One stock, y aligned to the shared calendar. Length n → length n."""
    y = np.asarray(y, dtype=np.float64)
    n = int(y.size)
    out = np.full(n, np.nan, dtype=np.float64)
    if h < 1 or n < h:
        return out
    finite = np.isfinite(y)
    next_finite = np.full(n, n, dtype=np.int64)
    nxt = n
    for i in range(n - 1, -1, -1):
        if finite[i]:
            nxt = i
        next_finite[i] = nxt
    contrib = np.zeros(n, dtype=np.float64)
    safe = finite & (y > -1.0)
    contrib[safe] = np.log1p(y[safe])
    wrecked = finite & (y <= -1.0)
    csum = np.cumsum(contrib)
    last = n - h + 1
    for i in range(last):
        if not finite[i]:
            continue
        end = i + h - 1
        if wrecked[i : end + 1].any():
            acc = 1.0
            for j in range(i, end + 1):
                if finite[j]:
                    acc *= 1.0 + y[j]
            if not finite[end]:
                j = int(next_finite[end])
                if j >= n:
                    continue
                acc *= 1.0 + y[j]
            out[i] = acc - 1.0
            continue
        window_log = csum[end] - (0.0 if i == 0 else csum[i - 1])
        prod = float(np.exp(window_log))
        if not finite[end]:
            j = int(next_finite[end])
            if j >= n:
                continue
            prod *= 1.0 + y[j]
        out[i] = prod - 1.0
    return out


def load_label_2(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_feather(path)
    missing = {"date", "code", "y"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    out = frame[["date", "code", "y"]].copy()
    out["date"] = out["date"].map(_day_str)
    out["code"] = out["code"].astype(str)
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    return out


def horizon_long_table(src: pd.DataFrame, h: int) -> pd.DataFrame:
    dates = sorted(src["date"].unique())
    date_index = pd.Index(dates, name="date")
    parts: list[pd.DataFrame] = []
    for code, group in src.groupby("code", sort=False):
        aligned = (
            group.drop_duplicates("date", keep="last")
            .set_index("date")["y"]
            .reindex(date_index)
        )
        values = compound_horizon(aligned.to_numpy(dtype=float), h)
        parts.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": code,
                    "y": values,
                }
            )
        )
    if not parts:
        return pd.DataFrame(columns=["date", "code", "y"])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def write_fea(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def write_daily_files(long_table: pd.DataFrame, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for date, group in long_table.groupby("date", sort=True):
        write_fea(group[["code", "y"]].reset_index(drop=True), out_dir / f"{date}.fea")
        n += 1
    return n


def write_spec(h: int, long_table: pd.DataFrame, out_dir: Path, src: Path) -> Path:
    y = long_table["y"].to_numpy(dtype=float)
    n_valid = int(np.isfinite(y).sum())
    files = sorted(out_dir.glob("*.fea")) if out_dir.is_dir() else []
    meta = {
        "name": f"ret_1300_buy_d{h}_1300",
        "execution_day": "D",
        "signal_day": "D-1",
        "entry": "D 13:00 (from label_2 compounding)",
        "exit": f"D+{h} 13:00 (from label_2 compounding)",
        "formula": f"y_H(D) = prod_(k=0..{h}-1 skip NaN) (1+y(D+k)) - 1; "
        f"if y(D+{h}-1) is NaN, push endpoint to next finite y",
        "date_semantics": "date is the actual execution day",
        "column": "y",
        "holding_window": f"D 13:00 → D+{h} 13:00, compounded from label_2",
        "horizon_trading_days": h,
        "source": str(src),
        "label_dir": str(out_dir),
        "start": files[0].stem if files else (long_table["date"].min() if len(long_table) else None),
        "end": files[-1].stem if files else (long_table["date"].max() if len(long_table) else None),
        "n_label_days": len(files) if files else int(long_table["date"].nunique()) if len(long_table) else 0,
        "n_stocks": int(long_table["code"].nunique()) if len(long_table) else 0,
        "n_rows": int(len(long_table)),
        "valid_rate": float(n_valid / len(y)) if len(y) else float("nan"),
        "nan_rule": {
            "start_nan": "y_H(D) is NaN if y(D) is NaN",
            "window_nan": "NaNs inside [D, D+H) skipped (return 0), window not extended",
            "end_nan": "if y(D+H-1) is NaN, multiply the next finite y; else NaN",
            "short_calendar": "NaN if calendar has no D+H-1",
        },
    }
    spec_path = META_DIR / f"label_2_h{h}_spec.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec_path


def parse_horizons(text: str) -> list[int]:
    values = []
    for part in str(text).split(","):
        part = part.strip().lower().removeprefix("h")
        if not part:
            continue
        h = int(part)
        if h not in HORIZONS:
            raise SystemExit(f"unsupported horizon {h}; allowed {list(HORIZONS)}")
        values.append(h)
    if not values:
        raise SystemExit("no horizons given")
    return list(dict.fromkeys(values))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compound label_2 into H-day labels")
    p.add_argument("--horizon", default="21,63", help="comma-separated, only 21 and 63")
    p.add_argument("--src", default=str(DEFAULT_SRC), help="label_2 long table")
    p.add_argument("--skip-daily", action="store_true", help="write long table + spec only")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    horizons = parse_horizons(args.horizon)
    src_path = Path(args.src)
    print(f"[load] {src_path}", flush=True)
    src = load_label_2(src_path)
    print(
        f"[load] rows={len(src)} days={src['date'].nunique()} "
        f"stocks={src['code'].nunique()} {src['date'].min()}–{src['date'].max()}",
        flush=True,
    )
    for h in horizons:
        print(f"[h{h}] compounding", flush=True)
        long_table = horizon_long_table(src, h)
        out_dir = LABEL_ROOT / f"label_2_h{h}"
        long_path = LABEL_ROOT / f"label_2_h{h}.fea"
        if not args.skip_daily:
            n_days = write_daily_files(long_table, out_dir)
            print(f"[h{h}] daily files={n_days} → {out_dir}", flush=True)
        write_fea(long_table, long_path)
        spec_path = write_spec(h, long_table, out_dir, src_path)
        valid = float(np.isfinite(long_table["y"].to_numpy(dtype=float)).mean()) if len(long_table) else float("nan")
        print(
            f"[h{h}] long={long_path} spec={spec_path} "
            f"rows={len(long_table)} valid={valid:.2%}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
