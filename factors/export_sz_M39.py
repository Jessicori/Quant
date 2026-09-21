#!/usr/bin/env python3
"""sz_39 → 市值 OLS 中性化宽表 sz_M39_*.fea。

每个交易日、除 F026(f_mkt_cap) 外的每一列：
    x = a + b · log(F026) + e
用残差 e 替换 x。F026 原样保留。x 或市值非有限 / 市值≤0 → 残差为 NaN。
有效点 < 3，或 log 市值几乎无截面方差时：能算则截面去均值，否则 NaN。

Usage:
  python3 /home/wzw/Quant/factors/export_sz_M39.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
from tqdm import tqdm

QUANT_ROOT = Path("/home/wzw/Quant")
FEATURES_DIR = QUANT_ROOT / "factors" / "features"
DEFAULT_SRC = FEATURES_DIR / "sz_39_20220101_20251231.fea"
DEFAULT_OUT = FEATURES_DIR / "sz_M39_20220101_20251231.fea"
SIZE_COL = "F026"
VAR_EPS = 1e-12


def read_fea(path: Path) -> pd.DataFrame:
    with pa.memory_map(str(path), "r") as src:
        return ipc.open_file(src).read_all().to_pandas()


def write_fea(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    opts = ipc.IpcWriteOptions(compression="zstd")
    with pa.OSFile(str(tmp), "wb") as sink:
        with ipc.new_file(sink, table.schema, options=opts) as writer:
            writer.write_table(table)
    tmp.replace(path)


def ols_resid(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    out = np.full(y.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(z)
    n = int(mask.sum())
    if n < 3:
        return out
    yy = y[mask]
    zz = z[mask]
    z0 = zz - zz.mean()
    y0 = yy - yy.mean()
    zz_ss = float(np.dot(z0, z0))
    if zz_ss < VAR_EPS:
        out[mask] = y0
        return out
    slope = float(np.dot(z0, y0) / zz_ss)
    intercept = float(yy.mean() - slope * zz.mean())
    out[mask] = yy - (intercept + slope * zz)
    return out


def neutralize(df: pd.DataFrame, size_col: str = SIZE_COL) -> pd.DataFrame:
    f_cols = [c for c in df.columns if str(c).startswith("F") and c != size_col]
    if size_col not in df.columns:
        raise KeyError(f"missing size column {size_col}")
    if not f_cols:
        raise RuntimeError("no F* columns to neutralize")

    out_blocks: list[pd.DataFrame] = []
    skipped_days = 0
    for date, g in tqdm(df.groupby("date", sort=True), desc="neutralize"):
        cap = pd.to_numeric(g[size_col], errors="coerce").to_numpy(dtype=np.float64)
        logcap = np.full(cap.shape, np.nan, dtype=np.float64)
        ok = np.isfinite(cap) & (cap > 0)
        logcap[ok] = np.log(cap[ok])
        if int(np.isfinite(logcap).sum()) < 3:
            skipped_days += 1
        block = g.copy()
        for col in f_cols:
            y = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=np.float64)
            block[col] = ols_resid(y, logcap).astype(np.float32)
        block[size_col] = g[size_col].astype(np.float32)
        out_blocks.append(block)

    out = pd.concat(out_blocks, axis=0, ignore_index=True)
    out = out[df.columns.tolist()]
    if skipped_days:
        print(f"[warn] {skipped_days} days had <3 finite log(mkt_cap); those residuals NaN")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OLS size-neutralize sz_39 → sz_M39")
    p.add_argument("--src", default=str(DEFAULT_SRC))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    src = Path(args.src)
    out_path = Path(args.out)
    if not src.is_file():
        raise SystemExit(f"missing source {src}")

    print(f"[load] {src}")
    df = read_fea(src)
    df["date"] = df["date"].astype(str)
    df["code"] = df["code"].astype(str)
    print(f"[src] rows={len(df)} days={df['date'].nunique()} codes={df['code'].nunique()}")

    out = neutralize(df)
    write_fea(out, out_path)
    print(
        f"[done] {out_path} rows={len(out)} days={out['date'].nunique()} "
        f"codes={out['code'].nunique()} size={out_path.stat().st_size / 1e6:.1f}MB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
