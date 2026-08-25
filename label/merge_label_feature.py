#!/usr/bin/env python3
"""
将 label/{name}/{YYYYMMDD}.fea 合并为单一长表（三维 tensor 展平格式）。

默认: label/label_1/{YYYYMMDD}.fea → label/label_1.fea
label_2: python3 merge_label_feature.py --in_dir label/label_2 --out label/label_2.fea

列: date, code, y
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

LABEL_ROOT = Path(__file__).resolve().parent
DEFAULT_IN_DIR = LABEL_ROOT / "label_1"
DEFAULT_OUT = LABEL_ROOT / "label_1.fea"


def merge_label_fea(in_dir: Path, out_path: Path) -> Path:
    files = sorted(in_dir.glob("*.fea"))
    if not files:
        raise FileNotFoundError(f"no *.fea under {in_dir}")

    frames = []
    for fp in tqdm(files, desc="merge_label"):
        df = pd.read_feather(fp)
        if "code" not in df.columns or "y" not in df.columns:
            raise ValueError(f"{fp} need columns code,y; got {list(df.columns)}")
        part = df[["code", "y"]].copy()
        part.insert(0, "date", fp.stem)
        frames.append(part)

    out = pd.concat(frames, axis=0, ignore_index=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_feather(out_path)
    print(
        f"[done] → {out_path}  rows={len(out)} "
        f"days={out['date'].nunique()} codes={out['code'].nunique()} "
        f"range={out['date'].min()}~{out['date'].max()}"
    )
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description="Merge daily label fea → one (date,code,y) fea")
    p.add_argument("--in_dir", type=str, default=str(DEFAULT_IN_DIR))
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = p.parse_args()
    merge_label_fea(Path(args.in_dir), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
