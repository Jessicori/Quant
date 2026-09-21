"""
已训模型打分做截面 z-score 后等权融合（2 路及以上）。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/fuse.py \\
    --models ResNet_314 XGB_314 --name ResXGB_314

  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/fuse.py \\
    --models ResNet_314 XGB_314 MLP_39_label3 --name ResXGBMLP_314

输入:
  mresearch/model/{base}/{base}.pkl   # 预测打分 (date × code)

输出:
  mresearch/model/{name}/{name}.pkl   # 融合打分，格式与基础模型相同
  mresearch/model/{name}/fuse_meta.json

规则（与现有 ResXGB_240 一致）:
  每个交易日对各套分数分别做截面 z-score（skipna，std ddof=1），再 1/N 等权。
  任一侧为 NaN 则融合为 NaN。标准差为 0 的截面，有值处置 0。
  日期取各套交集；股票取并集（列序：第一套，再按后续套补缺）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from scripts.config import MRESEARCH_ROOT  # noqa: E402

MODEL_ROOT = MRESEARCH_ROOT / "model"


def _day_str(x) -> str:
    return str(x).replace("-", "")[:8]


def resolve_pred_path(model_name: str) -> Path:
    d = MODEL_ROOT / model_name
    candidates = [
        d / f"{model_name}.pkl",
        d / "predicted_ret.pkl",
        d / "predictions.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p
    if not d.is_dir():
        raise FileNotFoundError(f"model dir not found: {d}")
    pkls = [p for p in sorted(d.glob("*.pkl")) if not p.name.startswith("mdl_para_")]
    if len(pkls) == 1:
        return pkls[0]
    raise FileNotFoundError(
        f"prediction pkl not found under {d}; tried {[c.name for c in candidates]}"
    )


def load_scores(model_name: str) -> Tuple[pd.DataFrame, Path]:
    path = resolve_pred_path(model_name)
    df = pd.read_pickle(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{path}: expect DataFrame scores, got {type(df)}")
    out = df.copy()
    out.index = out.index.map(_day_str)
    out.columns = out.columns.map(str)
    out = out.sort_index()
    out = out.loc[:, ~out.columns.duplicated()]
    return out.astype(float), path


def zscore_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """按行（交易日）截面 z-score；NaN 不填。std=0 → 有值处置 0。"""
    mu = df.mean(axis=1, skipna=True)
    sd = df.std(axis=1, skipna=True, ddof=1)
    out = df.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
    const = sd.eq(0)
    if const.any():
        block = df.loc[const]
        out.loc[const] = block.where(block.isna(), 0.0)
    return out


def fuse_scores(*panels: pd.DataFrame) -> pd.DataFrame:
    if len(panels) < 2:
        raise ValueError("need at least two score panels")
    dates = panels[0].index
    for p in panels[1:]:
        dates = dates.intersection(p.index)
    if dates.empty:
        raise ValueError("score panels have no overlapping dates")
    dates = dates.sort_values()
    codes = list(panels[0].columns)
    seen = set(codes)
    for p in panels[1:]:
        for c in p.columns:
            if c not in seen:
                codes.append(c)
                seen.add(c)
    aligned = [p.reindex(index=dates, columns=codes) for p in panels]
    zs = [zscore_cross_section(p) for p in aligned]
    stacked = zs[0]
    for z in zs[1:]:
        stacked = stacked + z
    return stacked / float(len(zs))


def run(
    model_a: str,
    model_b: str,
    name: str,
    *,
    extra: Sequence[str] = (),
    force: bool = False,
) -> Path:
    models = [model_a, model_b, *extra]
    if len(set(models)) != len(models):
        raise ValueError(f"base models must be unique, got {models}")
    if name in set(models):
        raise ValueError(f"--name {name!r} collides with a base model; pick a new name")

    out_dir = MODEL_ROOT / name
    out_path = out_dir / f"{name}.pkl"
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} already exists; pass --force to overwrite")

    loaded = [load_scores(m) for m in models]
    for m, (scores, path) in zip(models, loaded):
        print(f"[load] {m}: {path}  {scores.shape}")

    fused = fuse_scores(*(scores for scores, _ in loaded))
    out_dir.mkdir(parents=True, exist_ok=True)
    fused.to_pickle(out_path)

    n = len(models)
    w = 1.0 / n
    n_nan = int(fused.isna().sum().sum())
    n_cells = int(fused.size)
    meta = {
        "model": name,
        "parents": models,
        "parent_paths": [str(path) for _, path in loaded],
        "method": (
            "daily cross-section z-score (pandas std ddof=1), "
            f"equal weight {w:g} × {n}"
        ),
        "nan_policy": "preserve; fused is NaN if any parent is NaN",
        "n_days": int(fused.shape[0]),
        "n_codes": int(fused.shape[1]),
        "date_start": str(fused.index.min()),
        "date_end": str(fused.index.max()),
        "n_nan": n_nan,
        "nan_rate": float(n_nan / n_cells) if n_cells else None,
        "pred": str(out_path),
    }
    meta_path = out_dir / "fuse_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[save] {out_path}  days={fused.shape[0]} codes={fused.shape[1]} "
        f"nan={n_nan}/{n_cells}"
    )
    print(f"[save] {meta_path}")
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Equal-weight fuse two or more model score panels"
    )
    p.add_argument(
        "--models",
        nargs="+",
        metavar="MODEL",
        required=True,
        help="base model names under mresearch/model/ (at least two)",
    )
    p.add_argument(
        "--name",
        required=True,
        help="fused model name; writes mresearch/model/{name}/{name}.pkl",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing fused pkl",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if len(args.models) < 2:
        raise SystemExit("--models needs at least two names")
    run(
        args.models[0],
        args.models[1],
        args.name,
        extra=args.models[2:],
        force=args.force,
    )


if __name__ == "__main__":
    main()
