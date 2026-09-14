"""
两个已训模型的打分做截面 z-score 后等权融合。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/fuse.py \\
    --models ResNet_314 XGB_314 --name ResXGB_314

输入:
  mresearch/model/{base}/{base}.pkl   # 预测打分 (date × code)

输出:
  mresearch/model/{name}/{name}.pkl   # 融合打分，格式与基础模型相同
  mresearch/model/{name}/fuse_meta.json

规则（与现有 ResXGB_240 一致）:
  每个交易日对两套分数分别做截面 z-score（skipna，std ddof=1），再 0.5/0.5。
  任一侧为 NaN 则融合为 NaN。标准差为 0 的截面，有值处置 0。
  日期取两套交集；股票取并集。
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


def fuse_scores(score_a: pd.DataFrame, score_b: pd.DataFrame) -> pd.DataFrame:
    dates = score_a.index.intersection(score_b.index)
    if dates.empty:
        raise ValueError("two score panels have no overlapping dates")
    dates = dates.sort_values()
    extra = [c for c in score_b.columns if c not in score_a.columns]
    codes = list(score_a.columns) + extra
    a = score_a.reindex(index=dates, columns=codes)
    b = score_b.reindex(index=dates, columns=codes)
    fused = (zscore_cross_section(a) + zscore_cross_section(b)) * 0.5
    return fused


def run(
    model_a: str,
    model_b: str,
    name: str,
    *,
    force: bool = False,
) -> Path:
    if model_a == model_b:
        raise ValueError("two base models must be different")
    if name in {model_a, model_b}:
        raise ValueError(f"--name {name!r} collides with a base model; pick a new name")

    out_dir = MODEL_ROOT / name
    out_path = out_dir / f"{name}.pkl"
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} already exists; pass --force to overwrite")

    scores_a, path_a = load_scores(model_a)
    scores_b, path_b = load_scores(model_b)
    print(f"[load] {model_a}: {path_a}  {scores_a.shape}")
    print(f"[load] {model_b}: {path_b}  {scores_b.shape}")

    fused = fuse_scores(scores_a, scores_b)
    out_dir.mkdir(parents=True, exist_ok=True)
    fused.to_pickle(out_path)

    n_nan = int(fused.isna().sum().sum())
    n_cells = int(fused.size)
    meta = {
        "model": name,
        "parents": [model_a, model_b],
        "parent_paths": [str(path_a), str(path_b)],
        "method": "daily cross-section z-score (pandas std ddof=1), equal weight 0.5/0.5",
        "nan_policy": "preserve; fused is NaN if either side is NaN",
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
    p = argparse.ArgumentParser(description="Equal-weight fuse two model score panels")
    p.add_argument(
        "--models",
        nargs=2,
        metavar=("MODEL_A", "MODEL_B"),
        required=True,
        help="two base model names under mresearch/model/",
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
    run(args.models[0], args.models[1], args.name, force=args.force)


if __name__ == "__main__":
    main()
