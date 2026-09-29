"""
对已有模型的每日打分做行业、市值、beta 中性化。不改输入因子，不重训。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/neutralize.py --model ResXGB_328_22

  # 覆盖已有结果，或指定输出名
  ... neutralize.py --model ResXGB_328_22 --name ResXGB_328_22_neu --force

依赖:
  先跑 mresearch/attribution/styles.py，生成 mresearch/cache/style/ 暴露缓存。

每个交易日，在「有打分、有 label_2、can_buy>0」的股票上，对打分做等权 OLS:

  score = 行业哑变量 + SIZE + BETA + 残差

行业哑变量是申万一级归属（0/1），不是行业涨幅；一组哑变量已经包含截距。
SIZE 是 ln(总市值)，BETA 是个股对市场的 252 日回归斜率；两者都是执行日前一日的截面 z-score。
动量、反转、波动、换手、估值不进回归。
残差再做截面 z-score（与 fuse.py 相同，std ddof=1），写成新的打分宽表。
这一步不改变当日排序。池外股票为 NaN。

输出:
  mresearch/model/{name}/{name}.pkl
  mresearch/model/{name}/neutralize_meta.json
默认 name = {model}_neu。可用 backtest.py --model {name} 直接回测。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
_ATTR = _HERE / "attribution"
for p in (str(_HERE), str(_ATTR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import attribute as at  # noqa: E402
import fuse  # noqa: E402
import neutral as nt  # noqa: E402
import styles as st  # noqa: E402

# 只剥市值、beta、行业。动量 / 反转 / 波动 / 换手 / 估值不剥。
FACTORS = ["SIZE", "BETA"]


def default_name(model: str) -> str:
    return f"{model}_neu"


def run(model: str, name: str, *, force: bool = False) -> Path:
    if name == model:
        raise ValueError(f"--name {name!r} 与输入模型同名，请换一个输出名")
    cache = st.cache_paths()
    if not cache["exposure"].exists():
        raise FileNotFoundError(
            f"缺少风格暴露缓存 {cache['exposure']}；先跑 mresearch/attribution/styles.py"
        )

    out_dir = fuse.MODEL_ROOT / name
    out_path = out_dir / f"{name}.pkl"
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} 已存在；加 --force 覆盖")

    scores, label, can_buy = at.load_inputs(model)
    expo, _ = at.load_cache()
    missing = [d for d in scores.index.astype(str) if d not in expo]
    if missing:
        raise RuntimeError(
            f"暴露缓存缺 {len(missing)} 个打分日，例如 {missing[:3]}；"
            "缓存窗口要盖住模型打分日期"
        )

    spec = {"styles": FACTORS, "industry": True}
    resid = nt.neutralize_scores(scores, label, can_buy, expo, spec)
    out = fuse.zscore_cross_section(resid)

    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_pickle(out_path)

    check = _exposure_corr(out, label, can_buy, expo)
    n_nan = int(out.isna().sum().sum())
    n_cells = int(out.size)
    meta = {
        "model": name,
        "source_model": model,
        "source_pred": str(at.bt.resolve_pred_path(model)),
        "method": (
            "daily equal-weight OLS residual of score on "
            "Shenwan-L1 industry dummies + SIZE + BETA; "
            "then cross-section z-score (pandas std ddof=1)"
        ),
        "universe": "finite score, finite label_2, can_buy>0; others stay NaN",
        "industry": "申万一级归属哑变量（0/1），不是行业涨幅",
        "size": "SIZE = ln(总市值) 的截面 z-score，执行日只用上一交易日收盘",
        "beta": "BETA = 252 日个股收益对申万一级市值加权市场收益的斜率，截面 z-score",
        "factors": FACTORS,
        "exposure_cache": str(cache["exposure"]),
        "mean_abs_corr_with_factors": check,
        "n_days": int(out.shape[0]),
        "n_codes": int(out.shape[1]),
        "date_start": str(out.index.min()),
        "date_end": str(out.index.max()),
        "n_nan": n_nan,
        "nan_rate": float(n_nan / n_cells) if n_cells else None,
        "pred": str(out_path),
    }
    meta_path = out_dir / "neutralize_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[save] {out_path}  days={out.shape[0]} codes={out.shape[1]} "
        f"nan={n_nan}/{n_cells}"
    )
    print("[check] mean |corr(residual, factor)|:", {k: round(v, 4) for k, v in check.items()})
    print(f"[save] {meta_path}")
    return out_path


def _exposure_corr(scores, label, can_buy, expo) -> dict:
    """中性化后，残差与市值、beta 的截面相关应接近 0。"""
    acc = {k: [] for k in FACTORS}
    for date in scores.index.astype(str):
        df = nt.pool_frame(date, scores, label, can_buy)
        if len(df) < 30 or date not in expo:
            continue
        x = expo[date].reindex(df.index)
        s = df["score"]
        for k in acc:
            v = x[k] if k in x.columns else x.get(k)
            if v is None:
                continue
            c = s.corr(v.astype(float))
            if np.isfinite(c):
                acc[k].append(abs(c))
    return {k: float(np.mean(v)) if v else float("nan") for k, v in acc.items()}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="行业 + 市值 + beta 中性化，写成新的模型打分")
    p.add_argument("--model", required=True, help="mresearch/model 下的模型目录名")
    p.add_argument(
        "--name",
        default=None,
        help="输出模型名，默认 {model}_neu；写入 mresearch/model/{name}/{name}.pkl",
    )
    p.add_argument("--force", action="store_true", help="覆盖已有输出")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run(args.model, args.name or default_name(args.model), force=args.force)


if __name__ == "__main__":
    main()
