"""
按打分名次分段的收益归因与风格暴露（样本内 2024–2025）。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/attribution/segments.py --model ResXGB_328_22

依赖: styles.py 缓存。
分段: 每日选股池（有打分、有 y、can_buy）内按原始打分排名，各段等权，基准为池等权。

输出 mresearch/results/{model}/attribution/segments/:
  summary.csv           各段收益 / 归因 / 暴露 / 换手
  segments_expo.png     各段主动风格暴露
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import attribute as at  # noqa: E402
import neutral as nt  # noqa: E402

bt, st = at.bt, at.st

SEGMENTS = [(0, 10), (10, 50), (50, 100), (100, 300)]


def run(model: str) -> Path:
    out_dir = bt.RESULT_ROOT / model / "attribution" / "segments"
    out_dir.mkdir(parents=True, exist_ok=True)
    scores, label, can_buy = at.load_inputs(model)
    expo, fret = at.load_cache()

    rows = []
    for lo, hi in SEGMENTS:
        daily, _, _, _ = at.attribute_top(hi, scores, label, can_buy, expo, fret, start=lo)
        rows.append({"segment": f"{lo + 1}-{hi}", **nt.metrics(daily)})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False, float_format="%.6g")

    xs = summary.set_index("segment")[[f"x_{k}" for k in at.FACTORS]]
    xs.columns = at.FACTORS
    fig, ax = plt.subplots(figsize=(11, 4.5))
    xs.T.plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title("Mean active style exposure by score-rank segment")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "segments_expo.png", dpi=130)
    plt.close(fig)

    pd.set_option("display.width", 250)
    cols = [
        "segment", "ann_ret", "excess_cum", "excess_ir", "excess_maxdd", "q_pos", "specific_cum", "specific_t",
        "style_cum", "industry_cum", "style_var_share", "x_SIZE", "x_BETA", "x_MOM", "x_REV", "x_VOL",
        "x_LIQ", "x_BTOP", "mean_abs_style_x", "overlap",
    ]
    print(summary[cols].round(3).to_string(index=False))
    print(f"[save] → {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Attribution by score-rank segment (in-sample)")
    p.add_argument("--model", default="ResXGB_328_22")
    run(p.parse_args().model)


if __name__ == "__main__":
    main()
