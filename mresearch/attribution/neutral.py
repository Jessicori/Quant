"""
打分风格中性化 A/B（样本内 2024–2025）：中性化后重跑 top-N，并做同口径归因。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/attribution/neutral.py --model ResXGB_328_22

依赖: styles.py 缓存。

中性化: 每日在选股池（有打分、有 y、can_buy）内，打分对所选暴露做等权 OLS，
        取残差作为新打分再排序；无参数。变体:
  RAW  不中性
  IND  行业
  SBI  SIZE + BETA + 行业
  ALL  7 风格 + 创业板 + 行业

输出 mresearch/results/{model}/attribution/neutral/:
  summary.csv            各变体 × top-N 的收益 / 归因 / 暴露 / 换手 / IC
  quarterly_excess.csv   分季度超额
  neutral_cum.png        累计超额与累计特有 alpha
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import attribute as at  # noqa: E402

bt, st = at.bt, at.st

VARIANTS: Dict[str, dict] = {
    "RAW": {"styles": [], "industry": False},
    "IND": {"styles": [], "industry": True},
    "SBI": {"styles": ["SIZE", "BETA"], "industry": True},
    "ALL": {"styles": st.STYLES + ["board"], "industry": True},
}


def pool_frame(date: str, scores, label, can_buy) -> pd.DataFrame:
    df = pd.concat(
        [scores.loc[date].rename("score"), label.loc[date].rename("ret"), can_buy.loc[date].rename("can_buy")],
        axis=1,
    ).dropna(subset=["score", "ret"])
    return df[bt.can_buy_eligible(df["can_buy"])]


def neutralize_scores(scores, label, can_buy, expo, spec: dict) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    for date in scores.index.astype(str):
        if date not in expo:
            continue
        df = pool_frame(date, scores, label, can_buy)
        if df.empty:
            continue
        X = expo[date].reindex(df.index)
        cols: List[np.ndarray] = []
        if spec["industry"]:
            ind = X["ind"].fillna("NA").to_numpy()
            cols += [(ind == c).astype(float) for c in np.unique(ind)]
        else:
            cols.append(np.ones(len(df)))
        for k in spec["styles"]:
            cols.append(X[k].fillna(0.0).to_numpy(dtype=float))
        A = np.column_stack(cols)
        s = df["score"].to_numpy(dtype=float)
        coef, *_ = np.linalg.lstsq(A, s, rcond=None)
        out.loc[date, df.index] = s - A @ coef
    return out


def mean_ic(scores, label, can_buy) -> float:
    ics = []
    for date in scores.index.astype(str):
        df = pool_frame(date, scores, label, can_buy)
        if len(df) > 2:
            ics.append(df["score"].corr(df["ret"]))
    return float(np.nanmean(ics))


def metrics(daily: pd.DataFrame) -> dict:
    ex = daily["excess"]
    cum = ex.cumsum()
    q = ex.groupby(at.quarter_of(daily.index)).sum()
    ann = daily["r_p"].mean() * 250
    vol = daily["r_p"].std(ddof=0) * np.sqrt(250)
    var = ex.var()
    return {
        "ann_ret": ann,
        "sharpe_rf4pct": (ann - 0.04) / vol if vol > 0 else np.nan,
        "excess_cum": ex.sum(),
        "excess_ann": ex.mean() * 250,
        "excess_t": at.nw_t(ex),
        "excess_ir": ex.mean() / ex.std() * np.sqrt(250),
        "excess_maxdd": float((cum.cummax() - cum).max()),
        "q_pos": int((q > 0).sum()),
        "q_min": float(q.min()),
        "specific_cum": daily["specific"].sum(),
        "specific_t": at.nw_t(daily["specific"]),
        "style_cum": daily["style"].sum(),
        "industry_cum": daily["industry"].sum(),
        "board_cum": daily["board"].sum(),
        "style_var_share": daily["style"].cov(ex) / var,
        "specific_var_share": daily["specific"].cov(ex) / var,
        **{f"x_{k}": daily[f"x_{k}"].mean() for k in at.FACTORS},
        "mean_abs_style_x": daily[[f"x_{k}" for k in st.STYLES]].abs().mean(axis=1).mean(),
        "overlap": daily["overlap"].mean(),
    }


def run(model: str) -> Path:
    out_dir = bt.RESULT_ROOT / model / "attribution" / "neutral"
    out_dir.mkdir(parents=True, exist_ok=True)
    scores, label, can_buy = at.load_inputs(model)
    expo, fret = at.load_cache()

    rows, q_rows = [], []
    dailies: Dict[str, pd.DataFrame] = {}
    for name, spec in VARIANTS.items():
        sc = scores if name == "RAW" else neutralize_scores(scores, label, can_buy, expo, spec)
        ic = mean_ic(sc, label, can_buy)
        for n in at.TOPS:
            daily, _, _, _ = at.attribute_top(n, sc, label, can_buy, expo, fret)
            dailies[f"{name}_top{n}"] = daily
            rows.append({"variant": name, "top_n": n, "mean_ic": ic, **metrics(daily)})
            q = daily["excess"].groupby(at.quarter_of(daily.index)).sum()
            q_rows.append({"variant": name, "top_n": n, **q.to_dict()})
        print(f"[{name}] done IC={ic:.4f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(q_rows).to_csv(out_dir / "quarterly_excess.csv", index=False, float_format="%.5f")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for j, n in enumerate(at.TOPS):
        for name in VARIANTS:
            d = dailies[f"{name}_top{n}"]
            x = pd.to_datetime(d.index)
            axes[0, j].plot(x, d["excess"].cumsum(), label=name, lw=1.2)
            axes[1, j].plot(x, d["specific"].cumsum(), label=name, lw=1.2)
        axes[0, j].set_title(f"top{n}: cumulative excess (cumsum)")
        axes[1, j].set_title(f"top{n}: cumulative specific alpha (cumsum)")
        for ax in axes[:, j]:
            ax.axhline(0, color="k", lw=0.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "neutral_cum.png", dpi=130)
    plt.close(fig)

    pd.set_option("display.width", 250)
    cols = [
        "variant", "top_n", "mean_ic", "ann_ret", "sharpe_rf4pct", "excess_cum", "excess_ir", "excess_maxdd",
        "q_pos", "q_min", "specific_cum", "style_cum", "industry_cum", "style_var_share",
        "x_SIZE", "x_BETA", "x_VOL", "x_LIQ", "mean_abs_style_x", "overlap",
    ]
    print(summary[cols].round(3).to_string(index=False))
    print(pd.DataFrame(q_rows).round(3).to_string(index=False))
    print(f"[save] → {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Score style-neutralization A/B (in-sample)")
    p.add_argument("--model", default="ResXGB_328_22")
    run(p.parse_args().model)


if __name__ == "__main__":
    main()
