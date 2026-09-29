"""
top-N 等权选股组合（与 backtest.py 同口径）的风格暴露与收益归因（样本内 2024–2025）。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/attribution/attribute.py --model ResXGB_328_22

依赖: 先跑 styles.py 生成 mresearch/cache/style/ 缓存。

组合: 每日在「有打分、有 y、can_buy」池中按分数取前 N 等权（backtest_one 同逻辑）。
基准: 同一池等权。
分解: r_p − r_b = Σ_k Δx_k f_k + Σ_j Δw_j f_j + Δb f_BOARD + (ε̄_p − ε̄_b)
      Δ = 组合 − 基准；各项之和与超额严格相等。

输出 mresearch/results/{model}/attribution/:
  decomp_daily_top{N}.csv      每日收益分解 + 主动风格暴露
  industry_daily_top{N}.csv    每日主动行业权重
  decomp_summary.csv           各项累计 / 年化 / 占超额比 / Newey-West t
  decomp_quarterly.csv         分季度各项累计
  exposure_summary.csv         主动风格暴露均值 / 标准差 / 为正天数占比
  exposure_quarterly.csv       分季度主动风格暴露均值
  industry_summary.csv         行业平均主动权重与累计贡献
  factor_returns_cum.png / decomp_cum.png / style_contrib.png
  exposure_ts.png / industry_active.png
  check.json                   与 daily_*.pkl 的复刻误差、分解闭合误差
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_HERE = Path(__file__).resolve().parent
MRESEARCH = _HERE.parent
for p in (str(MRESEARCH), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import backtest as bt  # noqa: E402
import styles as st  # noqa: E402
from scripts.fea_io import read_fea  # noqa: E402

FACTORS = st.STYLES + ["BOARD"]
COMPONENTS = ["style", "industry", "board", "specific"]
TOPS = [10, 50]
NW_LAG = 5

IND_EN = {
    "801010": "Agriculture", "801030": "BasicChem", "801040": "Steel",
    "801050": "NonferrousMetal", "801080": "Electronics", "801110": "HomeAppliance",
    "801120": "FoodBeverage", "801130": "TextileApparel", "801140": "LightMfg",
    "801150": "Pharma", "801160": "Utilities", "801170": "Transport",
    "801180": "RealEstate", "801200": "Retail", "801210": "SocialService",
    "801230": "Conglomerate", "801710": "BuildingMat", "801720": "Construction",
    "801730": "PowerEquip", "801740": "Defense", "801750": "Computer",
    "801760": "Media", "801770": "Telecom", "801780": "Bank",
    "801790": "NonbankFin", "801880": "Auto", "801890": "Machinery",
    "801950": "Coal", "801960": "Petrochem", "801970": "Environment",
    "801980": "Beauty", "NA": "NA",
}


def ind_names_cn() -> Dict[str, str]:
    base = pd.read_parquet(st.RAW / "industry" / "fea" / "base" / "industry_base_l1.parquet")
    out = {c.split(".")[0]: n for c, n in zip(base["INDEX_CODE"], base["LEVEL1_NAME"])}
    out["NA"] = "无行业"
    return out


def nw_t(x: pd.Series, lag: int = NW_LAG) -> float:
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < lag + 2:
        return float("nan")
    e = v - v.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(v.mean() / np.sqrt(s / n)) if s > 0 else float("nan")


def load_inputs(model: str):
    scores = bt.load_scores(model)
    label = bt.load_label_panel()
    codes = sorted(set(scores.columns.astype(str)) & set(label.columns.astype(str)))
    scores = scores.reindex(columns=codes)
    label = label.reindex(columns=codes)
    mask_long = bt.overlay_has_label(bt.build_tradable_mask(label), label)
    mask_long = mask_long[(mask_long["date"] >= bt.TEST_START) & (mask_long["date"] <= bt.TEST_END)]
    can_buy = bt.mask_to_panel(mask_long).reindex(index=label.index, columns=codes).fillna(False)
    return scores, label, can_buy


def load_cache():
    paths = st.cache_paths()
    expo = read_fea(paths["exposure"])
    spec = read_fea(paths["specific"])
    fret = read_fea(paths["factor_ret"]).set_index("date")
    expo = expo.merge(spec[["date", "code", "eps"]], on=["date", "code"], how="left")
    by_date = {d: g.set_index("code") for d, g in expo.groupby("date")}
    return by_date, fret


def attribute_top(
    top_n: int,
    scores: pd.DataFrame,
    label: pd.DataFrame,
    can_buy: pd.DataFrame,
    expo: Dict[str, pd.DataFrame],
    fret: pd.DataFrame,
    start: int = 0,
):
    """按分数名次取 [start, top_n) 等权；start=0 与 backtest_one 的 head(top_n) 相同。"""
    dates = sorted(
        set(scores.index.astype(str)) & set(label.index.astype(str)) & set(can_buy.index.astype(str))
    )
    rows, ind_rows, ind_contrib_rows = [], [], []
    n_missing = 0
    prev_pick: set = set()
    for date in dates:
        df = pd.concat(
            [scores.loc[date].rename("score"), label.loc[date].rename("ret"), can_buy.loc[date].rename("can_buy")],
            axis=1,
        ).dropna(subset=["score", "ret"])
        df = df[bt.can_buy_eligible(df["can_buy"])]
        if df.empty:
            continue
        pick = df.sort_values("score", ascending=False).iloc[start:top_n]
        if pick.empty:
            continue
        overlap = len(prev_pick & set(pick.index)) / len(pick) if prev_pick else np.nan
        prev_pick = set(pick.index)

        ex = expo[date]
        miss = df.index.difference(ex.index)
        n_missing += len(miss)
        X = ex.reindex(df.index)
        X[st.STYLES] = X[st.STYLES].fillna(0.0)
        X["BOARD"] = X["board"].fillna(0.0)
        X["ind"] = X["ind"].fillna("NA")
        X["eps"] = X["eps"].fillna(df["ret"])
        Xp = X.loc[pick.index]

        f = fret.loc[date]
        r_p = float(pick["ret"].mean())
        r_b = float(df["ret"].mean())
        dx = Xp[FACTORS].mean() - X[FACTORS].mean()
        contrib = dx * f[FACTORS]

        w_p = Xp["ind"].value_counts(normalize=True)
        w_b = X["ind"].value_counts(normalize=True)
        dw = w_p.reindex(w_b.index.union(w_p.index), fill_value=0.0) - w_b.reindex(
            w_b.index.union(w_p.index), fill_value=0.0
        )
        f_ind = pd.Series({c: float(f.get(f"IND_{c}", 0.0)) for c in dw.index})
        ind_c = dw * f_ind

        specific = float(Xp["eps"].mean() - X["eps"].mean())
        row = {
            "date": date,
            "r_p": r_p,
            "r_b": r_b,
            "excess": r_p - r_b,
            "style": float(contrib[st.STYLES].sum()),
            "industry": float(ind_c.sum()),
            "board": float(contrib["BOARD"]),
            "specific": specific,
            "overlap": overlap,
        }
        row.update({f"c_{k}": float(contrib[k]) for k in st.STYLES})
        row.update({f"x_{k}": float(dx[k]) for k in FACTORS})
        rows.append(row)
        ind_rows.append({"date": date, **dw.to_dict()})
        ind_contrib_rows.append({"date": date, **ind_c.to_dict()})

    daily = pd.DataFrame(rows).set_index("date")
    daily["closure_err"] = daily["excess"] - daily[COMPONENTS].sum(axis=1)
    ind_w = pd.DataFrame(ind_rows).set_index("date").fillna(0.0)
    ind_c = pd.DataFrame(ind_contrib_rows).set_index("date").fillna(0.0)
    return daily, ind_w, ind_c, n_missing


def quarter_of(idx: pd.Index) -> List[str]:
    dt = pd.to_datetime(idx)
    return [f"{d.year}Q{d.quarter}" for d in dt]


def summarize(daily: pd.DataFrame, tag: str) -> pd.DataFrame:
    items = ["excess"] + COMPONENTS + [f"c_{k}" for k in st.STYLES]
    total_excess = daily["excess"].sum()
    out = []
    for k in items:
        s = daily[k]
        out.append(
            {
                "portfolio": tag,
                "item": k.replace("c_", "style:"),
                "cum": float(s.sum()),
                "ann": float(s.mean() * 250),
                "share_of_excess": float(s.sum() / total_excess) if total_excess else np.nan,
                "t_nw": nw_t(s),
            }
        )
    return pd.DataFrame(out)


def plot_factor_cum(fret: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    x = pd.to_datetime(fret.index)
    for k in FACTORS:
        ax.plot(x, fret[k].cumsum(), label=k, lw=1.2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title("Cumulative factor returns (cumsum of daily WLS coef, SZ universe, label_2)")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_decomp(dailies: Dict[str, pd.DataFrame], path: Path, model: str) -> None:
    fig, axes = plt.subplots(len(dailies), 1, figsize=(12, 4.2 * len(dailies)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (tag, d) in zip(axes, dailies.items()):
        x = pd.to_datetime(d.index)
        for k, c in zip(["excess"] + COMPONENTS, ["k", "tab:red", "tab:blue", "tab:orange", "tab:green"]):
            ax.plot(x, d[k].cumsum(), label=k, color=c, lw=1.8 if k == "excess" else 1.2)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{model} {tag}: cumulative excess vs equal-weight tradable pool (cumsum)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_style_contrib(summary: pd.DataFrame, path: Path) -> None:
    items = ["style:" + k for k in st.STYLES] + ["industry", "board", "specific"]
    s = summary[summary["item"].isin(items)].pivot(index="item", columns="portfolio", values="ann").reindex(items)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    s.plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title("Annualized contribution to excess return (mean daily × 250)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_exposure(dailies: Dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True)
    for ax, k in zip(axes.ravel(), FACTORS):
        for tag, d in dailies.items():
            x = pd.to_datetime(d.index)
            ax.plot(x, d[f"x_{k}"].rolling(20, min_periods=5).mean(), label=tag, lw=1.2)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"active {k} exposure (20d mean)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_industry(ind_sum: pd.DataFrame, path: Path) -> None:
    s = ind_sum.pivot(index="ind", columns="portfolio", values="mean_active_w")
    s = s.loc[s.abs().max(axis=1).sort_values(ascending=False).index[:15]]
    s.index = [IND_EN.get(i, i) for i in s.index]
    fig, ax = plt.subplots(figsize=(10, 6))
    s.iloc[::-1].plot.barh(ax=ax)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_title("Mean active industry weight (top 15 by |weight|)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(model: str) -> Path:
    out_dir = bt.RESULT_ROOT / model / "attribution"
    out_dir.mkdir(parents=True, exist_ok=True)
    scores, label, can_buy = load_inputs(model)
    expo, fret = load_cache()
    cn = ind_names_cn()
    tag_of = {spec["top_n"]: tag for tag, spec in bt.CAPITAL_SPECS.items()}

    dailies: Dict[str, pd.DataFrame] = {}
    summaries, q_frames, x_q_frames, x_sum, ind_sums = [], [], [], [], []
    check = {}
    for n in TOPS:
        tag = f"top{n}"
        daily, ind_w, ind_c, n_missing = attribute_top(n, scores, label, can_buy, expo, fret)
        dailies[tag] = daily
        daily.to_csv(out_dir / f"decomp_daily_{tag}.csv", float_format="%.8g")
        ind_w.rename(columns=lambda c: f"{c}_{cn.get(c, c)}").to_csv(
            out_dir / f"industry_daily_{tag}.csv", float_format="%.6g"
        )

        ref_path = bt.RESULT_ROOT / model / f"daily_{tag_of.get(n, '')}.pkl"
        rep_err = None
        if ref_path.exists():
            ref = pd.read_pickle(ref_path)["daily_return"]
            ref.index = ref.index.astype(str)
            j = daily.index.intersection(ref.index)
            rep_err = float((daily.loc[j, "r_p"] - ref.loc[j]).abs().max())
            check[tag] = {"ref": str(ref_path), "n_ref": int(len(ref)), "n_days": int(len(daily))}
        check.setdefault(tag, {})
        check[tag].update(
            {
                "replication_max_abs_err": rep_err,
                "closure_max_abs_err": float(daily["closure_err"].abs().max()),
                "pool_codes_missing_exposure": int(n_missing),
            }
        )

        summaries.append(summarize(daily, tag))

        q = daily[["excess"] + COMPONENTS + [f"c_{k}" for k in st.STYLES]].groupby(quarter_of(daily.index)).sum()
        q.insert(0, "portfolio", tag)
        q_frames.append(q.rename_axis("quarter").reset_index())

        xq = daily[[f"x_{k}" for k in FACTORS]].groupby(quarter_of(daily.index)).mean()
        xq.insert(0, "portfolio", tag)
        x_q_frames.append(xq.rename_axis("quarter").reset_index())

        for k in FACTORS:
            s = daily[f"x_{k}"]
            x_sum.append(
                {"portfolio": tag, "factor": k, "mean": s.mean(), "std": s.std(), "pos_rate": float((s > 0).mean()), "t_nw": nw_t(s)}
            )

        ind_sum = pd.DataFrame(
            {
                "portfolio": tag,
                "ind": ind_w.columns,
                "name": [cn.get(c, c) for c in ind_w.columns],
                "mean_active_w": ind_w.mean().to_numpy(),
                "cum_contrib": ind_c.reindex(columns=ind_w.columns, fill_value=0.0).sum().to_numpy(),
            }
        ).sort_values("mean_active_w", ascending=False)
        ind_sums.append(ind_sum)

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out_dir / "decomp_summary.csv", index=False, float_format="%.6g")
    pd.concat(q_frames, ignore_index=True).to_csv(out_dir / "decomp_quarterly.csv", index=False, float_format="%.6g")
    pd.concat(x_q_frames, ignore_index=True).to_csv(out_dir / "exposure_quarterly.csv", index=False, float_format="%.4f")
    pd.DataFrame(x_sum).to_csv(out_dir / "exposure_summary.csv", index=False, float_format="%.4f")
    ind_all = pd.concat(ind_sums, ignore_index=True)
    ind_all.to_csv(out_dir / "industry_summary.csv", index=False, float_format="%.5f")

    plot_factor_cum(fret, out_dir / "factor_returns_cum.png")
    plot_decomp(dailies, out_dir / "decomp_cum.png", model)
    plot_style_contrib(summary, out_dir / "style_contrib.png")
    plot_exposure(dailies, out_dir / "exposure_ts.png")
    plot_industry(ind_all, out_dir / "industry_active.png")
    (out_dir / "check.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("[check]", json.dumps(check, ensure_ascii=False))
    print(summary.round(4).to_string(index=False))
    print(pd.DataFrame(x_sum).round(3).to_string(index=False))
    print(pd.concat(q_frames, ignore_index=True).round(4).to_string(index=False))
    for s in ind_sums:
        print(s.head(6).round(4).to_string(index=False))
        print(s.tail(4).round(4).to_string(index=False))
    print(f"[save] → {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Style exposure & return attribution for top-N portfolios")
    p.add_argument("--model", default="ResXGB_328_22")
    args = p.parse_args()
    run(args.model)


if __name__ == "__main__":
    main()
