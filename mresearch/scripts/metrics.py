"""验证指标与简易回测。"""
from __future__ import annotations

from typing import Tuple

import math
import numpy as np
import pandas as pd


def valid_criterion(
    pred_y: pd.Series,
    real_y: pd.Series,
    top_pct: float = 0.10,
    ic_weight: float = 1.0,
    top_weight: float = 10.0,
    criterion: str = "ic_top",
) -> Tuple[float, float, float]:
    """验证早停分数。

    ``ic_top``：Pearson IC + 等权 top_pct 收益。
    ``rank_ic``：只使用 Spearman Rank IC，不把 top 收益计入分数。
    返回 (score, ic, top_return)。后两项始终算出，供日志对照。
    """
    df = pd.concat(
        [pred_y.rename("pred_y"), real_y.rename("real_y")],
        axis=1,
    ).dropna()
    if len(df) < 10:
        return -1.0, 0.0, 0.0
    ic = float(df["pred_y"].corr(df["real_y"]))
    if np.isnan(ic):
        ic = 0.0
    n_top = max(1, int(len(df) * top_pct))
    top = df.sort_values("pred_y", ascending=False).head(n_top)
    top_ret = float(top["real_y"].mean())
    if np.isnan(top_ret):
        top_ret = 0.0
    if criterion == "rank_ic":
        rank_ic = float(df["pred_y"].rank().corr(df["real_y"].rank()))
        if np.isnan(rank_ic):
            rank_ic = 0.0
        return rank_ic, ic, top_ret
    if criterion != "ic_top":
        raise ValueError(f"unknown early-stop criterion: {criterion}")
    score = ic_weight * ic + top_weight * top_ret
    return score, ic, top_ret


def daily_ic_and_group(
    pred: pd.Series,
    real: pd.Series,
    n_groups: int = 100,
) -> Tuple[float, pd.Series]:
    yy = pd.concat([real.rename("Y"), pred.rename("pred_y")], axis=1).dropna()
    if len(yy) < 10:
        return float("nan"), pd.Series(dtype=float)
    ic = float(yy["Y"].corr(yy["pred_y"]))
    yy["g"] = (n_groups * yy["pred_y"].rank(pct=True) - 1e-12).astype(int).clip(0, n_groups - 1)
    gr = yy.groupby("g")["Y"].mean()
    return ic, gr


def equal_weight_backtest(
    predicted_ret: pd.DataFrame,
    label_panel: pd.DataFrame,
    test_start: str = "20240101",
    test_end: str = "20251231",
    top_pct: float = 0.10,
) -> pd.DataFrame:
    """等权 top_pct 组合，相对 label 收益（无容量约束）。"""
    factor = predicted_ret.dropna(how="all").copy()
    excess = label_panel.replace([np.inf, -np.inf], np.nan).copy()
    excess.index = excess.index.map(lambda x: str(x).replace("-", "")[:8])
    dates = sorted(set(factor.index.astype(str)) & set(excess.index.astype(str)))
    dates = [d for d in dates if test_start <= d <= test_end]

    rows = []
    for date in dates:
        td = pd.concat(
            [
                factor.loc[date].rename("score"),
                excess.loc[date].rename("ret"),
            ],
            axis=1,
        ).dropna()
        if td.empty:
            continue
        n_top = max(1, int(len(td) * top_pct))
        top = td.sort_values("score", ascending=False).head(n_top)
        rows.append(
            {
                "date": date,
                "daily_return": float(top["ret"].mean()),
                "stk_num": len(top),
                "ic": float(td["score"].corr(td["ret"])),
            }
        )
    result = pd.DataFrame(rows).set_index("date")
    if result.empty:
        return result
    result["Net_Value"] = result["daily_return"].cumsum() + 1.0
    result["Max_NV"] = result["Net_Value"].cummax()
    annual_ret = result["daily_return"].mean() * 250
    annual_vol = result["daily_return"].std() * math.sqrt(250)
    max_dd = float((result["Max_NV"] - result["Net_Value"]).max())
    sharpe = (annual_ret - 0.04) / annual_vol if annual_vol > 0 else float("nan")
    print(f"等权 top{int(top_pct*100)}% | days={len(result)}")
    print(f"超额年化: {annual_ret:.4f}")
    print(f"最大回撤: {max_dd:.4f}")
    print(f"夏普(rf=4%): {sharpe:.4f}")
    print(f"日均IC: {result['ic'].mean():.4f}")
    return result
