"""
样本内风格暴露 + 每日截面回归（深市，2024–2025）。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/attribution/styles.py

时间对齐:
  执行日 D 的暴露只用源日 T（D 的上一交易日）收盘及以前的数据。
  回归因变量 label_2(D) = D 13:00 → D+1 13:00。

风格（每日在有 y 的股票上 5×MAD 截尾 → z-score → 缺失填 0）:
  SIZE  ln(f_mkt_cap)
  BETA  252 日个股收益对市场收益的回归斜率（≥120 日）；
        市场 = 申万一级 31 指数按上一日 A_FLOAT_CAP 加权
  MOM   T-272..T-21 对数收益和（252 日，跳过最近 21 日；≥126 日）
  REV   T-20..T 对数收益和（21 日；≥15 日）
  VOL   60 日日收益标准差（≥40 日）
  LIQ   ln(21 日平均换手)，换手 = volume / FLOAT_A_SHARE（≥15 日）
  BTOP  f_bp
  另加申万一级行业哑变量、创业板（300/301）哑变量。

回归:
  y_i = Σ_j I_ij f_j + B_i f_BOARD + Σ_k X_ik f_k + ε_i，权重 √f_mkt_cap
  估计池：有 y、上市满 60 个交易日、有行业；y 按 5×MAD 截尾后估计。
  不设截距（行业哑变量已张成截距）。ε 用原始 y 对全部有 y 的股票计算，
  组合分解因此严格闭合；组合与基准行业权重差之和为 0，行业项与参数化无关。

输出 mresearch/cache/style/:
  exposure_{start}_{end}.fea    date, code, 7 风格, ind, board, cap, in_est
  factor_ret_{start}_{end}.fea  date, 7 风格, BOARD, IND_xxxxxx, r2, n_est, n_univ
  specific_{start}_{end}.fea    date, code, y, eps
  meta.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
MRESEARCH = _HERE.parent
if str(MRESEARCH) not in sys.path:
    sys.path.insert(0, str(MRESEARCH))

import backtest as bt  # noqa: E402
from scripts.fea_io import read_fea, write_fea  # noqa: E402

QUANT_ROOT = Path("/home/wzw/Quant")
RAW = QUANT_ROOT / "data" / "raw_data"
RAW_1D_DIR = RAW / "1d" / "fea"
ADJ_DIR = RAW / "adj_factor" / "fea"
IND_DAILY_DIR = RAW / "industry" / "fea" / "daily"
EQUITY_DIR = RAW / "financial" / "fea" / "equity_structure"
FIN_DIR = QUANT_ROOT / "data" / "fields" / "financial" / "daily_v1" / "daily"
CACHE_DIR = MRESEARCH / "cache" / "style"

START = bt.TEST_START
END = bt.TEST_END
HIST_START = "20200101"
STYLES = ["SIZE", "BETA", "MOM", "REV", "VOL", "LIQ", "BTOP"]
MAD_K = 5.0
MIN_LISTED = 60
CHINEXT_PREFIX = ("sz.300", "sz.301")


def cache_paths(start: str = START, end: str = END) -> Dict[str, Path]:
    tag = f"{start}_{end}"
    return {
        "exposure": CACHE_DIR / f"exposure_{tag}.fea",
        "factor_ret": CACHE_DIR / f"factor_ret_{tag}.fea",
        "specific": CACHE_DIR / f"specific_{tag}.fea",
        "meta": CACHE_DIR / "meta.json",
    }


def trade_days() -> List[str]:
    days = sorted(p.stem.replace("sz_daily_", "") for p in RAW_1D_DIR.glob("sz_daily_*.fea"))
    return [d for d in days if HIST_START <= d <= END]


def load_price_panels(days: List[str]) -> Dict[str, pd.DataFrame]:
    close, volume, adj = {}, {}, {}
    for d in tqdm(days, desc="load 1d+adj"):
        k = read_fea(RAW_1D_DIR / f"sz_daily_{d}.fea")
        idx = k["symbol"].map(bt.to_sz_code)
        close[d] = pd.Series(k["close"].to_numpy(dtype=float), index=idx)
        volume[d] = pd.Series(k["volume"].to_numpy(dtype=float), index=idx)
        a = read_fea(ADJ_DIR / f"sz_daily_{d}.fea")
        adj[d] = pd.Series(
            a["adj_factor_bwd_acc"].to_numpy(dtype=float), index=a["symbol"].map(bt.to_sz_code)
        )
    close = pd.DataFrame(close).T.sort_index()
    volume = pd.DataFrame(volume).T.reindex(index=close.index, columns=close.columns)
    adj = pd.DataFrame(adj).T.reindex(index=close.index, columns=close.columns)
    traded = volume > 0
    adj_close = (close * adj).where(traded)
    ret = adj_close.ffill().pct_change(fill_method=None).where(adj_close.notna())
    return {"ret": ret, "volume": volume.where(traded), "listed": adj_close.notna().cumsum()}


def load_market_ret(days: List[str]) -> pd.Series:
    r, cap = {}, {}
    for d in days:
        x = pd.read_parquet(
            IND_DAILY_DIR / f"{d}.parquet",
            columns=["INDEX_CODE", "CLOSE", "PRE_CLOSE", "A_FLOAT_CAP"],
        ).set_index("INDEX_CODE")
        r[d] = x["CLOSE"] / x["PRE_CLOSE"] - 1.0
        cap[d] = x["A_FLOAT_CAP"].astype(float)
    r = pd.DataFrame(r).T
    cap = pd.DataFrame(cap).T.reindex(index=r.index, columns=r.columns)
    w = cap.shift(1).fillna(cap).where(r.notna())
    return (r * w).sum(axis=1) / w.sum(axis=1)


def load_float_shares(days: List[str], codes: pd.Index) -> pd.DataFrame:
    """截至 T 的最新 FLOAT_A_SHARE（股）；生效日 = max(ANN_DATE, CHANGE_DATE)。"""
    day_arr = np.array(days)
    out = {}
    for p in tqdm(sorted(EQUITY_DIR.glob("*.parquet")), desc="load float shares"):
        code = bt.to_sz_code(p.stem)
        if code not in codes:
            continue
        d = pd.read_parquet(p, columns=["ANN_DATE", "CHANGE_DATE", "FLOAT_A_SHARE"])
        d = d.dropna(subset=["FLOAT_A_SHARE"])
        if d.empty:
            continue
        ann = d["ANN_DATE"].fillna(d["CHANGE_DATE"]).astype(str).str.replace("-", "").str[:8]
        chg = d["CHANGE_DATE"].fillna(d["ANN_DATE"]).astype(str).str.replace("-", "").str[:8]
        eff = np.where(ann > chg, ann, chg)
        s = pd.Series(d["FLOAT_A_SHARE"].to_numpy(dtype=float) * 1e4, index=eff).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        pos = np.searchsorted(s.index.to_numpy(dtype=str), day_arr, side="right") - 1
        vals = np.where(pos >= 0, s.to_numpy()[np.clip(pos, 0, None)], np.nan)
        out[code] = vals
    return pd.DataFrame(out, index=days).reindex(columns=codes)


def compute_descriptors(price: Dict[str, pd.DataFrame], rm: pd.Series, float_sh: pd.DataFrame):
    ret = price["ret"]
    obs = ret.notna()

    rm_b = pd.DataFrame(
        np.where(obs, rm.reindex(ret.index).to_numpy()[:, None], np.nan),
        index=ret.index,
        columns=ret.columns,
    )
    win = 252
    n = obs.rolling(win).sum()
    sx = ret.fillna(0.0).rolling(win).sum()
    sy = rm_b.fillna(0.0).rolling(win).sum()
    sxy = (ret * rm_b).fillna(0.0).rolling(win).sum()
    syy = (rm_b**2).fillna(0.0).rolling(win).sum()
    cov = sxy / n - sx * sy / n**2
    var = syy / n - (sy / n) ** 2
    beta = (cov / var).where(n >= 120)

    logr = np.log1p(ret)
    cum = logr.fillna(0.0).cumsum()
    cnt = obs.cumsum()
    mom = (cum.shift(21) - cum.shift(273)).where((cnt.shift(21) - cnt.shift(273)) >= 126)
    rev = (cum - cum.shift(21)).where((cnt - cnt.shift(21)) >= 15)
    vol = ret.rolling(60, min_periods=40).std()

    turnover = price["volume"] / float_sh.reindex(index=ret.index, columns=ret.columns)
    liq = np.log(turnover.rolling(21, min_periods=15).mean())
    liq = liq.replace([np.inf, -np.inf], np.nan)

    return {"BETA": beta, "MOM": mom, "REV": rev, "VOL": vol, "LIQ": liq}


def load_fin(day: str) -> pd.DataFrame:
    f = read_fea(FIN_DIR / f"{day}.fea")[["code", "f_mkt_cap", "f_bp", "f_ind_code"]]
    f.index = f["code"].map(bt.to_sz_code)
    return f.drop(columns="code")


def standardize(x: pd.Series) -> pd.Series:
    v = x.replace([np.inf, -np.inf], np.nan).astype(float)
    med = v.median()
    mad = (v - med).abs().median()
    if np.isfinite(mad) and mad > 0:
        v = v.clip(med - MAD_K * 1.4826 * mad, med + MAD_K * 1.4826 * mad)
    sd = v.std()
    z = (v - v.mean()) / sd if np.isfinite(sd) and sd > 0 else v * 0.0
    return z.fillna(0.0)


def mad_clip(v: np.ndarray) -> np.ndarray:
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad <= 0:
        return v
    return np.clip(v, med - MAD_K * 1.4826 * mad, med + MAD_K * 1.4826 * mad)


def ind_code_str(x: pd.Series) -> pd.Series:
    num = pd.to_numeric(x, errors="coerce")
    return num.map(lambda v: str(int(v)) if np.isfinite(v) else "NA")


def run() -> None:
    days = trade_days()
    prev = {days[i]: days[i - 1] for i in range(1, len(days))}
    label = bt.load_label_panel(START, END)
    dates = [d for d in label.index.astype(str) if START <= d <= END]
    missing_prev = [d for d in dates if d not in prev]
    if missing_prev:
        raise RuntimeError(f"no previous 1d day for {missing_prev[:5]}")

    price = load_price_panels(days)
    rm = load_market_ret(days)
    codes = price["ret"].columns.union(label.columns)
    price = {k: v.reindex(columns=codes) for k, v in price.items()}
    float_sh = load_float_shares(days, codes)
    desc = compute_descriptors(price, rm, float_sh)

    all_inds = sorted(
        str(int(c.split(".")[0]))
        for c in pd.read_parquet(
            RAW / "industry" / "fea" / "base" / "industry_base_l1.parquet"
        )["INDEX_CODE"]
    )

    expo_parts, spec_parts, fret_rows = [], [], []
    for D in tqdm(dates, desc="expose+regress"):
        T = prev[D]
        y = label.loc[D].dropna()
        codes_d = y.index
        fin = load_fin(T).reindex(codes_d)

        raw = pd.DataFrame(index=codes_d)
        raw["SIZE"] = np.log(fin["f_mkt_cap"].where(fin["f_mkt_cap"] > 0))
        for k in ("BETA", "MOM", "REV", "VOL", "LIQ"):
            raw[k] = desc[k].loc[T].reindex(codes_d)
        raw["BTOP"] = fin["f_bp"]
        Z = raw.apply(standardize)[STYLES]

        ind = ind_code_str(fin["f_ind_code"])
        board = pd.Series(codes_d.str.startswith(CHINEXT_PREFIX).astype(float), index=codes_d)
        cap = fin["f_mkt_cap"].where(fin["f_mkt_cap"] > 0)
        listed = price["listed"].loc[T].reindex(codes_d).fillna(0)
        est = (listed >= MIN_LISTED) & (ind != "NA") & cap.notna()

        ind_cols = sorted(ind[est].unique())
        X_ind = (ind.to_numpy()[:, None] == np.array(ind_cols)[None, :]).astype(float)
        X = np.column_stack([X_ind, board.to_numpy(), Z.to_numpy()])
        names = [f"IND_{c}" for c in ind_cols] + ["BOARD"] + STYLES

        e = est.to_numpy()
        w = np.sqrt(cap.fillna(cap.median()).to_numpy())
        yv = y.to_numpy(dtype=float)
        ye = mad_clip(yv[e])
        sw = np.sqrt(w[e])
        coef, *_ = np.linalg.lstsq(X[e] * sw[:, None], ye * sw, rcond=None)
        fit = X[e] @ coef
        ybar = np.average(ye, weights=w[e])
        r2 = 1.0 - np.sum(w[e] * (ye - fit) ** 2) / np.sum(w[e] * (ye - ybar) ** 2)
        eps = yv - X @ coef

        row = {"date": D, **{f"IND_{c}": 0.0 for c in all_inds}}
        row.update(dict(zip(names, coef)))
        row.update({"r2": r2, "n_est": int(e.sum()), "n_univ": len(codes_d)})
        fret_rows.append(row)

        part = Z.copy()
        part.insert(0, "code", codes_d)
        part.insert(0, "date", D)
        part["ind"] = ind.to_numpy()
        part["board"] = board.to_numpy()
        part["cap"] = cap.to_numpy()
        part["in_est"] = e
        expo_parts.append(part.reset_index(drop=True))
        spec_parts.append(pd.DataFrame({"date": D, "code": codes_d, "y": yv, "eps": eps}))

    expo = pd.concat(expo_parts, ignore_index=True)
    fret = pd.DataFrame(fret_rows)
    fret = fret[["date"] + STYLES + ["BOARD"] + [f"IND_{c}" for c in all_inds] + ["r2", "n_est", "n_univ"]]
    spec = pd.concat(spec_parts, ignore_index=True)

    paths = cache_paths()
    write_fea(expo, paths["exposure"])
    write_fea(fret, paths["factor_ret"])
    write_fea(spec, paths["specific"])

    corr = np.nanmean(
        np.stack([g[STYLES].corr().to_numpy() for _, g in expo.groupby("date")]), axis=0
    )
    corr_df = pd.DataFrame(corr, index=STYLES, columns=STYLES)
    coverage = {k: float((expo[k] != 0).groupby(expo["date"]).mean().mean()) for k in STYLES}
    fr = fret.set_index("date")

    def window_sum(col: str, a: str, b: str) -> float:
        return float(fr.loc[(fr.index >= a) & (fr.index <= b), col].sum())

    checks = {
        "SIZE_20240201_20240208": window_sum("SIZE", "20240201", "20240208"),
        "SIZE_20240924_20241031": window_sum("SIZE", "20240924", "20241031"),
        "BETA_20240924_20241031": window_sum("BETA", "20240924", "20241031"),
        "SIZE_2024": window_sum("SIZE", "20240101", "20241231"),
        "SIZE_2025": window_sum("SIZE", "20250101", "20251231"),
    }
    meta = {
        "start": START,
        "end": END,
        "n_days": len(dates),
        "styles": STYLES,
        "mean_r2": float(fret["r2"].mean()),
        "mean_n_est": float(fret["n_est"].mean()),
        "mean_n_univ": float(fret["n_univ"].mean()),
        "nonzero_rate": coverage,
        "event_checks_cum_factor_ret": checks,
        "mean_style_corr": corr_df.round(3).to_dict(),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[save] {paths['exposure']} rows={len(expo)}")
    print(f"[save] {paths['factor_ret']} rows={len(fret)}")
    print(f"[save] {paths['specific']} rows={len(spec)}")
    print(f"mean R2={meta['mean_r2']:.4f} n_est={meta['mean_n_est']:.0f} n_univ={meta['mean_n_univ']:.0f}")
    print("non-zero exposure rate:", {k: round(v, 3) for k, v in coverage.items()})
    print("event checks (cum factor return):", {k: round(v, 4) for k, v in checks.items()})
    print("mean cross-sectional style corr:\n", corr_df.round(2).to_string())
    print("factor return annualized (mean*250):")
    print((fr[STYLES + ["BOARD"]].mean() * 250).round(4).to_string())


if __name__ == "__main__":
    run()
