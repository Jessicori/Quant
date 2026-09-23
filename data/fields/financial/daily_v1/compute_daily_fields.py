#!/usr/bin/env python3
"""Compute daily financial ratio fields from Layer-0 statements + 1d close.

Input:
    data/raw_data/financial/fea/{income,balance_sheet,cash_flow,equity_structure}/*.parquet
    data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea

Output:
    data/fields/financial/daily_v1/daily/{YYYYMMDD}.fea

Date semantics: file date T is the source trading day. T-day fields may use
reports with ACTUAL_ANN_DATE <= T (same-day included). Before a report's
announcement day the field carries the previous report forward. No T-1
execution-day shift happens here (the factor library does source-day -> T+1).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from field_defs import (  # noqa: E402
    BATCH_NAME,
    BS_COLS,
    CASH_ITEMS,
    CASH_YTD_COLS,
    DAILY_DIR,
    DEFAULT_START,
    EPS,
    EQUITY_COLS,
    FEATURE_NAMES,
    FIN_ROOT,
    FORCE_T1_DIFF,
    IBD_COLS,
    INCOME_ITEMS,
    INCOME_YTD_COLS,
    INDUSTRY_ROOT,
    META_DIR,
    ONE_D_ROOT,
    STD_MMDD,
    normalize_1d_code,
    prev_period,
    to_field_code,
    yoy_period,
)


DATE_IN_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")
KEY_COLS = (
    "MARKET_CODE",
    "STATEMENT_TYPE",
    "REPORTING_PERIOD",
    "REPORT_TYPE",
    "ANN_DATE",
    "ACTUAL_ANN_DATE",
)
_PANEL_CACHE: dict[str, dict[str, pd.DataFrame]] = {}


def parse_yyyymmdd(value: str) -> str:
    day = value.strip().replace("-", "")
    if len(day) != 8 or not day.isdigit():
        raise ValueError(f"invalid date: {value}")
    return day


def _norm_ymd(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace("-", "", regex=False).str[:8]
    return text.where(text.str.match(r"^\d{8}$"), other=pd.NA)


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    out = pd.Series(np.nan, index=num.index, dtype="float64")
    ok = num.notna() & den.notna() & (den.abs() > EPS)
    out.loc[ok] = num.loc[ok] / den.loc[ok]
    return out


def _growth(now: pd.Series, base: pd.Series) -> pd.Series:
    return _safe_div(now - base, base.abs())


def _map_period(series: pd.Series, fn) -> pd.Series:
    return series.map(lambda v: fn(v) if pd.notna(v) else pd.NA)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_parquet(path: Path, columns: list[str]) -> pd.DataFrame:
    available = set(pq.read_schema(path).names)
    use = [col for col in columns if col in available]
    if not use:
        return pd.DataFrame()
    frame = pd.read_parquet(path, columns=use)
    for col in columns:
        if col not in frame.columns:
            frame[col] = np.nan
    return frame


def _load_table(table: str, columns: list[str], fin_root: Path, symbols: set[str] | None) -> pd.DataFrame:
    folder = fin_root / table
    files = sorted(folder.glob("*.parquet"))
    if symbols is not None:
        wanted = {f"{code}.parquet" for code in symbols}
        files = [path for path in files if path.name in wanted]
    if not files:
        return pd.DataFrame(columns=columns)

    def _one(path: Path) -> pd.DataFrame:
        return _read_parquet(path, columns)

    with ThreadPoolExecutor(max_workers=32) as pool:
        parts = list(pool.map(_one, files))
    parts = [part for part in parts if part is not None and not part.empty]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)


def _prep_statement(frame: pd.DataFrame, value_cols: tuple[str, ...]) -> pd.DataFrame:
    if frame.empty:
        cols = ["code", "st", "rp", "ann", "actual", *value_cols]
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(
        {
            "code": frame["MARKET_CODE"].map(to_field_code),
            "st": frame["STATEMENT_TYPE"].astype(str),
            "rp": _norm_ymd(frame["REPORTING_PERIOD"]),
            "ann": _norm_ymd(frame["ANN_DATE"]),
            "actual": _norm_ymd(frame["ACTUAL_ANN_DATE"]),
        }
    )
    for col in value_cols:
        out[col] = pd.to_numeric(frame[col], errors="coerce") if col in frame.columns else np.nan
    out = out[out["rp"].notna() & out["rp"].str[4:].isin(STD_MMDD)]
    out["actual"] = out["actual"].fillna(out["ann"])
    return out.dropna(subset=["code", "rp", "actual"])


def _prep_equity(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["code", "change_date", "TOT_SHARE"])
    out = pd.DataFrame(
        {
            "code": frame["MARKET_CODE"].map(to_field_code),
            "change_date": _norm_ymd(frame["CHANGE_DATE"]),
            "TOT_SHARE": pd.to_numeric(frame["TOT_SHARE"], errors="coerce"),
        }
    )
    return out.dropna(subset=["code", "change_date"])


def load_panels(
    fin_root: Path,
    symbols: set[str] | None = None,
) -> dict[str, pd.DataFrame]:
    cache_key = f"{fin_root}|{','.join(sorted(symbols)) if symbols else '*'}"
    if cache_key in _PANEL_CACHE:
        return _PANEL_CACHE[cache_key]

    income_cols = list(KEY_COLS) + list(INCOME_YTD_COLS)
    cf_cols = list(KEY_COLS) + list(CASH_YTD_COLS)
    bs_cols = list(KEY_COLS) + list(BS_COLS)
    eq_cols = ["MARKET_CODE", "CHANGE_DATE", "ANN_DATE", *EQUITY_COLS]

    income = _prep_statement(_load_table("income", income_cols, fin_root, symbols), INCOME_YTD_COLS)
    cash = _prep_statement(_load_table("cash_flow", cf_cols, fin_root, symbols), CASH_YTD_COLS)
    balance = _prep_statement(_load_table("balance_sheet", bs_cols, fin_root, symbols), BS_COLS)
    equity = _prep_equity(_load_table("equity_structure", eq_cols, fin_root, symbols))

    if not income.empty:
        income["rev"] = income["TOT_OPERA_REV"].where(
            income["TOT_OPERA_REV"].notna(), income["OPERA_REV"]
        )
        income["sales"] = income["OPERA_REV"]
        income["cogs"] = income["LESS_OPERA_COST"]
        income["np_parent"] = income["NET_PRO_EXCL_MIN_INT_INC"]
        income["np_all"] = income["NET_PRO_INCL_MIN_INT_INC"]
        income["np_deducted"] = income["NET_PRO_AFTER_DED_NR_GL"]
    else:
        for key in INCOME_ITEMS:
            income[key] = np.nan

    if not cash.empty:
        cash["cfo"] = cash["NET_CASH_FLOWS_OPERA_ACT"]
        cash["capex"] = cash["CASH_PAID_PUR_CONST_FIOLTA"]
    else:
        cash["cfo"] = np.nan
        cash["capex"] = np.nan

    panels = {"income": income, "cash": cash, "balance": balance, "equity": equity}
    _PANEL_CACHE[cache_key] = panels
    return panels


def load_industry(industry_root: Path, day: str, symbols: set[str] | None = None) -> pd.DataFrame:
    """SW-L1 membership + industry index EP/BP for source day T.

    Returns columns: code, f_ind_code, f_ind_ep, f_ind_bp.
    - membership: from weight/{day}.parquet; dual-industry -> larger WEIGHT.
    - f_ind_code: numeric SW-L1 index code (e.g. 801010).
    - f_ind_ep/bp: 1/PE, 1/PB from daily/{day}.parquet (PE/PB<=0 -> NaN).
    Empty frame when either file is missing (columns preserved).
    """
    cols = ["code", "f_ind_code", "f_ind_ep", "f_ind_bp"]
    wpath = industry_root / "weight" / f"{day}.parquet"
    dpath = industry_root / "daily" / f"{day}.parquet"
    if not wpath.is_file() or not dpath.is_file():
        return pd.DataFrame(columns=cols)
    w = pd.read_parquet(wpath, columns=["INDEX_CODE", "CON_CODE", "WEIGHT"])
    d = pd.read_parquet(dpath, columns=["INDEX_CODE", "PE", "PB"])
    if w.empty or d.empty:
        return pd.DataFrame(columns=cols)
    w = w.copy()
    w["code"] = w["CON_CODE"].map(to_field_code)
    w["WEIGHT"] = pd.to_numeric(w["WEIGHT"], errors="coerce")
    # dual-industry: keep the larger-weight membership per stock
    w = w.sort_values("WEIGHT").drop_duplicates("code", keep="last")
    w["f_ind_code"] = pd.to_numeric(
        w["INDEX_CODE"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )
    d = d.copy()
    pe = pd.to_numeric(d["PE"], errors="coerce")
    pb = pd.to_numeric(d["PB"], errors="coerce")
    d["ind_ep"] = np.where(pe > 0, 1.0 / pe, np.nan)
    d["ind_bp"] = np.where(pb > 0, 1.0 / pb, np.nan)
    ind = d.drop_duplicates("INDEX_CODE", keep="last").set_index("INDEX_CODE")[["ind_ep", "ind_bp"]]
    w = w.join(ind, on="INDEX_CODE")
    out = pd.DataFrame(
        {
            "code": w["code"].to_numpy(),
            "f_ind_code": w["f_ind_code"].to_numpy(),
            "f_ind_ep": w["ind_ep"].to_numpy(),
            "f_ind_bp": w["ind_bp"].to_numpy(),
        }
    )
    out = out.dropna(subset=["code"]).drop_duplicates("code", keep="last")
    if symbols is not None:
        field_codes = {to_field_code(code) for code in symbols}
        out = out[out["code"].isin(field_codes)]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# As-of + single-quarter + TTM
# --------------------------------------------------------------------------- #
def _asof_latest(frame: pd.DataFrame, day: str, st: str | None = None) -> pd.DataFrame:
    """Rows visible at T; per (code, rp) keep the latest ACTUAL_ANN_DATE <= T."""
    if frame.empty:
        return frame
    out = frame.loc[frame["actual"] <= day].copy()
    if "ann" in out.columns:
        out = out.loc[out["ann"].isna() | (out["ann"] <= day)]
    if st is not None:
        out = out.loc[out["st"].astype(str) == str(st)]
    if out.empty:
        return out
    out = out.sort_values(["code", "rp", "actual"])
    return out.drop_duplicates(["code", "rp"], keep="last")


def _item_frames(t1: pd.DataFrame, t2: pd.DataFrame, items: tuple[str, ...]) -> pd.DataFrame:
    """One row per (code, rp) with {item}_ytd and {item}_sq."""
    if t1.empty:
        return pd.DataFrame(columns=["code", "rp", *[f"{i}_ytd" for i in items], *[f"{i}_sq" for i in items]])

    base = t1[["code", "rp"] + [i for i in items if i in t1.columns]].copy()
    base = base.rename(columns={i: f"{i}_ytd" for i in items if i in base.columns})
    t2_idx = (
        t2.set_index(["code", "rp"])
        if (not t2.empty and {"code", "rp"}.issubset(t2.columns))
        else pd.DataFrame()
    )
    base["rp_prev"] = base["rp"].map(prev_period)
    ytd_idx = t1.set_index(["code", "rp"])
    for item in items:
        ytd_col = f"{item}_ytd"
        if ytd_col not in base.columns:
            base[ytd_col] = np.nan
        prev_key = pd.MultiIndex.from_arrays([base["code"], base["rp_prev"]])
        ytd_prev = ytd_idx[item].reindex(prev_key).to_numpy() if item in ytd_idx.columns else np.nan
        is_q1 = base["rp"].str.endswith("0331")
        sq_from_t1 = np.where(is_q1, base[ytd_col].to_numpy(), base[ytd_col].to_numpy() - ytd_prev)
        sq = pd.Series(sq_from_t1, index=base.index, dtype="float64")
        if item not in FORCE_T1_DIFF and not t2_idx.empty and item in t2_idx.columns:
            t2_key = pd.MultiIndex.from_arrays([base["code"], base["rp"]])
            t2_sq = t2_idx[item].reindex(t2_key)
            sq = pd.Series(t2_sq.to_numpy(), index=base.index, dtype="float64").where(
                pd.notna(t2_sq.to_numpy()), pd.Series(sq_from_t1, index=base.index)
            )
        base[f"{item}_sq"] = sq
    return base


def _sq_ttm(sq: pd.Series, code: pd.Series, rp: pd.Series) -> pd.Series:
    """Sum of four consecutive single quarters ending at rp."""
    idx = pd.MultiIndex.from_arrays([code, rp])
    lookup = pd.Series(sq.to_numpy(), index=idx)
    parts = [lookup.reindex(idx).to_numpy()]
    cursor = rp.copy()
    for _ in range(3):
        cursor = cursor.map(prev_period)
        parts.append(lookup.reindex(pd.MultiIndex.from_arrays([code, cursor])).to_numpy())
    stacked = np.vstack(parts)
    ok = np.isfinite(stacked).all(axis=0)
    total = np.where(ok, stacked.sum(axis=0), np.nan)
    return pd.Series(total, index=sq.index, dtype="float64")


def _add_true_ttm(items_df: pd.DataFrame, item: str) -> None:
    """TTM via annual identity YTD(P)+YTD(prevFY)-YTD(prevFY_sameQ); sq-sum fallback."""
    if items_df.empty:
        items_df[f"{item}_ttm_true"] = pd.Series(dtype="float64")
        return
    code = items_df["code"]
    rp = items_df["rp"]
    ytd_now = items_df[f"{item}_ytd"].to_numpy()
    ytd_lookup = pd.Series(ytd_now, index=pd.MultiIndex.from_arrays([code, rp]))

    def ytd_at(rps: pd.Series) -> np.ndarray:
        return ytd_lookup.reindex(pd.MultiIndex.from_arrays([code, rps])).to_numpy()

    year = rp.str[:4].astype(int)
    mmdd = rp.str[4:]
    prev_fy = (year - 1).astype(str) + "1231"
    prev_fy_q = (year - 1).astype(str) + mmdd
    identity = ytd_now + ytd_at(prev_fy) - ytd_at(prev_fy_q)
    is_fy = mmdd.eq("1231").to_numpy()
    identity = np.where(is_fy, ytd_now, identity)  # FY TTM = its own YTD
    sq_sum = _sq_ttm(items_df[f"{item}_sq"], code, rp).to_numpy()
    items_df[f"{item}_ttm_true"] = np.where(np.isfinite(identity), identity, sq_sum)


def _lookup(frame: pd.DataFrame, column: str, code: pd.Series, rp: pd.Series) -> pd.Series:
    if frame.empty or column not in frame.columns:
        return pd.Series(np.nan, index=code.index, dtype="float64")
    lookup = frame.drop_duplicates(["code", "rp"], keep="last").set_index(["code", "rp"])[column]
    keys = pd.MultiIndex.from_arrays([code.to_numpy(), rp.to_numpy()])
    return pd.Series(lookup.reindex(keys).to_numpy(), index=code.index, dtype="float64")


def _current_period(frame: pd.DataFrame, out_code: pd.Series) -> pd.Series:
    if frame.empty:
        return pd.Series(pd.NA, index=out_code.index)
    cur = frame.sort_values(["code", "rp"]).drop_duplicates("code", keep="last")[["code", "rp"]]
    merged = pd.DataFrame({"code": out_code.to_numpy()}).merge(cur, on="code", how="left")
    return pd.Series(merged["rp"].to_numpy(), index=out_code.index)


def _shares_asof(equity: pd.DataFrame, out_code: pd.Series, ymd: str) -> pd.Series:
    if equity.empty:
        return pd.Series(np.nan, index=out_code.index, dtype="float64")
    snap = (
        equity.loc[equity["change_date"] <= ymd]
        .sort_values(["code", "change_date"])
        .drop_duplicates("code", keep="last")
        .set_index("code")["TOT_SHARE"]
    )
    return pd.Series(snap.reindex(out_code.to_numpy()).to_numpy(), index=out_code.index, dtype="float64")


def _sue(inc_items: pd.DataFrame, out_code: pd.Series, rp: pd.Series) -> np.ndarray:
    """SUE = u(P) / std(u(P-1)..u(P-8)); u(q)=sq(np_parent,q)-sq(np_parent,yoy q)."""
    if inc_items.empty or "np_parent_sq" not in inc_items.columns:
        return np.full(len(out_code), np.nan)
    sq = pd.Series(
        inc_items["np_parent_sq"].to_numpy(),
        index=pd.MultiIndex.from_arrays([inc_items["code"], inc_items["rp"]]),
    )

    def sq_at(codes: pd.Series, rps: pd.Series) -> np.ndarray:
        return sq.reindex(pd.MultiIndex.from_arrays([codes.to_numpy(), rps.to_numpy()])).to_numpy()

    def u_at(rps: pd.Series) -> np.ndarray:
        rps_ly = _map_period(rps, yoy_period)
        return sq_at(out_code, rps) - sq_at(out_code, rps_ly)

    u_now = u_at(rp)
    hist = []
    cursor = rp.copy()
    for _ in range(8):
        cursor = _map_period(cursor, prev_period)
        hist.append(u_at(cursor))
    stack = np.vstack(hist)  # 8 x N
    ok = np.isfinite(stack).all(axis=0)
    sigma = np.full(stack.shape[1], np.nan)
    if ok.any():
        sigma[ok] = np.std(stack[:, ok], axis=0, ddof=1)
    good = np.isfinite(u_now) & np.isfinite(sigma) & (sigma > EPS)
    out = np.full(len(out_code), np.nan)
    out[good] = u_now[good] / sigma[good]
    return out


def _clocks(panels: dict[str, pd.DataFrame], day: str, out_code: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    frames = []
    for key in ("income", "cash", "balance"):
        f = panels[key]
        if not f.empty:
            frames.append(f[["code", "rp", "actual"]])
    if not frames:
        nan = np.full(len(out_code), np.nan)
        return nan, nan
    allrows = pd.concat(frames, ignore_index=True)
    vis = allrows.loc[allrows["actual"] <= day]
    if vis.empty:
        nan = np.full(len(out_code), np.nan)
        return nan, nan
    t = pd.Timestamp(day)
    max_ann = vis.groupby("code")["actual"].max()
    first_ann = vis.groupby(["code", "rp"])["actual"].min().reset_index()
    d_rep = first_ann.groupby("code")["actual"].max()

    def to_days(series: pd.Series) -> pd.Series:
        aligned = series.reindex(out_code.to_numpy())
        dt = pd.to_datetime(aligned, format="%Y%m%d", errors="coerce")
        return (t - dt).dt.days

    return to_days(max_ann).to_numpy(), to_days(d_rep).to_numpy()


# --------------------------------------------------------------------------- #
# Main per-day computation
# --------------------------------------------------------------------------- #
def compute_fields_asof(
    panels: dict[str, pd.DataFrame],
    day: str,
    prices: pd.DataFrame,
    industry: pd.DataFrame | None = None,
) -> pd.DataFrame:
    income = panels["income"]
    cash = panels["cash"]
    balance = panels["balance"]
    equity = panels["equity"]

    inc1 = _asof_latest(income, day, "1")
    inc2 = _asof_latest(income, day, "2")
    cf1 = _asof_latest(cash, day, "1")
    cf2 = _asof_latest(cash, day, "2")
    bs1 = _asof_latest(balance, day, "1")

    inc_items = _item_frames(inc1, inc2, INCOME_ITEMS)
    cf_items = _item_frames(cf1, cf2, CASH_ITEMS)
    for item in INCOME_ITEMS:
        _add_true_ttm(inc_items, item)
    for item in CASH_ITEMS:
        _add_true_ttm(cf_items, item)

    codes = prices["code"].drop_duplicates().sort_values().reset_index(drop=True)
    out = pd.DataFrame({"code": codes})
    oc = out["code"]

    rp = _current_period(inc1, oc)
    rp_ly = _map_period(rp, yoy_period)
    rp_prev = _map_period(rp, prev_period)
    rp_cf = _current_period(cf1, oc)
    rp_cf_ly = _map_period(rp_cf, yoy_period)
    rp_cf_prev = _map_period(rp_cf, prev_period)
    rp_bs = _current_period(bs1, oc)
    rp_bs_ly = _map_period(rp_bs, yoy_period)

    # --- income TTM / sq lookups (at income current period) ---
    def inc_ttm(item: str, rps: pd.Series) -> pd.Series:
        return _lookup(inc_items, f"{item}_ttm_true", oc, rps)

    def inc_sq(item: str, rps: pd.Series) -> pd.Series:
        return _lookup(inc_items, f"{item}_sq", oc, rps)

    def cf_ttm(item: str, rps: pd.Series) -> pd.Series:
        return _lookup(cf_items, f"{item}_ttm_true", oc, rps)

    def cf_sq(item: str, rps: pd.Series) -> pd.Series:
        return _lookup(cf_items, f"{item}_sq", oc, rps)

    def bs_at(col: str, rps: pd.Series) -> pd.Series:
        return _lookup(bs1, col, oc, rps)

    ttm_np = inc_ttm("np_parent", rp)
    ttm_np_all = inc_ttm("np_all", rp)
    ttm_rev = inc_ttm("rev", rp)
    ttm_sales = inc_ttm("sales", rp)
    ttm_cogs = inc_ttm("cogs", rp)
    ttm_cfo_inc = cf_ttm("cfo", rp)  # cfo at income period (cross-statement fields)

    # --- market cap ---
    close = prices.drop_duplicates("code", keep="last").set_index("code")["close"]
    close = pd.Series(close.reindex(oc.to_numpy()).to_numpy(), index=out.index, dtype="float64")
    shares_now = _shares_asof(equity, oc, day)
    mkt = close * shares_now * 10000.0
    mkt = mkt.where(mkt > 0)
    out["f_mkt_cap"] = mkt.to_numpy()

    # --- 1. valuation yields ---
    out["f_ep"] = _safe_div(ttm_np, mkt).to_numpy()
    eq_bs = bs_at("TOT_SHARE_EQUITY_EXCL_MIN_INT", rp_bs)
    out["f_bp"] = _safe_div(eq_bs.where(eq_bs > 0), mkt).to_numpy()
    out["f_sp"] = _safe_div(ttm_rev.where(ttm_rev > 0), mkt).to_numpy()
    ttm_cfo_cf = cf_ttm("cfo", rp_cf)
    out["f_cfp"] = _safe_div(ttm_cfo_cf, mkt).to_numpy()
    ttm_capex_cf = cf_ttm("capex", rp_cf)
    fcf = ttm_cfo_cf - ttm_capex_cf
    fcf = fcf.where(ttm_cfo_cf.notna() & ttm_capex_cf.notna())
    out["f_fcfp"] = _safe_div(fcf, mkt).to_numpy()

    # --- 2. profitability ---
    eq_now = bs_at("TOT_SHARE_EQUITY_EXCL_MIN_INT", rp)
    eq_ly = bs_at("TOT_SHARE_EQUITY_EXCL_MIN_INT", rp_ly)
    avg_eq = ((eq_now + eq_ly) / 2.0).where(eq_now.notna() & eq_ly.notna())
    ta_now = bs_at("TOTAL_ASSETS", rp)
    ta_ly = bs_at("TOTAL_ASSETS", rp_ly)
    avg_ta = ((ta_now + ta_ly) / 2.0).where(ta_now.notna() & ta_ly.notna())
    out["f_roe"] = _safe_div(ttm_np, avg_eq.where(avg_eq > 0)).to_numpy()
    out["f_roa"] = _safe_div(ttm_np_all, avg_ta.where(avg_ta > 0)).to_numpy()
    gross = (ttm_sales - ttm_cogs).where(ttm_sales.notna() & ttm_cogs.notna())
    out["f_gpm"] = _safe_div(gross, ttm_sales.where(ttm_sales > 0)).to_numpy()
    out["f_gpoa"] = _safe_div(gross, avg_ta.where(avg_ta > 0)).to_numpy()
    out["f_ato"] = _safe_div(ttm_sales.where(ttm_sales > 0), avg_ta.where(avg_ta > 0)).to_numpy()

    # --- 3. earnings quality ---
    accr = (ttm_np_all - ttm_cfo_inc).where(ttm_np_all.notna() & ttm_cfo_inc.notna())
    out["f_acc"] = _safe_div(accr, avg_ta.where(avg_ta > 0)).to_numpy()

    # --- 4. growth (TTM yoy) ---
    out["f_rev_yoy"] = _growth(ttm_rev, inc_ttm("rev", rp_ly)).to_numpy()
    out["f_np_yoy"] = _growth(ttm_np, inc_ttm("np_parent", rp_ly)).to_numpy()
    out["f_np_ded_yoy"] = _growth(inc_ttm("np_deducted", rp), inc_ttm("np_deducted", rp_ly)).to_numpy()
    out["f_cfo_yoy"] = _growth(ttm_cfo_cf, cf_ttm("cfo", rp_cf_ly)).to_numpy()

    # --- 5. growth (single-quarter yoy) ---
    out["f_rev_sq_yoy"] = _growth(inc_sq("rev", rp), inc_sq("rev", rp_ly)).to_numpy()
    out["f_np_sq_yoy"] = _growth(inc_sq("np_parent", rp), inc_sq("np_parent", rp_ly)).to_numpy()
    out["f_np_ded_sq_yoy"] = _growth(inc_sq("np_deducted", rp), inc_sq("np_deducted", rp_ly)).to_numpy()
    out["f_cfo_sq_yoy"] = _growth(cf_sq("cfo", rp_cf), cf_sq("cfo", rp_cf_ly)).to_numpy()

    # --- 6. growth (single-quarter qoq) ---
    out["f_rev_sq_qoq"] = _growth(inc_sq("rev", rp), inc_sq("rev", rp_prev)).to_numpy()
    out["f_np_sq_qoq"] = _growth(inc_sq("np_parent", rp), inc_sq("np_parent", rp_prev)).to_numpy()
    out["f_np_ded_sq_qoq"] = _growth(inc_sq("np_deducted", rp), inc_sq("np_deducted", rp_prev)).to_numpy()
    out["f_cfo_sq_qoq"] = _growth(cf_sq("cfo", rp_cf), cf_sq("cfo", rp_cf_prev)).to_numpy()

    # --- 7. SUE ---
    out["f_sue"] = _sue(inc_items, oc, rp)

    # --- 8. leverage ---
    tl = bs_at("TOTAL_LIAB", rp_bs)
    ta_bs = bs_at("TOTAL_ASSETS", rp_bs)
    out["f_da"] = _safe_div(tl, ta_bs.where(ta_bs > 0)).to_numpy()
    comp = bs_at("COMP_TYPE_CODE", rp_bs)
    is_ind = (comp == 1)
    ibd_parts = [bs_at(col, rp_bs).to_numpy() for col in IBD_COLS]
    ibd_mat = np.vstack(ibd_parts)
    ibd_all_nan = np.isnan(ibd_mat).all(axis=0)
    ibd = np.nansum(ibd_mat, axis=0)
    ibd = np.where(ibd_all_nan, np.nan, ibd)
    ibd_s = pd.Series(ibd, index=out.index, dtype="float64").where(is_ind)
    eq_lev = eq_bs.where(is_ind & (eq_bs > 0))
    out["f_blev"] = _safe_div(eq_lev + ibd_s, eq_lev).to_numpy()
    mkt_lev = mkt.where(is_ind)
    out["f_mlev"] = _safe_div(mkt_lev + ibd_s, mkt_lev).to_numpy()

    # --- 9. investment / issuance ---
    out["f_asset_yoy"] = _growth(ta_now, ta_ly).to_numpy()
    out["f_capex_yoy"] = _growth(ttm_capex_cf, cf_ttm("capex", rp_cf_ly)).to_numpy()
    day_1y = (pd.Timestamp(day) - pd.DateOffset(years=1)).strftime("%Y%m%d")
    shares_ly = _shares_asof(equity, oc, day_1y)
    out["f_share_yoy"] = _safe_div(
        shares_now.where(shares_now > 0) - shares_ly.where(shares_ly > 0),
        shares_ly.where(shares_ly > 0),
    ).to_numpy()

    # --- 10. announcement clocks ---
    ann_days, rep_days = _clocks(panels, day, oc)
    out["f_days_since_ann"] = ann_days
    out["f_days_since_report"] = rep_days

    # --- 11. industry (SW-L1 membership + industry index EP/BP) ---
    if industry is not None and not industry.empty:
        ind = industry.drop_duplicates("code", keep="last").set_index("code")
        keys = oc.to_numpy()
        out["f_ind_code"] = ind["f_ind_code"].reindex(keys).to_numpy()
        out["f_ind_ep"] = ind["f_ind_ep"].reindex(keys).to_numpy()
        out["f_ind_bp"] = ind["f_ind_bp"].reindex(keys).to_numpy()
    else:
        out["f_ind_code"] = np.nan
        out["f_ind_ep"] = np.nan
        out["f_ind_bp"] = np.nan

    result = out[["code", *FEATURE_NAMES]].copy()
    result["code"] = result["code"].astype(str)
    for col in FEATURE_NAMES:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype("float64")
    return result.sort_values("code").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 1d prices + IO
# --------------------------------------------------------------------------- #
def load_1d_prices(one_d_root: Path, day: str, symbols: set[str] | None = None) -> pd.DataFrame:
    path = one_d_root / f"sz_daily_{day}.fea"
    if not path.is_file():
        raise FileNotFoundError(f"missing 1d panel {path}")
    frame = pd.read_feather(path)
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    code_col = "code" if "code" in frame.columns else "symbol"
    out = pd.DataFrame(
        {
            "code": frame[code_col].map(normalize_1d_code),
            "close": pd.to_numeric(frame["close"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["code", "close"]).drop_duplicates("code", keep="last")
    if symbols is not None:
        field_codes = {to_field_code(code) for code in symbols}
        out = out[out["code"].isin(field_codes)]
    return out.reset_index(drop=True)


def list_1d_days(one_d_root: Path) -> list[str]:
    days = []
    for path in sorted(one_d_root.glob("sz_daily_*.fea")):
        match = DATE_IN_NAME.search(path.stem)
        if match:
            days.append(match.group(1))
    return days


def list_output_days(output_root: Path) -> list[str]:
    days = []
    for path in sorted(output_root.glob("*.fea")):
        match = DATE_IN_NAME.search(path.stem)
        if match:
            days.append(match.group(1))
    return days


def parse_symbols(text: str | None) -> set[str] | None:
    if not text:
        return None
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        field_code = to_field_code(part)
        digits = field_code.split(".", 1)[1]
        out.add(f"{digits.upper()}.SZ")
    return out or None


def update_feature_metadata(
    meta_dir: Path,
    start: str,
    end: str,
    n_stocks: int | None,
    n_days: int,
) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    path = meta_dir / "feature_list.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if n_stocks is None:
        n_stocks = int(payload.get("n_stocks") or 0)
    payload.update(
        {
            "batch": BATCH_NAME,
            "availability": "daily",
            "adjustment": "none",
            "source_financial": FIN_ROOT,
            "source_1d": ONE_D_ROOT,
            "source_industry": INDUSTRY_ROOT,
            "feature_names": FEATURE_NAMES,
            "start": start,
            "end": end,
            "n_stocks": n_stocks,
            "n_days": n_days,
            "lookback_days": {"maximum": 0},
            "date_semantics": "source_day",
            "n_fields": len(FEATURE_NAMES),
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute daily financial ratio fields")
    parser.add_argument("--fin-root", default=FIN_ROOT)
    parser.add_argument("--one-d-root", default=ONE_D_ROOT)
    parser.add_argument("--industry-root", default=INDUSTRY_ROOT)
    parser.add_argument("--output-root", default=DAILY_DIR)
    dates = parser.add_mutually_exclusive_group(required=True)
    dates.add_argument("--date", help="single source day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", help="inclusive start date (no default; avoids accidental full backfill)")
    parser.add_argument("--end", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--symbols",
        default=None,
        help="comma-separated 000001.SZ / SZSE.000001 for smoke tests",
    )
    args = parser.parse_args(argv)

    fin_root = Path(args.fin_root)
    one_d_root = Path(args.one_d_root)
    industry_root = Path(args.industry_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    symbols = parse_symbols(args.symbols)

    all_days = list_1d_days(one_d_root)
    if not all_days:
        raise FileNotFoundError(f"no 1d daily panels under {one_d_root}")
    if args.date:
        start = end = parse_yyyymmdd(args.date)
    else:
        start = parse_yyyymmdd(args.start or DEFAULT_START)
        end = parse_yyyymmdd(args.end) if args.end else all_days[-1]
    target_days = [day for day in all_days if start <= day <= end]
    if not target_days:
        raise FileNotFoundError(f"no 1d days in [{start}, {end}]")

    print(f"[load] financial Layer-0 under {fin_root}", flush=True)
    panels = load_panels(fin_root, symbols)
    print(
        f"[load] income={len(panels['income'])} cash={len(panels['cash'])} "
        f"bs={len(panels['balance'])} equity={len(panels['equity'])}",
        flush=True,
    )

    written = 0
    skipped = 0
    stock_counts: list[int] = []
    for day in target_days:
        output_path = output_root / f"{day}.fea"
        if output_path.exists() and not args.overwrite:
            if args.skip_existing:
                skipped += 1
                continue
            raise FileExistsError(
                f"{output_path} already exists; use --overwrite or --skip-existing"
            )
        prices = load_1d_prices(one_d_root, day, symbols)
        if prices.empty:
            print(f"[skip] {day} empty 1d panel")
            continue
        industry = load_industry(industry_root, day, symbols)
        fields = compute_fields_asof(panels, day, prices, industry)
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        print(f"[write] {day} rows={len(fields)} -> {output_path}", flush=True)

    n_stocks = max(stock_counts) if stock_counts else None
    output_days = list_output_days(output_root)
    meta_start = (
        pd.Timestamp(output_days[0]).strftime("%Y-%m-%d")
        if output_days
        else pd.Timestamp(start).strftime("%Y-%m-%d")
    )
    meta_end = (
        pd.Timestamp(output_days[-1]).strftime("%Y-%m-%d")
        if output_days
        else pd.Timestamp(end).strftime("%Y-%m-%d")
    )
    update_feature_metadata(
        meta_dir=Path(META_DIR) if str(output_root) == DAILY_DIR else output_root.parent / "meta",
        start=meta_start,
        end=meta_end,
        n_stocks=n_stocks,
        n_days=len(output_days),
    )
    print(
        f"[done] batch={BATCH_NAME} written={written} skipped={skipped} "
        f"stocks={n_stocks} features={len(FEATURE_NAMES)} output={output_root}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
