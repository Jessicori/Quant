#!/usr/bin/env python3
"""Compute daily financial fields from Layer-0 statements + 1d close.

Input:
    data/raw_data/financial/fea/{income,balance_sheet,cash_flow,equity_structure}/*.parquet
    data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea

Output:
    data/fields/financial/daily_v1/daily/{YYYYMMDD}.fea

Date semantics: file date T is the source trading day. T-day fields may use
reports with ANN_DATE/ACTUAL_ANN_DATE <= T (same-day included). No T-1
execution-day shift happens here.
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
    CASH_YTD_COLS,
    DAILY_DIR,
    DEFAULT_START,
    EPS,
    EQUITY_COLS,
    FEATURE_NAMES,
    FIN_ROOT,
    FORCE_T1_DIFF,
    INCOME_YTD_COLS,
    ITEMS,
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
    bs_cols = [
        "MARKET_CODE",
        "STATEMENT_TYPE",
        "REPORTING_PERIOD",
        "ANN_DATE",
        "ACTUAL_ANN_DATE",
        *BS_COLS,
    ]
    eq_cols = ["MARKET_CODE", "CHANGE_DATE", "ANN_DATE", *EQUITY_COLS]

    income = _prep_statement(_load_table("income", income_cols, fin_root, symbols), INCOME_YTD_COLS)
    cash = _prep_statement(_load_table("cash_flow", cf_cols, fin_root, symbols), CASH_YTD_COLS)
    balance = _prep_statement(_load_table("balance_sheet", bs_cols, fin_root, symbols), BS_COLS)
    equity = _prep_equity(_load_table("equity_structure", eq_cols, fin_root, symbols))

    if not income.empty:
        income["rev"] = income["TOT_OPERA_REV"].where(
            income["TOT_OPERA_REV"].notna(), income["OPERA_REV"]
        )
        income["np_parent"] = income["NET_PRO_EXCL_MIN_INT_INC"]
        income["np_deducted"] = income["NET_PRO_AFTER_DED_NR_GL"]
        income["eps"] = income["BASIC_EPS"]
        income["ebit"] = income["EBIT"]
    else:
        for key in ("rev", "np_parent", "np_deducted", "eps", "ebit"):
            income[key] = np.nan

    if not cash.empty:
        cash["cfo"] = cash["NET_CASH_FLOWS_OPERA_ACT"]
        cash["capex"] = cash["CASH_PAID_PUR_CONST_FIOLTA"]
        cash["fcf"] = cash["cfo"] - cash["capex"]
    else:
        cash["cfo"] = np.nan
        cash["capex"] = np.nan
        cash["fcf"] = np.nan

    if not balance.empty:
        balance["equity_parent"] = balance["TOT_SHARE_EQUITY_EXCL_MIN_INT"]

    panels = {"income": income, "cash": cash, "balance": balance, "equity": equity}
    _PANEL_CACHE[cache_key] = panels
    return panels


def _asof_latest(frame: pd.DataFrame, day: str, st: str | None = None) -> pd.DataFrame:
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
    """One row per (code, rp) with ytd + sq for each item."""
    if t1.empty:
        return pd.DataFrame(columns=["code", "rp", *[f"{item}_ytd" for item in items], *[f"{item}_sq" for item in items]])

    base = t1[["code", "rp"] + [item for item in items if item in t1.columns]].copy()
    base = base.rename(columns={item: f"{item}_ytd" for item in items if item in base.columns})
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
            sq = t2_sq.to_numpy()
            sq = pd.Series(sq, index=base.index, dtype="float64").where(
                pd.notna(sq), pd.Series(sq_from_t1, index=base.index)
            )
        base[f"{item}_sq"] = sq
    return base


def _true_ttm(sq: pd.Series, code: pd.Series, rp: pd.Series) -> pd.Series:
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


def _lookup_pair(frame: pd.DataFrame, column: str, code: pd.Series, rp: pd.Series) -> pd.Series:
    if frame.empty or column not in frame.columns:
        return pd.Series(np.nan, index=code.index, dtype="float64")
    lookup = frame.drop_duplicates(["code", "rp"], keep="last").set_index(["code", "rp"])[column]
    keys = pd.MultiIndex.from_arrays([code.to_numpy(), rp.to_numpy()])
    return pd.Series(lookup.reindex(keys).to_numpy(), index=code.index, dtype="float64")


def _lookup_ytd(t1: pd.DataFrame, item: str, code: pd.Series, rp: pd.Series) -> pd.Series:
    return _lookup_pair(t1, item, code, rp)


def _lookup_sq(items_df: pd.DataFrame, item: str, code: pd.Series, rp: pd.Series) -> pd.Series:
    return _lookup_pair(items_df, f"{item}_sq", code, rp)


def _lookup_ttm(items_df: pd.DataFrame, item: str, code: pd.Series, rp: pd.Series) -> pd.Series:
    return _lookup_pair(items_df, f"{item}_ttm_true", code, rp)


def _proxy_ttm(t1: pd.DataFrame, item: str, codes: pd.Series, day: str) -> pd.Series:
    year = int(day[:4])
    mmdd = day[4:]
    annual_rp = f"{year - 1}1231"
    h1_rp = f"{year}0630"
    annual = _lookup_ytd(t1, item, codes, pd.Series(annual_rp, index=codes.index))
    if mmdd <= "0630":
        return annual
    h1 = _lookup_ytd(t1, item, codes, pd.Series(h1_rp, index=codes.index))
    return (h1 * 2.0).where(h1.notna(), annual)


def compute_fields_asof(
    panels: dict[str, pd.DataFrame],
    day: str,
    prices: pd.DataFrame,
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

    inc_items = _item_frames(inc1, inc2, ("rev", "np_parent", "np_deducted", "eps", "ebit"))
    cf_items = _item_frames(cf1, cf2, ("cfo", "fcf"))

    for item in ("rev", "np_parent", "np_deducted", "eps", "ebit"):
        if not inc_items.empty:
            ttm = _true_ttm(inc_items[f"{item}_sq"], inc_items["code"], inc_items["rp"])
            fy = inc_items["rp"].str.endswith("1231")
            ytd = inc_items[f"{item}_ytd"]
            inc_items[f"{item}_ttm_true"] = ttm.where(ttm.notna(), ytd.where(fy))
    for item in ("cfo", "fcf"):
        if not cf_items.empty:
            ttm = _true_ttm(cf_items[f"{item}_sq"], cf_items["code"], cf_items["rp"])
            fy = cf_items["rp"].str.endswith("1231")
            ytd = cf_items[f"{item}_ytd"]
            cf_items[f"{item}_ttm_true"] = ttm.where(ttm.notna(), ytd.where(fy))

    codes = prices["code"].drop_duplicates().sort_values().reset_index(drop=True)
    out = pd.DataFrame({"code": codes})

    if inc1.empty:
        current = pd.DataFrame({"code": codes, "rp": pd.NA})
    else:
        current = (
            inc1.sort_values(["code", "rp"])
            .drop_duplicates("code", keep="last")[["code", "rp"]]
        )
        current = out[["code"]].merge(current, on="code", how="left")

    rp = current["rp"]
    rp_ly = rp.map(lambda value: yoy_period(value) if pd.notna(value) else pd.NA)
    rp_prev = rp.map(lambda value: prev_period(value) if pd.notna(value) else pd.NA)

    def attach_item(store: pd.DataFrame, t1: pd.DataFrame, item: str) -> None:
        sq_now = _lookup_sq(store, item, current["code"], rp)
        sq_ly = _lookup_sq(store, item, current["code"], rp_ly)
        sq_prev = _lookup_sq(store, item, current["code"], rp_prev)
        true_now = _lookup_ttm(store, item, current["code"], rp)
        true_ly = _lookup_ttm(store, item, current["code"], rp_ly)
        proxy = _proxy_ttm(t1, item, out["code"], day)
        ttm = true_now.where(true_now.notna(), proxy)
        out[f"f_{item}_sq"] = sq_now.to_numpy()
        out[f"f_{item}_ttm"] = ttm.to_numpy()
        out[f"f_{item}_sq_yoy"] = _growth(sq_now, sq_ly).to_numpy()
        out[f"f_{item}_sq_qoq"] = _growth(sq_now, sq_prev).to_numpy()
        ttm_yoy = _growth(true_now, true_ly)
        ttm_yoy = ttm_yoy.where(true_now.notna() & true_ly.notna())
        out[f"f_{item}_ttm_yoy"] = ttm_yoy.to_numpy()

    for item in ("rev", "np_parent", "np_deducted", "eps", "ebit"):
        attach_item(inc_items, inc1, item)
    for item in ("cfo", "fcf"):
        attach_item(cf_items, cf1, item)

    # Valuation
    close = prices.drop_duplicates("code", keep="last").set_index("code")["close"]
    close = close.reindex(out["code"]).to_numpy()

    if equity.empty:
        shares = pd.Series(np.nan, index=out["code"])
    else:
        eq_asof = equity.loc[equity["change_date"] <= day].sort_values(["code", "change_date"])
        eq_asof = eq_asof.drop_duplicates("code", keep="last").set_index("code")["TOT_SHARE"]
        shares = eq_asof.reindex(out["code"])
    shares_arr = pd.to_numeric(shares, errors="coerce").to_numpy(dtype=float)
    mkt = close * shares_arr * 10000.0
    out["f_mkt_cap"] = mkt

    if bs1.empty:
        eq_now = pd.Series(np.nan, index=out.index)
        eq_ly = pd.Series(np.nan, index=out.index)
        eq_latest = pd.Series(np.nan, index=out.index)
    else:
        bs_idx = bs1.set_index(["code", "rp"])["equity_parent"]
        eq_now = bs_idx.reindex(pd.MultiIndex.from_arrays([current["code"], rp])).set_axis(out.index)
        eq_ly = bs_idx.reindex(pd.MultiIndex.from_arrays([current["code"], rp_ly])).set_axis(out.index)
        latest_eq = (
            bs1.sort_values(["code", "rp"]).drop_duplicates("code", keep="last").set_index("code")[
                "equity_parent"
            ]
        )
        eq_latest = latest_eq.reindex(out["code"]).to_numpy()

    np_ttm = out["f_np_parent_ttm"]
    out["f_pe_ttm"] = _safe_div(pd.Series(mkt), np_ttm.where(np_ttm > 0)).to_numpy()
    eq_latest_s = pd.Series(eq_latest, index=out.index, dtype="float64")
    out["f_pb"] = _safe_div(pd.Series(mkt), eq_latest_s.where(eq_latest_s > 0)).to_numpy()
    avg_eq = (eq_now + eq_ly) / 2.0
    out["f_roe_ttm"] = _safe_div(np_ttm, avg_eq.where(avg_eq.abs() > EPS)).to_numpy()

    result = out[["code", *FEATURE_NAMES]].copy()
    result["code"] = result["code"].astype(str)
    for col in FEATURE_NAMES:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype("float64")
    return result.sort_values("code").reset_index(drop=True)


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
    parser = argparse.ArgumentParser(description="Compute daily financial fields")
    parser.add_argument("--fin-root", default=FIN_ROOT)
    parser.add_argument("--one-d-root", default=ONE_D_ROOT)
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
        fields = compute_fields_asof(panels, day, prices)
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
