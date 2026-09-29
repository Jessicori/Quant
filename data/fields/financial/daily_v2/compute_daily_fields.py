#!/usr/bin/env python3
"""Compute daily_v2 financial ratios. Does not write or import-overwrite daily_v1.

Same announcement clock as daily_v1: ACTUAL_ANN_DATE <= T, true TTM, g(a,b)=(a-b)/|b|.
Output is the raw ratio. Size neutralization is a factor-layer CSNeutralize, not a field.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
V1_DIR = SCRIPT_DIR.parent / "daily_v1"


def _load_v1():
    """Load daily_v1 as its own modules so this batch cannot replace field_defs."""
    defs_spec = importlib.util.spec_from_file_location("fin_daily_v1_field_defs", V1_DIR / "field_defs.py")
    defs = importlib.util.module_from_spec(defs_spec)
    sys.modules["fin_daily_v1_field_defs"] = defs
    previous = sys.modules.get("field_defs")
    sys.modules["field_defs"] = defs
    try:
        defs_spec.loader.exec_module(defs)
        compute_spec = importlib.util.spec_from_file_location(
            "fin_daily_v1_compute", V1_DIR / "compute_daily_fields.py"
        )
        compute = importlib.util.module_from_spec(compute_spec)
        sys.modules["fin_daily_v1_compute"] = compute
        compute_spec.loader.exec_module(compute)
    finally:
        if previous is not None:
            sys.modules["field_defs"] = previous
        else:
            sys.modules.pop("field_defs", None)
    return compute, defs


v1, v1_defs = _load_v1()


def _load_local_defs():
    spec = importlib.util.spec_from_file_location("fin_daily_v2_field_defs", SCRIPT_DIR / "field_defs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fin_daily_v2_field_defs"] = module
    spec.loader.exec_module(module)
    return module


defs = _load_local_defs()
ASSET_VOL_QUARTERS = defs.ASSET_VOL_QUARTERS
BATCH_NAME = defs.BATCH_NAME
DAILY_DIR = defs.DAILY_DIR
FEATURE_NAMES = defs.FEATURE_NAMES
FIN_ROOT = defs.FIN_ROOT
META_DIR = defs.META_DIR
ONE_D_ROOT = defs.ONE_D_ROOT


def _sue_item(inc_items: pd.DataFrame, out_code: pd.Series, rp: pd.Series, item: str) -> np.ndarray:
    """SUE = u(P) / std(u(P-1)..u(P-8)); u(q) = sq(item,q) - sq(item, yoy q)."""
    column = f"{item}_sq"
    if inc_items.empty or column not in inc_items.columns:
        return np.full(len(out_code), np.nan)
    sq = pd.Series(
        inc_items[column].to_numpy(),
        index=pd.MultiIndex.from_arrays([inc_items["code"], inc_items["rp"]]),
    )

    def sq_at(codes: pd.Series, rps: pd.Series) -> np.ndarray:
        return sq.reindex(pd.MultiIndex.from_arrays([codes.to_numpy(), rps.to_numpy()])).to_numpy()

    def u_at(rps: pd.Series) -> np.ndarray:
        return sq_at(out_code, rps) - sq_at(out_code, v1._map_period(rps, v1_defs.yoy_period))

    u_now = u_at(rp)
    hist = []
    cursor = rp.copy()
    for _ in range(8):
        cursor = v1._map_period(cursor, v1_defs.prev_period)
        hist.append(u_at(cursor))
    stack = np.vstack(hist)
    ok = np.isfinite(stack).all(axis=0)
    sigma = np.full(stack.shape[1], np.nan)
    if ok.any():
        sigma[ok] = np.std(stack[:, ok], axis=0, ddof=1)
    good = np.isfinite(u_now) & np.isfinite(sigma) & (sigma > v1_defs.EPS)
    out = np.full(len(out_code), np.nan)
    out[good] = u_now[good] / sigma[good]
    return out


def _stack_std(rows: list[pd.Series]) -> np.ndarray:
    stack = np.vstack([row.to_numpy(dtype="float64") for row in rows])
    ok = np.isfinite(stack).all(axis=0)
    out = np.full(stack.shape[1], np.nan)
    if ok.any():
        out[ok] = np.std(stack[:, ok], axis=0, ddof=1)
    return out


def compute_fields_asof(
    panels: dict[str, pd.DataFrame],
    day: str,
    prices: pd.DataFrame,
    industry: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Raw ratios only. `industry` is accepted and ignored so the CLI matches v1."""
    del industry
    income = panels["income"]
    cash = panels["cash"]
    balance = panels["balance"]

    inc1 = v1._asof_latest(income, day, "1")
    inc2 = v1._asof_latest(income, day, "2")
    inc_items = v1._item_frames(inc1, inc2, v1_defs.INCOME_ITEMS)
    for item in v1_defs.INCOME_ITEMS:
        v1._add_true_ttm(inc_items, item)

    codes = prices["code"].drop_duplicates().sort_values().reset_index(drop=True)
    out = pd.DataFrame({"code": codes})
    oc = out["code"]
    rp = v1._current_period(inc1, oc)
    rp_ly = v1._map_period(rp, v1_defs.yoy_period)
    rp_prev = v1._map_period(rp, v1_defs.prev_period)

    bs1 = v1._asof_latest(balance, day, "1")
    rp_bs = v1._current_period(bs1, oc)
    rp_bs_ly = v1._map_period(rp_bs, v1_defs.yoy_period)

    def inc_ttm(item: str, rps: pd.Series) -> pd.Series:
        return v1._lookup(inc_items, f"{item}_ttm_true", oc, rps)

    def inc_sq(item: str, rps: pd.Series) -> pd.Series:
        return v1._lookup(inc_items, f"{item}_sq", oc, rps)

    def bs_at(col: str, rps: pd.Series) -> pd.Series:
        return v1._lookup(bs1, col, oc, rps)

    def avg_pair(now: pd.Series, prev: pd.Series) -> pd.Series:
        return ((now + prev) / 2.0).where(now.notna() & prev.notna() & ((now + prev) / 2.0 > 0))

    def roe_at(rps: pd.Series) -> pd.Series:
        rps_ly = v1._map_period(rps, v1_defs.yoy_period)
        avg_eq = avg_pair(
            bs_at("TOT_SHARE_EQUITY_EXCL_MIN_INT", rps),
            bs_at("TOT_SHARE_EQUITY_EXCL_MIN_INT", rps_ly),
        )
        return v1._safe_div(inc_ttm("np_parent", rps), avg_eq)

    def gpm_at(rps: pd.Series) -> pd.Series:
        sales = inc_ttm("sales", rps)
        cogs = inc_ttm("cogs", rps)
        gross = (sales - cogs).where(sales.notna() & cogs.notna())
        return v1._safe_div(gross, sales.where(sales > 0))

    def ato_at(rps: pd.Series) -> pd.Series:
        rps_ly = v1._map_period(rps, v1_defs.yoy_period)
        avg_ta = avg_pair(bs_at("TOTAL_ASSETS", rps), bs_at("TOTAL_ASSETS", rps_ly))
        sales = inc_ttm("sales", rps)
        return v1._safe_div(sales.where(sales > 0), avg_ta)

    def gross_at(rps: pd.Series) -> pd.Series:
        sales = inc_ttm("sales", rps)
        cogs = inc_ttm("cogs", rps)
        return (sales - cogs).where(sales.notna() & cogs.notna())

    def sq_yoy(item: str, rps: pd.Series) -> pd.Series:
        return v1._growth(inc_sq(item, rps), inc_sq(item, v1._map_period(rps, v1_defs.yoy_period)))

    def asset_yoy_at(rps: pd.Series) -> pd.Series:
        return v1._growth(
            bs_at("TOTAL_ASSETS", rps),
            bs_at("TOTAL_ASSETS", v1._map_period(rps, v1_defs.yoy_period)),
        )

    ttm_np = inc_ttm("np_parent", rp)
    ttm_sales = inc_ttm("sales", rp)
    ttm_ded = inc_ttm("np_deducted", rp)
    out["f_npm"] = v1._safe_div(ttm_np, ttm_sales.where(ttm_sales > 0)).to_numpy()
    out["f_roe_chg"] = v1._growth(roe_at(rp), roe_at(rp_ly)).to_numpy()
    out["f_gpm_chg"] = v1._growth(gpm_at(rp), gpm_at(rp_ly)).to_numpy()
    out["f_ato_chg"] = v1._growth(ato_at(rp), ato_at(rp_ly)).to_numpy()
    out["f_gp_yoy"] = v1._growth(gross_at(rp), gross_at(rp_ly)).to_numpy()

    eq_bs = bs_at("TOT_SHARE_EQUITY_EXCL_MIN_INT", rp_bs)
    out["f_eq_yoy"] = v1._growth(eq_bs, bs_at("TOT_SHARE_EQUITY_EXCL_MIN_INT", rp_bs_ly)).to_numpy()
    ta_bs = bs_at("TOTAL_ASSETS", rp_bs)
    tl = bs_at("TOTAL_LIAB", rp_bs)
    da_now = v1._safe_div(tl, ta_bs.where(ta_bs > 0))
    da_ly = v1._safe_div(
        bs_at("TOTAL_LIAB", rp_bs_ly),
        bs_at("TOTAL_ASSETS", rp_bs_ly).where(bs_at("TOTAL_ASSETS", rp_bs_ly) > 0),
    )
    out["f_da_chg"] = v1._growth(da_now, da_ly).to_numpy()

    comp = bs_at("COMP_TYPE_CODE", rp_bs)
    is_ind = comp == 1
    ibd_parts = [bs_at(col, rp_bs).to_numpy() for col in v1_defs.IBD_COLS]
    ibd_mat = np.vstack(ibd_parts)
    ibd_all_nan = np.isnan(ibd_mat).all(axis=0)
    ibd = np.where(ibd_all_nan, np.nan, np.nansum(ibd_mat, axis=0))
    ibd_s = pd.Series(ibd, index=out.index, dtype="float64").where(is_ind)
    out["f_ibd_ta"] = v1._safe_div(ibd_s, ta_bs.where(ta_bs > 0)).to_numpy()

    out["f_nr_share"] = v1._safe_div(ttm_np - ttm_ded, ttm_np.abs()).to_numpy()
    out["f_np_sq_yoy_acc"] = (sq_yoy("np_parent", rp) - sq_yoy("np_parent", rp_prev)).to_numpy()
    out["f_np_ded_sq_yoy_acc"] = (sq_yoy("np_deducted", rp) - sq_yoy("np_deducted", rp_prev)).to_numpy()
    out["f_sue_rev"] = _sue_item(inc_items, oc, rp, "rev")
    out["f_sue_np_ded"] = _sue_item(inc_items, oc, rp, "np_deducted")

    cursor = rp.copy()
    asset_yoys = []
    for _ in range(ASSET_VOL_QUARTERS):
        asset_yoys.append(asset_yoy_at(cursor))
        cursor = v1._map_period(cursor, v1_defs.prev_period)
    out["f_asset_yoy_vol"] = _stack_std(asset_yoys)

    result = out[["code", *FEATURE_NAMES]].copy()
    result["code"] = result["code"].astype(str)
    for col in FEATURE_NAMES:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype("float64")
    return result.sort_values("code").reset_index(drop=True)


def update_feature_metadata(meta_dir: Path, start: str, end: str, n_stocks: int | None, n_days: int) -> None:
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
            "source_v1": "financial/daily_v1",
            "feature_names": FEATURE_NAMES,
            "start": start,
            "end": end,
            "n_stocks": n_stocks,
            "n_days": n_days,
            "lookback_days": {"maximum": 0},
            "date_semantics": "source_day",
            "n_fields": len(FEATURE_NAMES),
            "size_neutral": False,
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute daily_v2 financial ratio fields")
    parser.add_argument("--fin-root", default=FIN_ROOT)
    parser.add_argument("--one-d-root", default=ONE_D_ROOT)
    parser.add_argument("--output-root", default=DAILY_DIR)
    dates = parser.add_mutually_exclusive_group(required=True)
    dates.add_argument("--date", help="single source day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", help="inclusive start date")
    parser.add_argument("--end", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--symbols", default=None)
    args = parser.parse_args(argv)

    fin_root = Path(args.fin_root)
    one_d_root = Path(args.one_d_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    symbols = v1.parse_symbols(args.symbols)

    all_days = v1.list_1d_days(one_d_root)
    if not all_days:
        raise FileNotFoundError(f"no 1d daily panels under {one_d_root}")
    if args.date:
        start = end = v1.parse_yyyymmdd(args.date)
    else:
        start = v1.parse_yyyymmdd(args.start or v1_defs.DEFAULT_START)
        end = v1.parse_yyyymmdd(args.end) if args.end else all_days[-1]
    target_days = [day for day in all_days if start <= day <= end]
    if not target_days:
        raise FileNotFoundError(f"no 1d days in [{start}, {end}]")

    print(f"[load] financial Layer-0 under {fin_root}", flush=True)
    panels = v1.load_panels(fin_root, symbols)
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
            raise FileExistsError(f"{output_path} already exists; use --overwrite or --skip-existing")
        prices = v1.load_1d_prices(one_d_root, day, symbols)
        if prices.empty:
            print(f"[skip] {day} empty 1d panel")
            continue
        fields = compute_fields_asof(panels, day, prices)
        fields.to_feather(output_path)
        written += 1
        stock_counts.append(int(fields["code"].nunique()))
        print(f"[write] {day} rows={len(fields)} -> {output_path}", flush=True)

    n_stocks = max(stock_counts) if stock_counts else None
    output_days = v1.list_output_days(output_root)
    meta_start = pd.Timestamp(output_days[0]).strftime("%Y-%m-%d") if output_days else pd.Timestamp(start).strftime("%Y-%m-%d")
    meta_end = pd.Timestamp(output_days[-1]).strftime("%Y-%m-%d") if output_days else pd.Timestamp(end).strftime("%Y-%m-%d")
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
