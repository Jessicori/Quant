#!/usr/bin/env python3
"""
Compute forward return labels.

  Signal day T (factor date)
  Execution day D = T+1
  Buy  D @ 13:00  -> proxy: 13:05 bar open

Variants:
  label_1  sell D+1 @ 09:30  -> y(D) = open(D+1) / p_entry(D) - 1
  label_2  已改走 label/compute_label_2.py（公式同旧：D/D+1 13:00 open，池含退市）

Label fea 与字段批次解耦。默认仍写 label/label_1/（field_defs.LABEL_DIR）。
label_2 写到 label/label_2/，规格写入 meta/label_2_spec.json（不覆盖 label_spec.json）。
复权/区间由 --batch 对应的 field_defs 决定（须与 daily 字段批次一致）。

5m parquet（BS_5m）缺失时，回退到 data/raw_data/5m/fea + 已缓存的 adjust_factors。

Usage:
  python3 compute_label.py --batch bs5m_v2
  python3 compute_label_2.py --smoke
  python3 compute_label_2.py --start 2021-01-04 --end 2026-09-10
  cd data/fields/bs5m_v2/scripts && python3 ../../../../label/compute_label.py
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd
from tqdm import tqdm

QUANT_ROOT = Path(__file__).resolve().parents[1]
FIELDS_ROOT = QUANT_ROOT / "data" / "fields"
LABEL_ROOT = Path(__file__).resolve().parent
LABEL_META_DIR = LABEL_ROOT / "meta"


def resolve_batch_scripts(batch: str | None) -> Path:
    if batch:
        scripts = FIELDS_ROOT / batch / "scripts"
        if not (scripts / "field_defs.py").exists():
            raise SystemExit(f"unknown batch: {batch} ({scripts})")
        return scripts
    cwd = Path.cwd()
    if (cwd / "field_defs.py").exists():
        return cwd
    raise SystemExit("pass --batch bs5m_v1|bs5m_v2, or run from a batch scripts/ directory")


ENTRY_HHMM = 1305
FIVE_M_FEA_DIR = QUANT_ROOT / "data" / "raw_data" / "5m" / "fea"
VALID_NAMES = ("label_1", "label_2", "label_3")
LABEL_SPECS = {
    "label_1": {
        "name": "ret_1300_buy_d1_open",
        "execution_day": "D",
        "signal_day": "D-1",
        "entry": "D 13:05 bar open (proxy for 13:00 buy)",
        "exit": "D+1 daily open (first AM 5m bar open, proxy for 9:30 sell)",
        "formula": "y(D) = open(D+1) / p_entry(D) - 1",
        "date_semantics": "date is the actual execution day",
        "column": "y",
        "holding_window": "D 13:00 → D+1 09:30",
    },
    "label_2": {
        "name": "ret_1300_buy_d1_1300",
        "execution_day": "D",
        "signal_day": "D-1",
        "entry": "D 13:05 bar open (proxy for 13:00 buy)",
        "exit": "D+1 13:05 bar open (proxy for 13:00 sell)",
        "formula": "y(D) = p_entry(D+1) / p_entry(D) - 1",
        "date_semantics": "date is the actual execution day",
        "column": "y",
        "holding_window": "D 13:00 → D+1 13:00 (one full trading day)",
    },
}
LABEL_SPEC = LABEL_SPECS["label_1"]


def _hhmm(time_val) -> int:
    s = str(time_val)
    return int(s[8:12]) if len(s) >= 12 else int(s[-4:])


def fetch_trade_calendar(start: str, end: str) -> list[str]:
    cache = LABEL_META_DIR / "trade_calendar.json"
    if cache.exists():
        obj = json.loads(cache.read_text())
        dates = obj.get("dates") or []
        # cache hit if stored window covers the requested range
        if dates and obj.get("start") <= start and obj.get("end") >= end:
            return [d for d in dates if start <= d <= end]

    from adjust import ensure_baostock_login, logout_baostock

    ensure_baostock_login()
    rs = bs.query_trade_dates(start_date=start, end_date=end)
    dates = []
    while rs.error_code == "0" and rs.next():
        row = rs.get_row_data()
        if row[1] == "1":
            dates.append(row[0])
    logout_baostock()
    LABEL_META_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"start": start, "end": end, "dates": dates}, ensure_ascii=False))
    return dates


def extract_label_prices(bars: pd.DataFrame) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame()

    df = bars.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["time"].map(_hhmm)
    df = df.sort_values(["date", "time"])

    rows = []
    for date, g in df.groupby("date", sort=True):
        g = g.sort_values("time")
        am = g[g["hhmm"] < 1200]
        entry = g[g["hhmm"] == ENTRY_HHMM]
        if entry.empty:
            pm = g[g["hhmm"] >= 1300]
            entry = pm.head(1)

        open_day = float(am["open"].iloc[0]) if len(am) else np.nan
        p_entry = float(entry["open"].iloc[0]) if len(entry) else np.nan
        if not np.isfinite(open_day) or open_day <= 0:
            open_day = np.nan
        if not np.isfinite(p_entry) or p_entry <= 0:
            p_entry = np.nan

        rows.append({"date": date, "open_day": open_day, "p_entry": p_entry})
    return pd.DataFrame(rows)


def _symbol_to_code(symbol: str) -> str:
    return "sz." + str(symbol).split(".")[-1]


def extract_label_prices_from_5m_day(bars: pd.DataFrame, date: str) -> pd.DataFrame:
    """One trading-day 5m table → (date, code, open_day, p_entry)."""
    if bars.empty:
        return pd.DataFrame()

    df = bars.copy()
    if "hhmm" not in df.columns:
        if "created_at" in df.columns:
            hhmm = pd.to_datetime(df["created_at"], utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%H%M")
            df["hhmm"] = pd.to_numeric(hhmm, errors="coerce")
        else:
            raise ValueError("need created_at or hhmm")
    if "code" not in df.columns:
        df["code"] = df["symbol"].map(_symbol_to_code)
    df = df.sort_values(["code", "hhmm"], kind="mergesort")

    open_day = df.loc[df["hhmm"] < 1200].groupby("code", sort=False)["open"].first()
    entry = df.loc[df["hhmm"] == ENTRY_HHMM].groupby("code", sort=False)["open"].first()
    pm = df.loc[df["hhmm"] >= 1300].groupby("code", sort=False)["open"].first()
    p_entry = entry.combine_first(pm)

    out = pd.DataFrame({"date": date, "code": pd.Index(df["code"].unique())})
    out["open_day"] = pd.to_numeric(out["code"].map(open_day), errors="coerce")
    out["p_entry"] = pd.to_numeric(out["code"].map(p_entry), errors="coerce")
    for col in ("open_day", "p_entry"):
        bad = (~np.isfinite(out[col])) | (out[col] <= 0)
        out.loc[bad, col] = np.nan
    return out


def extract_label_prices_from_5m_path(fp: Path) -> pd.DataFrame:
    """Read one sz_daily_YYYYMMDD.fea via pyarrow (no pandas timestamp conversion)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.ipc as ipc

    day = fp.stem.split("_")[-1]
    date = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    with pa.memory_map(str(fp), "r") as src:
        table = ipc.open_file(src).read_all().select(["symbol", "open", "created_at"])
    hhmm = pc.cast(pc.strftime(table["created_at"], format="%H%M"), pa.int32())
    keep = pc.or_(pc.less(hhmm, 1200), pc.greater_equal(hhmm, 1300))
    table = (
        table.select(["symbol", "open"])
        .append_column("hhmm", hhmm)
        .filter(keep)
    )
    df = table.to_pandas()
    return extract_label_prices_from_5m_day(df, date)


def _ref_factor_value(factors: pd.DataFrame, factor_col: str, ref_date: str, listing_date: str | None) -> float:
    f = factors.sort_values("date")
    ref_rows = f[f["date"] <= ref_date]
    if len(ref_rows):
        v = float(ref_rows[factor_col].iloc[-1])
    else:
        first_factor_date = str(f["date"].iloc[0])
        anchor = listing_date or first_factor_date
        if listing_date is not None and listing_date < first_factor_date:
            anchor = first_factor_date
        anchor_rows = f[f["date"] <= anchor]
        v = float(anchor_rows[factor_col].iloc[-1]) if len(anchor_rows) else float(f[factor_col].iloc[0])
    return v if v != 0 else 1.0


def apply_cached_adjust(
    panel: pd.DataFrame,
    factor_dir: Path,
    factor_col: str,
    ref_date: str,
) -> pd.DataFrame:
    """Forward/backward adjust daily open_day / p_entry using cached Baostock factors."""
    if panel.empty:
        return panel

    factor_rows: list[dict] = []
    for path in factor_dir.glob("sz_*.json"):
        code = path.stem.replace("_", ".", 1)
        raw = path.read_text()
        try:
            recs = json.loads(raw)
        except json.JSONDecodeError:
            recs, _ = json.JSONDecoder().raw_decode(raw)
        for rec in recs:
            factor_rows.append(
                {
                    "code": code,
                    "date": rec["date"],
                    factor_col: rec.get(factor_col),
                }
            )
    if not factor_rows:
        return panel

    factors = pd.DataFrame(factor_rows)
    factors["date"] = pd.to_datetime(factors["date"]).dt.strftime("%Y-%m-%d")
    factors[factor_col] = pd.to_numeric(factors[factor_col], errors="coerce")
    factors = factors.dropna(subset=[factor_col]).sort_values(["code", "date"])

    listing = panel.groupby("code")["date"].min()
    refs: dict[str, float] = {}
    for code, g in factors.groupby("code", sort=False):
        refs[str(code)] = _ref_factor_value(g, factor_col, ref_date, listing.get(code))

    out = panel.sort_values(["code", "date"]).copy()
    merged = out.merge(factors[["code", "date", factor_col]], on=["code", "date"], how="left")
    merged = merged.sort_values(["code", "date"])
    merged[factor_col] = merged.groupby("code", sort=False)[factor_col].ffill()
    merged[factor_col] = merged.groupby("code", sort=False)[factor_col].bfill().fillna(1.0)
    merged["ref"] = merged["code"].map(refs).fillna(1.0)
    ratio = merged[factor_col].to_numpy() / merged["ref"].to_numpy()
    for col in ("open_day", "p_entry"):
        merged[col] = merged[col].astype(float).to_numpy() * ratio
    return merged.drop(columns=[factor_col, "ref"])


def extract_price_panel_from_5m(
    start: str,
    end: str,
    factor_dir: Path | None,
    factor_col: str,
    ref_date: str,
    skip_adjust: bool,
    limit: int | None = None,
) -> pd.DataFrame:
    start_yyyymmdd = start.replace("-", "")
    end_yyyymmdd = end.replace("-", "")
    files = sorted(
        fp
        for fp in FIVE_M_FEA_DIR.glob("sz_daily_*.fea")
        if start_yyyymmdd <= fp.stem.split("_")[-1] <= end_yyyymmdd
    )
    if not files:
        raise RuntimeError(f"no 5m fea under {FIVE_M_FEA_DIR} in [{start}, {end}]")

    def _one(fp: Path) -> pd.DataFrame:
        return extract_label_prices_from_5m_path(fp)

    chunks: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_one, fp) for fp in files]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="label_prices_5m"):
            part = fut.result()
            if len(part):
                chunks.append(part)
    if not chunks:
        raise RuntimeError("no price rows extracted from 5m fea")

    panel = pd.concat(chunks, ignore_index=True)
    if limit:
        keep = sorted(panel["code"].unique())[:limit]
        panel = panel[panel["code"].isin(keep)].copy()
    if skip_adjust or factor_dir is None:
        return panel
    return apply_cached_adjust(panel, factor_dir, factor_col, ref_date)


def process_stock(parquet_path: Path, fetch_adj: bool) -> pd.DataFrame:
    from field_defs import BS5M_ROOT, COMPUTE_END, COMPUTE_START, FACTOR_FETCH_START
    from adjust import apply_adjust, fetch_adjust_factors

    code = parquet_path.stem
    if not code.startswith("sz."):
        code = "sz." + code.replace("_", ".", 1) if "_" in code else code

    bars = pd.read_parquet(parquet_path)
    if bars.empty:
        return pd.DataFrame()

    bars = bars[(bars["date"] >= COMPUTE_START[:10]) & (bars["date"] <= COMPUTE_END[:10])].copy()
    if bars.empty:
        return pd.DataFrame()

    if fetch_adj:
        factors = fetch_adjust_factors(code, FACTOR_FETCH_START, COMPUTE_END)
        bars = apply_adjust(bars, factors)

    prices = extract_label_prices(bars)
    if prices.empty:
        return pd.DataFrame()
    prices["code"] = code
    return prices


def build_labels(
    price_panel: pd.DataFrame,
    calendar: list[str],
    signal_dates: set[str] | None = None,
    variant: str = "label_1",
) -> pd.DataFrame:
    if variant not in VALID_NAMES:
        raise ValueError(f"unknown label variant: {variant}")
    if variant == "label_3":
        raise ValueError("label_3 请运行 label/compute_label_3.py")
    cal = list(calendar)
    pivot_open = price_panel.pivot(index="date", columns="code", values="open_day")
    pivot_entry = price_panel.pivot(index="date", columns="code", values="p_entry")

    records = []
    for i, t_date in enumerate(cal[:-2]):
        if signal_dates is not None and t_date not in signal_dates:
            continue
        t1 = cal[i + 1]
        t2 = cal[i + 2]
        if t1 not in pivot_entry.index:
            continue
        if variant == "label_2":
            if t2 not in pivot_entry.index:
                continue
            p_exit = pivot_entry.loc[t2]
        else:
            if t2 not in pivot_open.index:
                continue
            p_exit = pivot_open.loc[t2]
        p_entry = pivot_entry.loc[t1]
        y = p_exit / p_entry - 1.0
        y[(~np.isfinite(p_entry)) | (~np.isfinite(p_exit)) | (p_entry <= 0)] = np.nan
        df = pd.DataFrame({"code": y.index, "y": y.values})
        # Store the label under the actual execution day, not the signal day.
        df["date"] = t1
        records.append(df)

    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def refresh_label_spec(
    out_dir: Path,
    batch_name: str,
    adjust: str,
    compute_start: str,
    compute_end: str,
    variant: str = "label_1",
) -> dict:
    rows = []
    days = []
    for fp in sorted(out_dir.glob("*.fea")):
        df = pd.read_feather(fp)
        rows.append(df)
        days.append(fp.stem)
    if not rows:
        raise RuntimeError(f"no label fea under {out_dir}")
    all_labels = pd.concat(rows, ignore_index=True)
    return {
        **LABEL_SPECS[variant],
        "batch": batch_name,
        "start": min(days),
        "end": max(days),
        "n_label_days": int(len(rows)),
        "n_stocks": int(all_labels["code"].nunique()),
        "valid_rate": float(all_labels["y"].notna().mean()),
        "adjust": adjust,
        "label_dir": str(out_dir),
    }


def write_label_fea(labels: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for date, g in labels.groupby("date"):
        day = pd.to_datetime(date).strftime("%Y%m%d")
        g = g[["code", "y"]].sort_values("code").reset_index(drop=True)
        g.to_feather(out_dir / f"{day}.fea")


def _adjust_spec_text(method: str, ref_date: str) -> str:
    kind = "backAdjustFactor" if method == "backward" else "foreAdjustFactor"
    return f"baostock {kind} / ref({ref_date}); IPO→listing_first"


def _resolve_io(name: str, label_dir_default: str) -> tuple[Path, Path]:
    if name == "label_1":
        return Path(label_dir_default), LABEL_META_DIR / "label_spec.json"
    return LABEL_ROOT / name, LABEL_META_DIR / f"{name}_spec.json"


def main(
    batch: str | None,
    limit: int | None,
    skip_adjust: bool,
    year: int | None,
    name: str = "label_1",
    source: str = "auto",
) -> None:
    if name not in VALID_NAMES:
        raise SystemExit(f"--name must be one of {VALID_NAMES}")
    if name == "label_2":
        raise SystemExit(
            "label_2 请运行 label/compute_label_2.py（D/D+1 5m 13:00 open，含退市）"
        )
    if name == "label_3":
        raise SystemExit(
            "label_3 请运行 label/compute_label_3.py（T/T+21 5m 13:00 价比，停牌顺延）"
        )
    if source not in ("auto", "parquet", "5m_fea"):
        raise SystemExit("--source must be auto|parquet|5m_fea")

    batch_scripts = resolve_batch_scripts(batch)
    if str(batch_scripts) not in sys.path:
        sys.path.insert(0, str(batch_scripts))

    from field_defs import (
        ADJUST_METHOD,
        ADJUST_REF_DATE,
        BATCH_NAME,
        BS5M_ROOT,
        COMPUTE_END,
        COMPUTE_START,
        LABEL_DIR,
        META_DIR,
    )

    factor_col = "backAdjustFactor" if ADJUST_METHOD == "backward" else "foreAdjustFactor"
    factor_dir = Path(META_DIR) / "adjust_factors"
    adjust_text = _adjust_spec_text(ADJUST_METHOD, ADJUST_REF_DATE)

    calendar = fetch_trade_calendar(COMPUTE_START, COMPUTE_END)
    signal_dates: set[str] | None = None
    if year is not None:
        signal_dates = {d for d in calendar if d.startswith(str(year))}
        if not signal_dates:
            raise SystemExit(f"no signal dates for year={year} in [{COMPUTE_START}, {COMPUTE_END}]")
        print(f"batch={BATCH_NAME} name={name} year={year}: {len(signal_dates)} signal days to write")
    else:
        print(f"batch={BATCH_NAME} name={name} calendar: {len(calendar)} days [{calendar[0]} .. {calendar[-1]}]")

    bs_root = Path(BS5M_ROOT)
    parquet_files = sorted(bs_root.glob("sz.*.parquet"))
    use_5m = source == "5m_fea" or (source == "auto" and not parquet_files)
    if source == "parquet" and not parquet_files:
        raise SystemExit(f"no parquet under {bs_root}")

    if use_5m:
        print(f"price source: 5m fea ({FIVE_M_FEA_DIR}) + cached factors ({factor_dir})")
        price_panel = extract_price_panel_from_5m(
            COMPUTE_START,
            COMPUTE_END,
            factor_dir=None if skip_adjust else factor_dir,
            factor_col=factor_col,
            ref_date=ADJUST_REF_DATE,
            skip_adjust=skip_adjust,
            limit=limit,
        )
    else:
        from adjust import adjust_spec_text, ensure_baostock_login, logout_baostock

        adjust_text = adjust_spec_text()
        files = parquet_files[:limit] if limit else parquet_files
        fetch_adj = not skip_adjust
        if fetch_adj:
            ensure_baostock_login()
        chunks: list[pd.DataFrame] = []
        try:
            for fp in tqdm(files, desc="label_prices"):
                df = process_stock(fp, fetch_adj=fetch_adj)
                if len(df):
                    chunks.append(df)
        finally:
            if fetch_adj:
                logout_baostock()
        if not chunks:
            raise RuntimeError("no price rows extracted")
        price_panel = pd.concat(chunks, ignore_index=True)

    labels = build_labels(price_panel, calendar, signal_dates=signal_dates, variant=name)
    if year is None:
        labels = labels[(labels["date"] >= COMPUTE_START) & (labels["date"] <= COMPUTE_END)]

    out_dir, spec_path = _resolve_io(name, LABEL_DIR)
    write_label_fea(labels, out_dir)

    meta = refresh_label_spec(
        out_dir, BATCH_NAME, adjust_text, COMPUTE_START, COMPUTE_END, variant=name
    )
    LABEL_META_DIR.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    scope = f"year={year}" if year is not None else "full"
    print(
        f"done ({scope}): wrote {labels['date'].nunique()} days, "
        f"valid y rate {labels['y'].notna().mean():.2%} (all-days valid {meta['valid_rate']:.2%}) -> {out_dir}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=str, default=None, help="field batch, e.g. bs5m_v1 bs5m_v2")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--year", type=int, default=None, help="only (re)write label fea for this signal year, e.g. 2025")
    parser.add_argument("--skip-adjust", action="store_true")
    parser.add_argument("--name", type=str, default="label_1", choices=list(VALID_NAMES), help="label_1; label_2/label_3 have their own scripts")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "parquet", "5m_fea"])
    args = parser.parse_args()
    main(
        batch=args.batch,
        limit=args.limit,
        skip_adjust=args.skip_adjust,
        year=args.year,
        name=args.name,
        source=args.source,
    )
