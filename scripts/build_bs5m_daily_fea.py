#!/usr/bin/env python3
"""把 Baostock 逐股 5 分钟 parquet 转成与 tick 相同约定的每日 fea。

输入:  data/BS_5m/sz.{code}.parquet
输出:  data/raw_data_old/5m/fea/sz_daily_{YYYYMMDD}.fea

列:
  symbol      sz.000001 -> SZSE.000001  (large_string)
  open/high/low/close   float64
  volume      int64     该 5 分钟成交量（非累计）
  amount      float64   该 5 分钟成交额
  created_at  由 Baostock time 解析，等于 bar 结束时刻 eob
              timestamp[us, tz=+08:00]

排序: (symbol, created_at)；压缩: zstd。不含 frequency/pre_close/position。

示例:
  python3 scripts/build_bs5m_daily_fea.py
  python3 scripts/build_bs5m_daily_fea.py --year 2025 --skip-existing
  python3 scripts/build_bs5m_daily_fea.py --date 2025-12-31
  python3 scripts/build_bs5m_daily_fea.py --verify-only
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.feather as feather
import pyarrow.parquet as pq
import pytz
from tqdm import tqdm


def _tqdm(it, **kwargs):
    kwargs.setdefault("mininterval", 5.0)
    return tqdm(it, **kwargs)


_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent

SRC_DIR = _PROJECT_ROOT / "data" / "BS_5m"
OUT_DIR = _PROJECT_ROOT / "data" / "raw_data_old" / "5m" / "fea"
TMP_DIR = _PROJECT_ROOT / "data" / "raw_data_old" / "5m" / ".tmp_bs5m_fea"
META_DIR = OUT_DIR / "_meta"

TZ_SH = pytz.FixedOffset(480)
FEATHER_COMPRESSION = "zstd"
FEA_COLUMNS: List[str] = [
    "symbol", "open", "high", "low", "close", "volume", "amount", "created_at",
]
_INT_COLS = {"volume"}
_FLOAT_COLS = {"open", "high", "low", "close", "amount"}
STOCK_BATCH_SIZE = 120
VERIFY_STOCKS_DEFAULT = 25
RNG_SEED = 20260813


def to_gm_symbol(code: str) -> str:
    code = str(code).strip()
    if code.lower().startswith("sz."):
        return "SZSE." + code.split(".", 1)[1]
    if code.lower().startswith("sh."):
        return "SHSE." + code.split(".", 1)[1]
    raise ValueError(f"unsupported code: {code}")


def parse_yyyymmdd(value: str) -> str:
    s = value.strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"invalid date: {value}")
    return s


def list_src_files(src_dir: Path) -> List[Path]:
    files = sorted(src_dir.glob("sz.*.parquet"))
    if not files:
        raise FileNotFoundError(f"no sz.*.parquet under {src_dir}")
    return files


def transform_stock_df(
    df: pd.DataFrame,
    *,
    year: Optional[int] = None,
    dates: Optional[Set[str]] = None,
) -> pd.DataFrame:
    """Baostock 逐股表 -> 每日 fea 行（可含多日）。空结果返回空表。"""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=FEA_COLUMNS + ["d"])
    need = {"date", "time", "code", "open", "high", "low", "close", "volume", "amount"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    out = df.loc[:, list(need)].copy()
    out["d"] = out["date"].astype(str).str.replace("-", "", regex=False)
    if year is not None:
        out = out[out["d"].str.startswith(str(year))]
    if dates is not None:
        out = out[out["d"].isin(dates)]
    if out.empty:
        return pd.DataFrame(columns=FEA_COLUMNS + ["d"])

    time_s = out["time"].astype(str)
    if (time_s.str.len() != 17).any():
        bad = time_s[time_s.str.len() != 17].head(3).tolist()
        raise ValueError(f"unexpected time length: {bad}")
    if (time_s.str[14:] != "000").any():
        bad = time_s[time_s.str[14:] != "000"].head(3).tolist()
        raise ValueError(f"unexpected time millisecond suffix: {bad}")

    ts = pd.to_datetime(time_s.str[:14], format="%Y%m%d%H%M%S", utc=False)
    ts = ts.dt.tz_localize(TZ_SH)

    vol = pd.to_numeric(out["volume"], errors="coerce")
    if vol.isna().any():
        raise ValueError("NaN in volume")
    if (vol % 1 != 0).any():
        raise ValueError("non-integer volume")

    codes = out["code"].astype(str).unique()
    if len(codes) != 1:
        raise ValueError(f"mixed codes in one parquet: {codes[:5]}")

    result = pd.DataFrame({
        "symbol": to_gm_symbol(codes[0]),
        "open": pd.to_numeric(out["open"], errors="coerce").astype("float64"),
        "high": pd.to_numeric(out["high"], errors="coerce").astype("float64"),
        "low": pd.to_numeric(out["low"], errors="coerce").astype("float64"),
        "close": pd.to_numeric(out["close"], errors="coerce").astype("float64"),
        "volume": vol.astype("int64"),
        "amount": pd.to_numeric(out["amount"], errors="coerce").astype("float64"),
        "created_at": ts,
        "d": out["d"].astype(str).values,
    })
    for c in _FLOAT_COLS:
        if result[c].isna().any():
            raise ValueError(f"NaN in {c}")
    return result.reset_index(drop=True)


_PARQUET_COLS = ["date", "time", "code", "open", "high", "low", "close", "volume", "amount"]


def load_transform_path(
    path: Path,
    *,
    year: Optional[int] = None,
    dates: Optional[Set[str]] = None,
) -> pd.DataFrame:
    return transform_stock_df(
        pd.read_parquet(path, columns=_PARQUET_COLS),
        year=year,
        dates=dates,
    )


def fea_schema() -> pa.Schema:
    fields: List[Tuple[str, pa.DataType]] = []
    for col in FEA_COLUMNS:
        if col == "symbol":
            fields.append((col, pa.large_string()))
        elif col == "created_at":
            fields.append((col, pa.timestamp("us", tz="+08:00")))
        elif col in _INT_COLS:
            fields.append((col, pa.int64()))
        else:
            fields.append((col, pa.float64()))
    return pa.schema(fields)


def write_fea(df: pd.DataFrame, output: Path) -> None:
    out_df = df[FEA_COLUMNS].sort_values(["symbol", "created_at"]).reset_index(drop=True)
    arrays = {}
    for col in FEA_COLUMNS:
        if col == "created_at":
            arrays[col] = pa.Array.from_pandas(out_df[col]).cast(pa.timestamp("us", tz="+08:00"))
        elif col == "symbol":
            arrays[col] = pa.array(out_df[col].astype(str).tolist(), type=pa.large_string())
        elif col in _INT_COLS:
            arrays[col] = pa.array(out_df[col].astype("int64"), type=pa.int64())
        else:
            arrays[col] = pa.array(out_df[col].astype("float64"), type=pa.float64())
    table = pa.table(arrays, schema=fea_schema())
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".fea.tmp")
    if tmp.exists():
        tmp.unlink()
    feather.write_feather(table, tmp, compression=FEATHER_COMPRESSION)
    tmp.replace(output)


def _sum_as_int(values, scale: int) -> int:
    """逐元素四舍五入后再求和，避免跨股票累加顺序造成的浮点误差。"""
    arr = np.asarray(values, dtype=np.float64)
    return int(np.round(arr * scale).sum())


def day_aggregates(df: pd.DataFrame) -> Dict[str, float]:
    return {
        "n_rows": int(len(df)),
        "n_symbols": int(df["symbol"].nunique()),
        "volume_sum": int(df["volume"].sum()),
        "amount_cents": _sum_as_int(df["amount"], 100),
        "close_bp": _sum_as_int(df["close"], 10000),
        "open_bp": _sum_as_int(df["open"], 10000),
    }


def _agg_close(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    return {
        "n_rows": int(a["n_rows"] + b["n_rows"]),
        "n_symbols": int(a.get("n_symbols", 0) + b.get("n_symbols", 0)),
        "volume_sum": int(a["volume_sum"] + b["volume_sum"]),
        "amount_cents": int(a["amount_cents"] + b["amount_cents"]),
        "close_bp": int(a["close_bp"] + b["close_bp"]),
        "open_bp": int(a["open_bp"] + b["open_bp"]),
    }


def _chunk_paths(files: Sequence[Path], n: int) -> List[List[Path]]:
    n = max(1, int(n))
    chunks: List[List[Path]] = [[] for _ in range(n)]
    for i, path in enumerate(files):
        chunks[i % n].append(path)
    return [c for c in chunks if c]


def _df_to_staging_table(df: pd.DataFrame) -> pa.Table:
    schema = pa.schema([
        ("symbol", pa.large_string()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.int64()),
        ("amount", pa.float64()),
        ("created_at", pa.timestamp("us", tz="+08:00")),
        ("d", pa.string()),
    ])
    arrays = {
        "symbol": pa.array(df["symbol"].astype(str).tolist(), type=pa.large_string()),
        "open": pa.array(df["open"].astype("float64"), type=pa.float64()),
        "high": pa.array(df["high"].astype("float64"), type=pa.float64()),
        "low": pa.array(df["low"].astype("float64"), type=pa.float64()),
        "close": pa.array(df["close"].astype("float64"), type=pa.float64()),
        "volume": pa.array(df["volume"].astype("int64"), type=pa.int64()),
        "amount": pa.array(df["amount"].astype("float64"), type=pa.float64()),
        "created_at": pa.Array.from_pandas(df["created_at"]).cast(pa.timestamp("us", tz="+08:00")),
        "d": pa.array(df["d"].astype(str).tolist(), type=pa.string()),
    }
    return pa.table(arrays, schema=schema)


def _mp_write_chunk(
    payload: Tuple[List[str], str, Optional[int], Optional[Tuple[str, ...]], Tuple[str, ...]],
) -> Tuple[str, int, int]:
    paths, out_path, year, dates_t, skip_t = payload
    dates = set(dates_t) if dates_t is not None else None
    skip = set(skip_t)
    writer: Optional[pq.ParquetWriter] = None
    n_rows = 0
    n_empty = 0
    try:
        for path_s in paths:
            df = load_transform_path(Path(path_s), year=year, dates=dates)
            if skip and not df.empty:
                df = df[~df["d"].isin(skip)]
            if df.empty:
                n_empty += 1
                continue
            table = _df_to_staging_table(df)
            if writer is None:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            writer.write_table(table)
            n_rows += table.num_rows
    finally:
        if writer is not None:
            writer.close()
    return out_path, n_rows, n_empty


def convert(
    src_dir: Path,
    out_dir: Path,
    tmp_dir: Path,
    *,
    year: Optional[int] = None,
    dates: Optional[Set[str]] = None,
    skip_existing: bool = False,
    batch_size: int = STOCK_BATCH_SIZE,
    workers: int = 1,
) -> Dict[str, Dict[str, float]]:
    import pyarrow.compute as pc
    from multiprocessing import Pool

    files = list_src_files(src_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    skip_dates: Set[str] = set()
    if skip_existing:
        for p in out_dir.glob("sz_daily_*.fea"):
            skip_dates.add(p.stem.replace("sz_daily_", ""))
        if dates is not None:
            dates = {d for d in dates if d not in skip_dates}
            if not dates:
                print("[convert] all requested dates already exist")
                return {}
        print(f"[convert] skip-existing: {len(skip_dates)} fea already on disk")

    n_workers = max(1, int(workers))
    dates_t = tuple(sorted(dates)) if dates is not None else None
    skip_t = tuple(sorted(skip_dates))
    chunks = _chunk_paths(files, n_workers)
    payloads = [
        ([str(p) for p in chunk], str(tmp_dir / f"chunk-{i:02d}.parquet"), year, dates_t, skip_t)
        for i, chunk in enumerate(chunks)
    ]

    if n_workers == 1:
        results = [_mp_write_chunk(payloads[0])] if payloads else []
    else:
        with Pool(processes=n_workers) as pool:
            results = list(_tqdm(
                pool.imap(_mp_write_chunk, payloads),
                total=len(payloads),
                desc="chunk parquet",
            ))

    n_rows = sum(r[1] for r in results)
    n_empty = sum(r[2] for r in results)
    chunk_files = [Path(r[0]) for r in results if r[1] > 0]
    print(f"[convert] stocks={len(files)} staging_rows={n_rows} empty={n_empty} chunks={len(chunk_files)}")
    if not chunk_files:
        raise RuntimeError("no rows written to staging parquet")

    dataset = ds.dataset([str(p) for p in chunk_files], format="parquet")
    if year is not None:
        years_found = {year}
    elif dates is not None:
        years_found = {int(d[:4]) for d in dates}
    else:
        years_found = set()
        for f in chunk_files:
            col = pq.read_table(f, columns=["d"]).column("d")
            years_found.update(int(y) for y in pc.utf8_slice_codeunits(col, 0, 4).unique().to_pylist())

    stats: Dict[str, Dict[str, float]] = {}
    for y in sorted(years_found):
        lo, hi = f"{y}0101", f"{y}1231"
        table = dataset.to_table(filter=(ds.field("d") >= lo) & (ds.field("d") <= hi))
        if table.num_rows == 0:
            continue
        df = table.to_pandas()
        print(f"[convert] year={y} rows={len(df)}")
        for day, g in _tqdm(df.groupby("d", sort=True), desc=f"write {y}", unit="day"):
            day_s = str(day)
            if skip_dates and day_s in skip_dates:
                continue
            write_fea(g, out_dir / f"sz_daily_{day_s}.fea")
            stats[day_s] = day_aggregates(g)
        del df, table

    shutil.rmtree(tmp_dir, ignore_errors=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    stats_path = META_DIR / "convert_stats.json"
    payload = {k: stats[k] for k in sorted(stats)}
    if stats_path.exists() and (skip_existing or year is not None or dates is not None):
        old = json.loads(stats_path.read_text())
        old.update(payload)
        payload = {k: old[k] for k in sorted(old)}
    stats_path.write_text(json.dumps(payload, indent=2))
    print(f"[convert] wrote {len(stats)} daily fea files")
    return stats


def read_fea(path: Path) -> pd.DataFrame:
    return feather.read_feather(path)


def verify_fea_file(path: Path) -> None:
    table = feather.read_table(path)
    schema = table.schema
    expect = fea_schema()
    if list(schema.names) != list(expect.names):
        raise AssertionError(f"{path.name} columns {schema.names} != {expect.names}")
    for name, typ in zip(expect.names, expect.types):
        got = schema.field(name).type
        if got != typ:
            raise AssertionError(f"{path.name} {name} type {got} != {typ}")
    df = table.to_pandas()
    if df.empty:
        raise AssertionError(f"{path.name} is empty")
    ordered = df.sort_values(["symbol", "created_at"]).reset_index(drop=True)
    if not df[["symbol", "created_at"]].equals(ordered[["symbol", "created_at"]]):
        raise AssertionError(f"{path.name} not sorted by (symbol, created_at)")
    dup = df.duplicated(["symbol", "created_at"]).sum()
    if dup:
        raise AssertionError(f"{path.name} duplicate (symbol, created_at): {dup}")
    ts = pd.to_datetime(df["created_at"], utc=False)
    if getattr(ts.dt, "tz", None) is None:
        raise AssertionError(f"{path.name} created_at has no tz")
    offset = ts.dt.tz.utcoffset(None) if hasattr(ts.dt.tz, "utcoffset") else None
    if offset is not None and offset.total_seconds() != 8 * 3600:
        raise AssertionError(f"{path.name} tz offset {offset} != +08:00")


def _pick_verify_stocks(files: Sequence[Path], n: int) -> List[Path]:
    by_stem = {p.stem: p for p in files}
    chosen: List[Path] = []
    for stem in ("sz.000001", "sz.000002", "sz.300001", "sz.301687"):
        if stem in by_stem:
            chosen.append(by_stem[stem])
    rng = random.Random(RNG_SEED)
    rest = [p for p in files if p not in chosen]
    rng.shuffle(rest)
    for p in rest:
        if len(chosen) >= n:
            break
        chosen.append(p)
    seen = set()
    out: List[Path] = []
    for p in chosen:
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def _mp_stock_day_stats(
    payload: Tuple[str, Optional[int], Optional[Tuple[str, ...]]],
) -> Dict[str, Dict[str, float]]:
    path_s, year, dates_t = payload
    dates = set(dates_t) if dates_t is not None else None
    part = load_transform_path(Path(path_s), year=year, dates=dates)
    if part.empty:
        return {}
    tmp = pd.DataFrame({
        "d": part["d"].astype(str).to_numpy(),
        "n_rows": np.ones(len(part), dtype=np.int64),
        "volume": part["volume"].to_numpy(),
        "amount_cents": np.round(part["amount"].to_numpy(dtype=np.float64) * 100),
        "close_bp": np.round(part["close"].to_numpy(dtype=np.float64) * 10000),
        "open_bp": np.round(part["open"].to_numpy(dtype=np.float64) * 10000),
    })
    gb = tmp.groupby("d", sort=False).agg(
        n_rows=("n_rows", "sum"),
        volume_sum=("volume", "sum"),
        amount_cents=("amount_cents", "sum"),
        close_bp=("close_bp", "sum"),
        open_bp=("open_bp", "sum"),
    )
    out: Dict[str, Dict[str, float]] = {}
    for d, row in gb.iterrows():
        out[str(d)] = {
            "n_rows": int(row.n_rows),
            "n_symbols": 1,
            "volume_sum": int(row.volume_sum),
            "amount_cents": int(row.amount_cents),
            "close_bp": int(row.close_bp),
            "open_bp": int(row.open_bp),
        }
    return out


def verify(
    src_dir: Path,
    out_dir: Path,
    *,
    year: Optional[int] = None,
    dates: Optional[Set[str]] = None,
    n_stocks: int = VERIFY_STOCKS_DEFAULT,
    workers: int = 1,
) -> None:
    files = list_src_files(src_dir)
    fea_files = sorted(out_dir.glob("sz_daily_*.fea"))
    if dates is not None:
        fea_files = [p for p in fea_files if p.stem.replace("sz_daily_", "") in dates]
    if year is not None:
        fea_files = [p for p in fea_files if p.stem.replace("sz_daily_", "").startswith(str(year))]
    if not fea_files:
        raise FileNotFoundError(f"no fea under {out_dir}")

    print(f"[verify] schema/sort on {len(fea_files)} fea files")
    for path in _tqdm(fea_files, desc="schema", unit="fea"):
        verify_fea_file(path)

    print("[verify] re-scan parquet aggregates")
    src_stats: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"n_rows": 0, "n_symbols": 0, "volume_sum": 0,
                 "amount_cents": 0, "close_bp": 0, "open_bp": 0}
    )
    wanted_days = {p.stem.replace("sz_daily_", "") for p in fea_files}
    dates_for_load: Optional[Set[str]] = wanted_days if year is not None or dates is not None else None
    dates_t = tuple(sorted(dates_for_load)) if dates_for_load is not None else None
    payloads = [(str(p), year, dates_t) for p in files]
    n_workers = max(1, int(workers))
    if n_workers == 1:
        mapped = [_mp_stock_day_stats(x) for x in _tqdm(payloads, desc="agg parquet", unit="stk")]
    else:
        from multiprocessing import Pool
        with Pool(processes=n_workers) as pool:
            mapped = list(_tqdm(
                pool.imap(_mp_stock_day_stats, payloads, chunksize=8),
                total=len(payloads),
                desc="agg parquet",
                unit="stk",
            ))
    for one in mapped:
        for d, agg in one.items():
            src_stats[d] = _agg_close(src_stats[d], agg)

    print("[verify] compare daily aggregates")
    mismatches = []
    fea_days = set()
    for path in _tqdm(fea_files, desc="agg fea", unit="fea"):
        day = path.stem.replace("sz_daily_", "")
        fea_days.add(day)
        df = read_fea(path)
        got = day_aggregates(df)
        exp = src_stats.get(day)
        if exp is None:
            mismatches.append(f"{day}: fea exists but no parquet rows")
            continue
        for key in ("n_rows", "n_symbols", "volume_sum", "amount_cents", "close_bp", "open_bp"):
            if int(got[key]) != int(exp[key]):
                mismatches.append(f"{day} {key}: fea={got[key]} parquet={exp[key]}")
    extra_src = sorted(set(src_stats) - fea_days)
    if extra_src:
        mismatches.append(f"parquet days missing fea: {extra_src[:10]} ... n={len(extra_src)}")
    if mismatches:
        raise AssertionError("aggregate mismatch:\n" + "\n".join(mismatches[:40]))

    stock_paths = _pick_verify_stocks(files, n_stocks)
    print(f"[verify] exact row match for {len(stock_paths)} stocks")
    wanted_symbols = set()
    expected_by_day: Dict[str, Dict[str, pd.DataFrame]] = defaultdict(dict)
    for path in _tqdm(stock_paths, desc="load stocks", unit="stk"):
        part = load_transform_path(path, year=year, dates=wanted_days)
        if part.empty:
            continue
        wanted_symbols.add(part["symbol"].iloc[0])
        for d, g in part.groupby("d", sort=True):
            expected_by_day[str(d)][g["symbol"].iloc[0]] = (
                g[FEA_COLUMNS].sort_values("created_at").reset_index(drop=True)
            )

    n_checked_rows = 0
    for path in _tqdm(fea_files, desc="exact fea", unit="fea"):
        day = path.stem.replace("sz_daily_", "")
        if day not in expected_by_day:
            continue
        df = read_fea(path)
        sub = df[df["symbol"].isin(wanted_symbols)].copy()
        for symbol, exp in expected_by_day[day].items():
            got = sub[sub["symbol"] == symbol].sort_values("created_at").reset_index(drop=True)
            if len(got) != len(exp):
                raise AssertionError(
                    f"{day} {symbol} rows fea={len(got)} parquet={len(exp)}"
                )
            if got.empty:
                continue
            if not (got["symbol"] == exp["symbol"]).all():
                raise AssertionError(f"{day} {symbol} symbol mismatch")
            ts_got = pd.to_datetime(got["created_at"], utc=False)
            ts_exp = pd.to_datetime(exp["created_at"], utc=False)
            if not (ts_got.reset_index(drop=True) == ts_exp.reset_index(drop=True)).all():
                raise AssertionError(f"{day} {symbol} created_at mismatch")
            for col in ("open", "high", "low", "close", "amount"):
                if not np.allclose(got[col].to_numpy(), exp[col].to_numpy(), rtol=1e-12, atol=1e-9, equal_nan=True):
                    raise AssertionError(f"{day} {symbol} {col} mismatch")
            if not (got["volume"].to_numpy() == exp["volume"].to_numpy()).all():
                raise AssertionError(f"{day} {symbol} volume mismatch")
            n_checked_rows += len(got)

    report = {
        "n_fea_days": len(fea_files),
        "n_src_days": len(src_stats),
        "n_exact_stocks": len(stock_paths),
        "n_exact_rows": n_checked_rows,
        "exact_stocks": [p.stem for p in stock_paths],
        "ok": True,
    }
    META_DIR.mkdir(parents=True, exist_ok=True)
    (META_DIR / "verify_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("[verify] OK", json.dumps(report, ensure_ascii=False))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert BS_5m parquet to daily fea")
    p.add_argument("--src", type=Path, default=SRC_DIR)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--tmp", type=Path, default=TMP_DIR)
    p.add_argument("--year", type=int, default=None)
    p.add_argument("--date", type=str, default=None, help="single day YYYYMMDD or YYYY-MM-DD")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--batch-size", type=int, default=STOCK_BATCH_SIZE)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--verify-stocks", type=int, default=VERIFY_STOCKS_DEFAULT)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    dates: Optional[Set[str]] = None
    if args.date:
        dates = {parse_yyyymmdd(args.date)}
    if not args.verify_only:
        convert(
            args.src, args.out, args.tmp,
            year=args.year, dates=dates,
            skip_existing=args.skip_existing,
            batch_size=args.batch_size,
            workers=args.workers,
        )
    if not args.no_verify:
        verify(
            args.src, args.out,
            year=args.year, dates=dates,
            n_stocks=args.verify_stocks,
            workers=args.workers,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
