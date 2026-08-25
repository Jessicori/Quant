#!/usr/bin/env python3
"""
按 factors/formulas/*.csv 批算 2021–2025 因子值，落盘为 (date, code, F*) 长表。

输入:  factors/formulas/{stem}.csv
输出:  factors/features/{stem}.fea
字段:  data/fields/{与公式同名批次}/daily/*.fea
       例: bs5m_v2_dedup.csv → data/fields/bs5m_v2

计算策略:
  - AlphaGen 表达式求值（raw，不乘 sign）
  - 按交易日逐日写临时 fea，再流式合并成最终大 fea
  - max_backtrack=60：日历前约 60 个交易日因子列为 NaN

Usage:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/factors/compute_factor_features.py \\
    --formulas bs5m_v2_GP

  # smoke
  ... --end 2021-06-30 --limit 3 --out /tmp/smoke.fea
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import torch
from tqdm import tqdm

# factors/ → Quant root is parents[1]
QUANT_ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = QUANT_ROOT / "fresearch" / "alphagen"
FORMULAS_DIR = Path(__file__).resolve().parent / "formulas"
FEATURES_DIR = Path(__file__).resolve().parent / "features"
FIELDS_ROOT = QUANT_ROOT / "data" / "fields"
sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.gp_operators import make_gp_parser  # noqa: E402
from alphagen.data.parser import ExpressionParser  # noqa: E402
from alphagen_qlib.fea_data import FeaStockData  # noqa: E402
from alphagen_qlib.field_features import FieldFeatureType  # noqa: E402

DEFAULT_START = "2021-01-01"
DEFAULT_END = "2025-12-31"
DEFAULT_MAX_BACKTRACK = 60


def build_parser() -> ExpressionParser:
    # Superset parser: AlphaGen + GP ts_*/cs_* aliases
    return make_gp_parser(
        feature_enum=FieldFeatureType,
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )


def resolve_formula_csv(formulas: Optional[str]) -> Path:
    if formulas:
        p = Path(formulas)
        if not p.is_absolute():
            p = FORMULAS_DIR / p
        if p.suffix != ".csv":
            cand = p.with_suffix(".csv")
            p = cand if cand.exists() or not p.exists() else p
        if not p.exists():
            raise FileNotFoundError(f"formula csv not found: {formulas}")
        return p.resolve()

    csvs = sorted(FORMULAS_DIR.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"no *.csv under {FORMULAS_DIR}")
    if len(csvs) > 1:
        names = ", ".join(c.name for c in csvs)
        raise SystemExit(f"multiple formula csvs, pass --formulas: {names}")
    return csvs[0]


def resolve_field_root(formula_csv: Path, field_root: Optional[str] = None) -> Path:
    """Map formula stem → data/fields/{batch} of the same name family."""
    if field_root:
        p = Path(field_root)
        if not p.is_absolute():
            p = FIELDS_ROOT / p
        if not (p / "daily").exists():
            raise FileNotFoundError(f"field daily not found under {p}")
        return p.resolve()

    stem = formula_csv.stem
    candidates = [stem]
    if stem.endswith("_dedup"):
        candidates.append(stem[: -len("_dedup")])
    # bs5m_v2_GP → bs5m_v2
    if re.search(r"_(?:GP|gp)$", stem):
        candidates.append(re.sub(r"_(?:GP|gp)$", "", stem))
    candidates.append(re.sub(r"_\d{8}_\d{8}$", "", candidates[-1]))
    parts = candidates[-1].split("_")
    for i in range(len(parts), 1, -1):
        candidates.append("_".join(parts[:i]))

    seen = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        p = FIELDS_ROOT / name
        if (p / "daily").is_dir() and any((p / "daily").glob("*.fea")):
            return p.resolve()

    raise FileNotFoundError(
        f"cannot resolve field batch for {formula_csv.name}; "
        f"tried {sorted(seen)} under {FIELDS_ROOT}"
    )


def load_formulas(
    csv_path: Path, parser: ExpressionParser, limit: Optional[int]
) -> List[Dict[str, Any]]:
    df = pd.read_csv(csv_path)
    if "expr" not in df.columns:
        raise ValueError(f"{csv_path} missing expr column")

    has_fid = "F_id" in df.columns
    factors: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        if has_fid and pd.notna(row["F_id"]):
            fid = str(row["F_id"])
        else:
            fid = f"F{len(factors) + 1:03d}"
        expr_str = str(row["expr"])
        try:
            expression = parser.parse(expr_str)
        except Exception as e:
            raise RuntimeError(f"parse failed for {fid}: {expr_str}") from e
        factors.append(
            {
                "F_id": fid,
                "expr": expr_str,
                "uid": str(row["uid"]) if "uid" in df.columns and pd.notna(row.get("uid")) else "",
                "expression": expression,
            }
        )
        if limit is not None and len(factors) >= limit:
            break

    seen = set()
    for fac in factors:
        base = fac["F_id"]
        if base not in seen:
            seen.add(base)
            continue
        k = 2
        while f"{base}_{k}" in seen:
            k += 1
        fac["F_id"] = f"{base}_{k}"
        seen.add(fac["F_id"])
    return factors


def evaluate_raw(expr, data: FeaStockData) -> torch.Tensor:
    raw = expr.evaluate(data)  # type: ignore[arg-type]
    if isinstance(raw, torch.Tensor) and raw.dim() == 2:
        if raw.shape[0] == data.data.shape[0]:
            raw = raw[data.max_backtrack_days : data.max_backtrack_days + data.n_days]
    if raw.shape != (data.n_days, data.n_stocks):
        raise RuntimeError(
            f"unexpected shape {tuple(raw.shape)}, expect {(data.n_days, data.n_stocks)}"
        )
    return raw


def list_calendar_days(field_root: Path, start: str, end: str) -> List[str]:
    days = []
    for fp in sorted((field_root / "daily").glob("*.fea")):
        ts = pd.Timestamp(fp.stem)
        if pd.Timestamp(start) <= ts <= pd.Timestamp(end):
            days.append(fp.stem)
    if not days:
        raise RuntimeError(f"no daily fea in {field_root}/daily for {start}~{end}")
    return days


def stream_merge_daily(daily_dir: Path, calendar_days: Sequence[str], out_fea: Path) -> None:
    out_fea.parent.mkdir(parents=True, exist_ok=True)
    if out_fea.exists():
        out_fea.unlink()

    sink = pa.OSFile(str(out_fea), "wb")
    writer = None
    try:
        for day in tqdm(calendar_days, desc="merge"):
            table = feather.read_table(daily_dir / f"{day}.fea")
            if writer is None:
                writer = pa.ipc.new_file(sink, table.schema)
            writer.write_table(table)
        if writer is not None:
            writer.close()
    finally:
        sink.close()


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compute (date,code,F*) factor features from formulas CSV"
    )
    p.add_argument("--formulas", type=str, default=None, help="csv path or stem under factors/formulas")
    p.add_argument("--field_root", type=str, default=None, help="override data/fields/{batch}")
    p.add_argument("--start", type=str, default=DEFAULT_START)
    p.add_argument("--end", type=str, default=DEFAULT_END)
    p.add_argument("--out", type=str, default=None, help="default factors/features/{stem}.fea")
    p.add_argument("--max_backtrack_days", type=int, default=DEFAULT_MAX_BACKTRACK)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--limit", type=int, default=None, help="only first N formulas (smoke)")
    p.add_argument(
        "--keep_daily",
        action="store_true",
        help="keep per-day fea under factors/features/{stem}/",
    )
    args = p.parse_args()

    formula_csv = resolve_formula_csv(args.formulas)
    field_root = resolve_field_root(formula_csv, args.field_root)
    out_path = Path(args.out) if args.out else FEATURES_DIR / f"{formula_csv.stem}.fea"
    if not out_path.is_absolute():
        out_path = FEATURES_DIR / out_path

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, fallback to cpu")
        device = "cpu"
    torch_device = torch.device(device)

    parser = build_parser()
    factors = load_formulas(formula_csv, parser, limit=args.limit)
    f_ids = [f["F_id"] for f in factors]
    calendar_days = list_calendar_days(field_root, args.start, args.end)

    print(f"[load] formulas={formula_csv} n={len(factors)}")
    print(f"       field_root={field_root}")
    print(f"       window={args.start}~{args.end} calendar_days={len(calendar_days)}")
    print(f"       max_backtrack={args.max_backtrack_days} device={device}")
    print(f"       out={out_path}")

    print("[load] FeaStockData ...")
    data = FeaStockData(
        field_root=field_root,
        start_time=args.start,
        end_time=args.end,
        max_backtrack_days=args.max_backtrack_days,
        max_future_days=0,
        device=torch_device,
    )
    core_dates = pd.DatetimeIndex(
        data._dates[data.max_backtrack_days : data.max_backtrack_days + data.n_days]
    )
    stock_ids = [str(c) for c in data.stock_ids.tolist()]
    core_date_to_idx = {
        pd.Timestamp(d).strftime("%Y%m%d"): i for i, d in enumerate(core_dates)
    }
    print(
        f"[data] n_stocks={len(stock_ids)} core_days={len(core_dates)} "
        f"core={core_dates[0].date()}~{core_dates[-1].date()} "
        f"(pre-core days written as NaN)"
    )

    factor_mats: Dict[str, np.ndarray] = {}
    errors: List[str] = []
    for fac in tqdm(factors, desc="eval_factors"):
        fid = fac["F_id"]
        try:
            raw = evaluate_raw(fac["expression"], data)
            factor_mats[fid] = raw.detach().float().cpu().numpy()
        except Exception as e:
            msg = f"{fid}: {type(e).__name__}: {e}"
            tqdm.write(f"[error] {msg}")
            errors.append(msg)
            factor_mats[fid] = np.full(
                (len(core_dates), len(stock_ids)), np.nan, dtype=np.float32
            )

    del data
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()

    daily_dir = FEATURES_DIR / out_path.stem
    tmp_dir = daily_dir if args.keep_daily else FEATURES_DIR / f".tmp_{out_path.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    n_stocks = len(stock_ids)
    codes = np.asarray(list(stock_ids), dtype=object)
    for day in tqdm(calendar_days, desc="write_daily"):
        payload: Dict[str, Any] = {
            "date": np.repeat(day, n_stocks),
            "code": codes.copy(),
        }
        idx = core_date_to_idx.get(day)
        for fid in f_ids:
            if idx is None:
                payload[fid] = np.full(n_stocks, np.nan, dtype=np.float32)
            else:
                payload[fid] = factor_mats[fid][idx].astype(np.float32, copy=False)
        pd.DataFrame(payload).to_feather(tmp_dir / f"{day}.fea")

    del factor_mats

    print(f"[merge] streaming → {out_path}")
    stream_merge_daily(tmp_dir, calendar_days, out_path)

    if not args.keep_daily:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        print(f"[keep_daily] {tmp_dir}/{{YYYYMMDD}}.fea")

    print(
        f"[done] → {out_path}  days={len(calendar_days)} stocks={n_stocks} "
        f"factors={len(f_ids)} errors={len(errors)}"
    )
    if errors:
        print("[errors]", *errors[:10], sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
