#!/usr/bin/env python3
"""
按 factors/formulas/{stem}.csv 中的锁定公式，批算因子值并落盘为长表 fea。

输出:
  factors/features/{stem}.fea
  列: date, code, F001, F002, ...
  值为公式 raw（不乘 sign）

默认字段源: data/fields/bs5m_v2（v1 daily 已不可用）
默认区间: 2021-01-01 ~ 2025-12-31
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

QUANT_ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = QUANT_ROOT / "fresearch" / "alphagen"
FORMULAS_DIR = QUANT_ROOT / "factors" / "formulas"
FEATURES_DIR = QUANT_ROOT / "factors" / "features"
sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.gp_operators import make_gp_parser  # noqa: E402
from alphagen.data.parser import ExpressionParser  # noqa: E402
from alphagen_qlib.fea_data import FeaStockData  # noqa: E402
from alphagen_qlib.field_features import FieldFeatureType  # noqa: E402

DEFAULT_START = "2021-01-01"
DEFAULT_END = "2025-12-31"
DEFAULT_MAX_BACKTRACK = 60
DEFAULT_FIELD_ROOT = QUANT_ROOT / "data" / "fields" / "bs5m_v2"


def build_parser() -> ExpressionParser:
    return make_gp_parser(
        feature_enum=FieldFeatureType,
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )


def resolve_formula_csv(formulas: Optional[str], formulas_dir: Path) -> Path:
    if formulas:
        p = Path(formulas)
        if not p.is_absolute():
            p = formulas_dir / p
        if p.suffix != ".csv":
            p = p.with_suffix(".csv") if not p.exists() else p
        if not p.exists() and (formulas_dir / f"{Path(formulas).stem}.csv").exists():
            p = formulas_dir / f"{Path(formulas).stem}.csv"
        if not p.exists():
            raise FileNotFoundError(f"formula csv not found: {formulas}")
        return p.resolve()

    csvs = sorted(formulas_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"no *.csv under {formulas_dir}")
    if len(csvs) > 1:
        names = ", ".join(c.name for c in csvs)
        raise SystemExit(f"multiple formula csvs, pass --formulas explicitly: {names}")
    return csvs[0]


def load_locked_formulas(csv_path: Path, parser: ExpressionParser) -> List[Dict[str, Any]]:
    df = pd.read_csv(csv_path)
    required = {"F_id", "expr"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")

    factors: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        fid = str(row["F_id"])
        expr_str = str(row["expr"])
        try:
            expression = parser.parse(expr_str)
        except Exception as e:
            raise RuntimeError(f"parse failed for {fid}: {expr_str}") from e
        factors.append(
            {
                "F_id": fid,
                "expr": expr_str,
                "sign": int(row["sign"]) if "sign" in df.columns and pd.notna(row["sign"]) else 1,
                "uid": str(row["uid"]) if "uid" in df.columns and pd.notna(row.get("uid")) else "",
                "expression": expression,
            }
        )
    return factors


def evaluate_raw(
    expr,
    data: FeaStockData,
) -> torch.Tensor:
    """Return (n_core_days, n_stocks) raw factor tensor."""
    raw = expr.evaluate(data)  # type: ignore[arg-type]
    if isinstance(raw, torch.Tensor) and raw.dim() == 2:
        if raw.shape[0] == data.data.shape[0]:
            raw = raw[data.max_backtrack_days : data.max_backtrack_days + data.n_days]
    if raw.shape != (data.n_days, data.n_stocks):
        raise RuntimeError(f"unexpected factor shape {tuple(raw.shape)}, expect {(data.n_days, data.n_stocks)}")
    return raw


def build_long_frame(
    core_dates: pd.DatetimeIndex,
    stock_ids: Sequence[str],
    factor_mats: Dict[str, np.ndarray],
    f_ids: Sequence[str],
) -> pd.DataFrame:
    n_days = len(core_dates)
    n_stocks = len(stock_ids)
    date_col = np.repeat([pd.Timestamp(d).strftime("%Y%m%d") for d in core_dates], n_stocks)
    code_col = np.tile(np.asarray(list(stock_ids), dtype=object), n_days)

    data: Dict[str, Any] = {"date": date_col, "code": code_col}
    for fid in f_ids:
        mat = factor_mats[fid]
        if mat.shape != (n_days, n_stocks):
            raise RuntimeError(f"{fid} shape {mat.shape} != {(n_days, n_stocks)}")
        data[fid] = mat.reshape(-1)
    return pd.DataFrame(data)


def run(
    formula_csv: Path,
    field_root: Path,
    start: str,
    end: str,
    out_path: Path,
    *,
    max_backtrack_days: int = DEFAULT_MAX_BACKTRACK,
    device: str = "cuda:0",
    limit: Optional[int] = None,
) -> Path:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, fallback to cpu")
        device = "cpu"
    torch_device = torch.device(device)

    parser = build_parser()
    factors = load_locked_formulas(formula_csv, parser)
    if limit is not None:
        factors = factors[:limit]
    f_ids = [f["F_id"] for f in factors]
    print(f"[load] {len(factors)} formulas from {formula_csv}")
    print(f"       field={field_root}")
    print(f"       window={start}~{end} max_backtrack={max_backtrack_days} device={device}")

    print("[load] FeaStockData ...")
    data = FeaStockData(
        field_root=field_root,
        start_time=start,
        end_time=end,
        max_backtrack_days=max_backtrack_days,
        max_future_days=0,
        device=torch_device,
    )
    core_dates = pd.DatetimeIndex(
        data._dates[data.max_backtrack_days : data.max_backtrack_days + data.n_days]
    )
    stock_ids = [str(c) for c in data.stock_ids.tolist()]
    print(
        f"[data] core_days={len(core_dates)} n_stocks={len(stock_ids)} "
        f"core={core_dates[0].date()}~{core_dates[-1].date()}"
    )

    factor_mats: Dict[str, np.ndarray] = {}
    errors: List[Dict[str, str]] = []
    for fac in tqdm(factors, desc="factors"):
        fid = fac["F_id"]
        try:
            raw = evaluate_raw(fac["expression"], data)
            factor_mats[fid] = raw.detach().float().cpu().numpy()
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            tqdm.write(f"[error] {fid}: {msg}")
            errors.append({"F_id": fid, "error": msg})
            factor_mats[fid] = np.full((len(core_dates), len(stock_ids)), np.nan, dtype=np.float32)

    print("[build] long table ...")
    df = build_long_frame(core_dates, stock_ids, factor_mats, f_ids)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_feather(out_path)

    meta = {
        "formula_csv": str(formula_csv),
        "field_root": str(field_root),
        "start": start,
        "end": end,
        "core_start": str(core_dates[0].date()),
        "core_end": str(core_dates[-1].date()),
        "n_days": int(len(core_dates)),
        "n_stocks": int(len(stock_ids)),
        "n_factors": int(len(f_ids)),
        "F_ids": f_ids,
        "value": "raw (no sign multiply)",
        "max_backtrack_days": max_backtrack_days,
        "device": device,
        "out": str(out_path),
        "n_rows": int(len(df)),
        "errors": errors,
    }
    # meta 仅打印，不落盘（按约定无额外 csv/旁路文件）
    print(json.dumps({k: v for k, v in meta.items() if k != "F_ids"}, ensure_ascii=False, indent=2))
    print(f"[done] → {out_path}  rows={len(df)} cols={list(df.columns[:5])}...+{len(f_ids)}F")
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description="Batch-compute locked F* values → factors/features/{stem}.fea")
    p.add_argument(
        "--formulas",
        type=str,
        default=None,
        help="path or stem under factors/formulas/ (default: sole *.csv there)",
    )
    p.add_argument("--field_root", type=str, default=str(DEFAULT_FIELD_ROOT))
    p.add_argument("--start", type=str, default=DEFAULT_START)
    p.add_argument("--end", type=str, default=DEFAULT_END)
    p.add_argument("--out", type=str, default=None, help="override output .fea path")
    p.add_argument("--max_backtrack_days", type=int, default=DEFAULT_MAX_BACKTRACK)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--limit", type=int, default=None, help="only first N formulas (smoke)")
    args = p.parse_args()
    os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

    formula_csv = resolve_formula_csv(args.formulas, FORMULAS_DIR)
    stem = formula_csv.stem
    out_path = Path(args.out) if args.out else FEATURES_DIR / f"{stem}.fea"

    run(
        formula_csv=formula_csv,
        field_root=Path(args.field_root),
        start=args.start,
        end=args.end,
        out_path=out_path,
        max_backtrack_days=args.max_backtrack_days,
        device=args.device,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
