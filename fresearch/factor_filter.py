#!/usr/bin/env python3
"""
因子评估 / 筛选

默认通路（基于预计算 features）:
  输入 factors/features/{stem}.fea + label/label_1.fea
  按 2021–2023 各季度计算 IC / ICIR / head10% 多头收益 / 平均|相关|
  标注潜在不合格因子（2023 IC 反转、衰减等）
  输出 fresearch/filter/{feature_stem}/quarterly_metrics_*.csv 等

旧通路（--legacy）: 从 AlphaGen 公式 + fields 现算，可选 --select 锁定 F*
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
FACTORS_ROOT = QUANT_ROOT / "factors"
FORMULAS_DIR = FACTORS_ROOT / "formulas"
FEATURES_DIR = FACTORS_ROOT / "features"
sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.gp_operators import make_gp_parser  # noqa: E402
from alphagen.data.parser import ExpressionParser  # noqa: E402
from alphagen.export.formulas import load_formulas  # noqa: E402
from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr  # noqa: E402
from alphagen_qlib.fea_calculator import FeaStockDataCalculator  # noqa: E402
from alphagen_qlib.fea_data import FeaStockData, load_label_tensor  # noqa: E402
from alphagen_qlib.field_features import FieldFeatureType  # noqa: E402

# --- selection defaults (locked once F* is written) ---
DEFAULT_LOAD_START = "2022-07-01"  # 22Q3：仅供公式回看，不参与指标汇总
DEFAULT_START = "2023-01-01"  # 23Q1 起算因子指标（筛窗）
DEFAULT_END = "2023-12-31"
# features 评估默认窗
DEFAULT_EVAL_START = "2021-01-01"
DEFAULT_EVAL_END = "2023-12-31"
DEFAULT_FEATURES_STEM = "bs5m_v2_dedup"
DEFAULT_LABEL = QUANT_ROOT / "label" / "label_1.fea"
# 模型 IS 因子值窗口（批算落盘 factors/features/）
DEFAULT_FEATURE_START = "2024-01-01"
DEFAULT_FEATURE_END = "2025-12-31"
TAU_HI = 0.03
TAU_IR = 0.5
HEAD10_MIN_BP = 3.0
HEAD_N = 10
HEAD_PCT = 0.10
QUARTER_SAME_SIGN_RATIO = 0.75
LIMIT_MAIN = 0.095
LIMIT_CHINEXT = 0.195
HIGH_CORR_THR = 0.7
WEAK_IC_THR = 0.01
CORR_SAMPLE_STRIDE = 2  # 隔日抽样算因子相关，降代价


def window_tag(start: str, end: str) -> str:
    """Compact date range tag, e.g. 20230101_20231231."""
    s = pd.Timestamp(start).strftime("%Y%m%d")
    e = pd.Timestamp(end).strftime("%Y%m%d")
    return f"{s}_{e}"


def formulas_csv_path(field_set: str, start: str, end: str) -> Path:
    """factors/formulas/{field_set}_{screen_start}_{screen_end}.csv"""
    return FORMULAS_DIR / f"{field_set}_{window_tag(start, end)}.csv"


def features_dir_path(field_set: str, start: str, end: str) -> Path:
    """factors/features/{field_set}_{value_start}_{value_end}/"""
    return FEATURES_DIR / f"{field_set}_{window_tag(start, end)}"


def build_parser() -> ExpressionParser:
    # Superset parser: AlphaGen ops + GP ts_*/cs_* aliases
    return make_gp_parser(
        feature_enum=FieldFeatureType,
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )


def discover_formula_files(formula_root: Path) -> List[Path]:
    files: List[Path] = []
    if not formula_root.exists():
        raise FileNotFoundError(f"formula_root not found: {formula_root}")
    for pattern in ("*_rl", "*_gp"):
        for run_dir in sorted(formula_root.glob(pattern)):
            latest = run_dir / "latest_formulas.json"
            if latest.exists() and latest.stat().st_size > 0:
                files.append(latest)
    if not files:
        raise FileNotFoundError(f"no latest_formulas.json under {formula_root}")
    return files


def parse_seed_from_dirname(name: str) -> Optional[int]:
    suffix = None
    if name.endswith("_rl"):
        suffix = "_rl"
    elif name.endswith("_gp"):
        suffix = "_gp"
    if suffix is None:
        return None
    parts = name[: -len(suffix)].split("_")
    if len(parts) < 3:
        return None
    try:
        return int(parts[-2])
    except ValueError:
        return None


def load_factor_universe(
    formula_root: Path,
    parser: ExpressionParser,
    *,
    dedupe_expr: bool = False,
) -> List[Dict[str, Any]]:
    seen_expr: set[str] = set()
    factors: List[Dict[str, Any]] = []
    for path in discover_formula_files(formula_root):
        seed = parse_seed_from_dirname(path.parent.name)
        exprs, weights, raw = load_formulas(path, parser=parser)
        raw_factors = raw.get("factors") or []
        for i, expr in enumerate(exprs):
            expr_str = str(expr)
            if dedupe_expr:
                if expr_str in seen_expr:
                    continue
                seen_expr.add(expr_str)
            fid = raw_factors[i]["id"] if i < len(raw_factors) else f"ag{i + 1:03d}"
            uid = f"s{seed}_{fid}" if seed is not None else f"{path.parent.name}_{fid}"
            factors.append(
                {
                    "uid": uid,
                    "factor_id": fid,
                    "seed": seed,
                    "expr": expr_str,
                    "weight": float(weights[i]) if i < len(weights) else 0.0,
                    "source": str(path),
                    "expression": expr,
                }
            )
    return factors


def _safe_ir(series: torch.Tensor) -> Tuple[float, float, int]:
    x = series.detach().float().cpu().numpy()
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    ir = mean / std if std and np.isfinite(std) and abs(std) > 1e-12 else float("nan")
    return mean, ir, n


def metrics_from_daily_ic(ic_daily: torch.Tensor, ric_daily: torch.Tensor) -> Dict[str, float]:
    ic, icir, n = _safe_ir(ic_daily)
    ric, ricir, _ = _safe_ir(ric_daily)
    return {
        "IC": ic,
        "ICIR": icir,
        "RankIC": ric,
        "RankICIR": ricir,
        "n_days": float(n),
    }


def quarter_labels(dates: Sequence[pd.Timestamp]) -> List[str]:
    return [f"{d.year}Q{d.quarter}" for d in dates]


def limit_up_threshold(code: str) -> float:
    """主板约 10%，创业板/科创相关深市 300/301 约 20%。"""
    c = code.lower()
    if c.startswith("sz.300") or c.startswith("sz.301"):
        return LIMIT_CHINEXT
    return LIMIT_MAIN


def build_eligible_mask(
    data: FeaStockData,
    target: torch.Tensor,
    core_dates: pd.DatetimeIndex,
) -> torch.Tensor:
    """
    可买入掩码（信号日 T）:
      - y(T) 有限：缺 T+1 买入价或 T+2 卖出价 → 视为停牌/不可交易
      - T+1 gap_open 未触及涨停阈值 → 开盘涨停代理（买不进）
    shape: (n_days, n_stocks)
    """
    n_days, n_stocks = target.shape
    eligible = torch.isfinite(target)

    feat_names = list(data.feature_names)
    if "gap_open" not in feat_names:
        print("[warn] gap_open missing; eligible = finite(y) only")
        return eligible

    gap_idx = feat_names.index("gap_open")
    # full panel index for core day i: backtrack + i; T+1 = that + 1
    bt = data.max_backtrack_days
    gaps = data.data[bt : bt + n_days, gap_idx, :]  # (n_days, n_stocks) aligned to T
    # shift: for signal T at i, use gap_open of T+1 → gaps[i+1]; last day → False for limit check via NaN
    gap_t1 = torch.full_like(gaps, float("nan"))
    if n_days > 1:
        gap_t1[:-1] = gaps[1:]

    codes = [str(c) for c in data.stock_ids.tolist()]
    thr = torch.tensor(
        [limit_up_threshold(c) for c in codes],
        device=target.device,
        dtype=gaps.dtype,
    )
    # 开盘涨停：gap_open >= 阈值（允许极小数值误差）
    limit_up = torch.isfinite(gap_t1) & (gap_t1 >= thr.unsqueeze(0))
    # 无 T+1 gap 时不因涨停规则剔除（仍受 y 约束）
    eligible = eligible & (~limit_up)
    return eligible


def daily_head_n_return(
    factor: torch.Tensor,
    target: torch.Tensor,
    eligible: torch.Tensor,
    *,
    sign: float,
    n: int = HEAD_N,
) -> torch.Tensor:
    """
    每日：在 eligible 内按 sign*factor 取头部 n 只，等权平均 y。
    返回 (n_days,)；不足 n 只或无有效 → nan。
    注意：factor 用原始值（非日度 zscore），避免 NaN→0 污染排序。
    """
    signed = factor * float(sign)
    n_days, n_stocks = signed.shape
    out = torch.full((n_days,), float("nan"), device=factor.device, dtype=torch.float)
    # mask ineligible / non-finite factor
    score = signed.clone()
    bad = (~eligible) | (~torch.isfinite(signed)) | (~torch.isfinite(target))
    score = score.masked_fill(bad, float("-inf"))

    for i in range(n_days):
        row = score[i]
        if torch.count_nonzero(torch.isfinite(row) & (row > float("-inf"))).item() < n:
            # still try with whatever valid count ≥1
            valid_cnt = int(torch.count_nonzero(row > float("-inf")).item())
            if valid_cnt <= 0:
                continue
            k = min(n, valid_cnt)
        else:
            k = n
        topk = torch.topk(row, k=k, largest=True)
        # filter -inf
        vals = topk.values
        idx = topk.indices[vals > float("-inf")]
        if idx.numel() == 0:
            continue
        out[i] = target[i].index_select(0, idx).mean()
    return out


def evaluate_factor(
    calc: FeaStockDataCalculator,
    expr,
    dates: pd.DatetimeIndex,
    eligible: torch.Tensor,
    raw_factor: torch.Tensor,
    raw_target: torch.Tensor,
    *,
    value: Optional[torch.Tensor] = None,
    target_norm: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute screen-window metrics + quarterly IC + head10 (raw y)."""
    if value is None:
        value = calc.evaluate_alpha(expr)
    if target_norm is None:
        target_norm = calc.target
    assert target_norm is not None
    n = min(
        value.shape[0],
        target_norm.shape[0],
        raw_target.shape[0],
        len(dates),
        eligible.shape[0],
        raw_factor.shape[0],
    )
    value = value[:n]
    target_norm = target_norm[:n]
    raw_target = raw_target[:n]
    dates = dates[:n]
    eligible = eligible[:n]
    raw_factor = raw_factor[:n]

    ic_daily = batch_pearsonr(value, target_norm)
    ric_daily = batch_spearmanr(value, target_norm)
    full = metrics_from_daily_ic(ic_daily, ric_daily)

    sign = 1.0 if (np.isfinite(full["IC"]) and full["IC"] >= 0) else -1.0
    head_daily = daily_head_n_return(raw_factor, raw_target, eligible, sign=sign, n=HEAD_N)
    head_arr = head_daily.detach().float().cpu().numpy()
    head_arr = head_arr[np.isfinite(head_arr)]
    head10 = float(np.mean(head_arr)) if len(head_arr) else float("nan")
    head10_bp = head10 * 1e4 if np.isfinite(head10) else float("nan")

    qlabs = quarter_labels(list(dates))
    quarters = sorted(set(qlabs))
    q_ics: Dict[str, float] = {}
    same_sign = 0
    q_valid = 0
    for q in quarters:
        idx = [i for i, lab in enumerate(qlabs) if lab == q]
        if not idx:
            continue
        idx_t = torch.tensor(idx, device=ic_daily.device, dtype=torch.long)
        m = metrics_from_daily_ic(ic_daily.index_select(0, idx_t), ric_daily.index_select(0, idx_t))
        q_ics[q] = m["IC"]
        if np.isfinite(m["IC"]) and np.isfinite(full["IC"]):
            q_valid += 1
            if full["IC"] == 0:
                if m["IC"] == 0:
                    same_sign += 1
            elif np.sign(m["IC"]) == np.sign(full["IC"]):
                same_sign += 1

    need = int(np.ceil(QUARTER_SAME_SIGN_RATIO * q_valid)) if q_valid else 0
    direction_ok = bool(q_valid > 0 and same_sign >= need)

    return {
        **full,
        "sign": int(sign),
        "head10": head10,
        "head10_bp": head10_bp,
        "n_head_days": int(len(head_arr)),
        "n_quarters": q_valid,
        "n_quarters_same_sign": same_sign,
        "direction_ok": direction_ok,
        **{f"IC_{q}": q_ics[q] for q in quarters},
    }


def evaluate_factor_screened(
    calc: FeaStockDataCalculator,
    expr,
    dates: pd.DatetimeIndex,
    eligible: torch.Tensor,
    raw_factor: torch.Tensor,
    raw_target: torch.Tensor,
    *,
    screen_idx: np.ndarray,
) -> Dict[str, Any]:
    value_full = calc.evaluate_alpha(expr)
    target_norm_full = calc.target
    assert target_norm_full is not None
    return evaluate_factor(
        calc,
        expr,
        dates,
        eligible,
        raw_factor,
        raw_target,
        value=value_full[screen_idx],
        target_norm=target_norm_full[screen_idx],
    )


def apply_selection_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    B ∪ C，不做 short:
      B 高IC轨: |IC| >= τ_hi
      B 低IC轨: |IC| < τ_hi 且 |ICIR| >= τ_ir
      C: head10_bp > 3 且 direction_ok
    """
    out = df.copy()
    abs_ic = out["IC"].abs()
    abs_ir = out["ICIR"].abs()
    high = abs_ic >= TAU_HI
    low = (abs_ic < TAU_HI) & (abs_ir >= TAU_IR)
    pass_b = high | low
    pass_c = (out["head10_bp"] > HEAD10_MIN_BP) & (out["direction_ok"].astype(bool))
    out["track"] = np.where(
        high,
        "high_ic",
        np.where(low, "low_ic", np.where(pass_c, "head_gate", "reject")),
    )
    out["pass_b"] = pass_b
    out["pass_c"] = pass_c
    out["selected"] = pass_b | pass_c
    return out


def write_formulas_csv(
    ordered: pd.DataFrame,
    *,
    field_set: str,
    screen_start: str,
    screen_end: str,
) -> Path:
    """
    锁定 F* 公式清单 → factors/formulas/{field_set}_{screen}.csv
    供模型端读取；因子值批算落盘 factors/features/（另脚本）。
    """
    FORMULAS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = formulas_csv_path(field_set, screen_start, screen_end)

    export = pd.DataFrame(
        {
            "F_id": ordered["F_id"],
            "field_set": field_set,
            "screen_start": screen_start,
            "screen_end": screen_end,
            "expr": ordered["expr"],
            "sign": ordered["sign"].astype(int),
            "uid": ordered["uid"],
            "track": ordered["track"],
            "IC": ordered["IC"],
            "ICIR": ordered["ICIR"],
            "RankIC": ordered["RankIC"],
            "RankICIR": ordered["RankICIR"],
            "head10_bp": ordered["head10_bp"],
        }
    )
    export.to_csv(out_path, index=False)
    return out_path


def run_metrics(
    factor_set: str = "bs5m_v1",
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    field_root: Optional[str] = None,
    label_root: Optional[str] = None,
    formula_root: Optional[str] = None,
    out_dir: Optional[str] = None,
    load_start: str = DEFAULT_LOAD_START,
    max_backtrack_days: int = 60,
    device: str = "cuda:0",
    dedupe_expr: bool = False,
    limit: Optional[int] = None,
) -> Tuple[Path, pd.DataFrame, Dict[str, Any]]:
    field_path = Path(field_root) if field_root else QUANT_ROOT / "data" / "fields" / factor_set
    label_path = Path(label_root) if label_root else field_path / "label"
    formula_path = Path(formula_root) if formula_root else QUANT_ROOT / "data" / "formulas_RL" / factor_set
    output_dir = Path(out_dir) if out_dir else formula_path / "filter"
    output_dir.mkdir(parents=True, exist_ok=True)

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, fallback to cpu")
        device = "cpu"
    torch_device = torch.device(device)

    load_start = load_start or DEFAULT_LOAD_START
    print(f"[config] factor_set={factor_set} SCREEN window={start}~{end} (metrics only on this window)")
    print(f"         data load from {load_start} (22Q3 backtrack buffer, max_backtrack={max_backtrack_days})")
    print(f"         field={field_path}")
    print(f"         label={label_path}")
    print(f"         formulas={formula_path}")
    print(f"         universe=fea meta (not csi300)")

    parser = build_parser()
    factors = load_factor_universe(formula_path, parser, dedupe_expr=dedupe_expr)
    if limit is not None:
        factors = factors[:limit]
    print(f"[load] {len(factors)} factors from {len(discover_formula_files(formula_path))} run(s)")

    print("[load] FeaStockData ...")
    data = FeaStockData(
        field_root=field_path,
        start_time=load_start,
        end_time=end,
        max_backtrack_days=max_backtrack_days,
        max_future_days=0,
        device=torch_device,
    )
    target = load_label_tensor(
        label_root=label_path,
        dates=data._dates,
        stock_ids=data.stock_ids,
        max_backtrack_days=data.max_backtrack_days,
        max_future_days=data.max_future_days,
        device=torch_device,
    )
    calc = FeaStockDataCalculator(data, target=target)
    core_dates = pd.DatetimeIndex(data._dates[data.max_backtrack_days : data.max_backtrack_days + data.n_days])
    # Restrict metric days to [start, end]
    screen_mask = (core_dates >= pd.Timestamp(start)) & (core_dates <= pd.Timestamp(end))
    screen_idx = np.flatnonzero(np.asarray(screen_mask))
    if len(screen_idx) == 0:
        raise RuntimeError(f"no core days inside screen window {start}~{end}")
    screen_dates = core_dates[screen_idx]
    screen_target = target[screen_idx]
    eligible_full = build_eligible_mask(data, target, core_dates)
    eligible = eligible_full[screen_idx]
    elig_rate = float(eligible.float().mean().item())
    print(f"[data] load_days={data.n_days} screen_days={len(screen_dates)} n_stocks={data.n_stocks}")
    print(f"       screen={screen_dates[0].date()} ~ {screen_dates[-1].date()} eligible_rate={elig_rate:.2%}")

    rows: List[Dict[str, Any]] = []
    for fac in tqdm(factors, desc="factors"):
        base = {
            "uid": fac["uid"],
            "factor_id": fac["factor_id"],
            "seed": fac["seed"],
            "expr": fac["expr"],
            "weight": fac["weight"],
            "source": fac["source"],
        }
        try:
            raw = fac["expression"].evaluate(data)  # type: ignore[arg-type]
            if isinstance(raw, torch.Tensor) and raw.dim() == 2:
                if raw.shape[0] == data.data.shape[0]:
                    raw = raw[data.max_backtrack_days : data.max_backtrack_days + data.n_days]
            raw_screen = raw[screen_idx]
            # Slice calculator outputs via evaluate on full then index — IC uses norm target
            m = evaluate_factor_screened(
                calc,
                fac["expression"],
                screen_dates,
                eligible,
                raw_screen,
                screen_target,
                screen_idx=screen_idx,
            )
            rows.append({**base, **m})
        except Exception as e:
            tqdm.write(f"[error] {fac['uid']}: {type(e).__name__}: {e}")
            rows.append(
                {
                    **base,
                    "IC": float("nan"),
                    "ICIR": float("nan"),
                    "RankIC": float("nan"),
                    "RankICIR": float("nan"),
                    "n_days": 0,
                    "sign": 0,
                    "head10": float("nan"),
                    "head10_bp": float("nan"),
                    "n_head_days": 0,
                    "n_quarters": 0,
                    "n_quarters_same_sign": 0,
                    "direction_ok": False,
                    "error": str(e),
                }
            )

    df = pd.DataFrame(rows)
    stem = f"metrics_{start}_{end}"
    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}.json"
    df.to_csv(csv_path, index=False)

    meta = {
        "factor_set": factor_set,
        "start": start,
        "end": end,
        "load_start": load_start,
        "field_root": str(field_path),
        "label_root": str(label_path),
        "formula_root": str(formula_path),
        "n_factors": len(factors),
        "n_screen_days": int(len(screen_dates)),
        "n_stocks": int(data.n_stocks),
        "max_backtrack_days": max_backtrack_days,
        "dedupe_expr": dedupe_expr,
        "device": device,
        "eligible_rate": elig_rate,
        "head_n": HEAD_N,
        "head_def": (
            f"top {HEAD_N} stocks by sign*raw_factor among eligible; "
            "eligible=finite(y) & not T+1 gap_open limit-up proxy; "
            "head uses raw y (not day-zscore)"
        ),
        "csv": str(csv_path),
    }
    json_path.write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\n[done] metrics → {csv_path}")
    return csv_path, df, meta


def run_select(
    metrics_df: pd.DataFrame,
    meta: Dict[str, Any],
    out_dir: Path,
    *,
    version: str = "v1",
) -> Path:
    scored = apply_selection_rules(metrics_df)
    high = scored[scored["selected"] & (scored["track"] == "high_ic")].copy()
    low = scored[scored["selected"] & (scored["track"] == "low_ic")].copy()
    head = scored[scored["selected"] & (scored["track"] == "head_gate")].copy()
    high = high.iloc[high["IC"].abs().argsort()[::-1]]
    low = low.iloc[low["ICIR"].abs().argsort()[::-1]]
    head = head.iloc[head["head10_bp"].argsort()[::-1]]
    ordered = pd.concat([high, low, head], axis=0).reset_index(drop=True)
    ordered.insert(0, "F_id", [f"F{i + 1:03d}" for i in range(len(ordered))])

    field_set = str(meta.get("factor_set", "bs5m_v1"))
    screen_start = str(meta.get("start", DEFAULT_START))
    screen_end = str(meta.get("end", DEFAULT_END))
    feature_start = str(meta.get("feature_start", DEFAULT_FEATURE_START))
    feature_end = str(meta.get("feature_end", DEFAULT_FEATURE_END))

    formulas_path = write_formulas_csv(
        ordered,
        field_set=field_set,
        screen_start=screen_start,
        screen_end=screen_end,
    )
    features_path = features_dir_path(field_set, feature_start, feature_end)

    fstar_dir = out_dir / f"Fstar_{version}"
    fstar_dir.mkdir(parents=True, exist_ok=True)

    rules = {
        "tau_hi": TAU_HI,
        "tau_ir": TAU_IR,
        "head10_min_bp": HEAD10_MIN_BP,
        "head_n": HEAD_N,
        "quarter_same_sign_ratio": QUARTER_SAME_SIGN_RATIO,
        "short_pool": False,
        "logic": "pass_B (high|IC| or low|IC|+|ICIR|) OR pass_C (head10_bp>3 & direction_ok)",
        "window": {"start": screen_start, "end": screen_end},
        "formulas_csv": str(formulas_path),
        "features_dir": str(features_path),
        "feature_window": {"start": feature_start, "end": feature_end},
    }

    factors_payload = []
    for _, r in ordered.iterrows():
        factors_payload.append(
            {
                "F_id": r["F_id"],
                "uid": r["uid"],
                "expr": r["expr"],
                "sign": int(r["sign"]),
                "track": r["track"],
                "IC": float(r["IC"]) if pd.notna(r["IC"]) else None,
                "ICIR": float(r["ICIR"]) if pd.notna(r["ICIR"]) else None,
                "RankIC": float(r["RankIC"]) if pd.notna(r["RankIC"]) else None,
                "RankICIR": float(r["RankICIR"]) if pd.notna(r["RankICIR"]) else None,
                "head10_bp": float(r["head10_bp"]) if pd.notna(r["head10_bp"]) else None,
                "direction_ok": bool(r["direction_ok"]),
                "n_quarters_same_sign": int(r["n_quarters_same_sign"]),
                "n_quarters": int(r["n_quarters"]),
                "source": r["source"],
            }
        )

    (fstar_dir / "factors.json").write_text(
        json.dumps({"meta": meta, "rules": rules, "factors": factors_payload}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ordered.to_csv(fstar_dir / "selected.csv", index=False)
    scored.to_csv(fstar_dir / "scored_all.csv", index=False)
    (fstar_dir / "config.json").write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")

    # short audit report
    n_all = len(scored)
    n_sel = len(ordered)
    lines = [
        f"# F* {version} selection report",
        "",
        f"- window: {screen_start} ~ {screen_end}",
        f"- formulas: `{formulas_path}`",
        f"- features (model): `{features_path}/`",
        f"- candidates: {n_all}",
        f"- selected: {n_sel}",
        f"- rules: B∪C, τ_hi={TAU_HI}, τ_ir={TAU_IR}, head{HEAD_N}_bp>{HEAD10_MIN_BP}, "
        f"quarter same-sign ≥{QUARTER_SAME_SIGN_RATIO:.0%}, no short",
        "",
        "| F_id | uid | track | IC | ICIR | head10_bp | sign |",
        "|------|-----|-------|----|------|-----------|------|",
    ]
    for _, r in ordered.iterrows():
        lines.append(
            f"| {r['F_id']} | {r['uid']} | {r['track']} | {r['IC']:.4f} | {r['ICIR']:.4f} | "
            f"{r['head10_bp']:.2f} | {int(r['sign'])} |"
        )
    (fstar_dir / "selection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[select] {n_sel}/{n_all} passed → {fstar_dir}")
    print(f"[export] formulas → {formulas_path}")
    print(f"[convention] model features → {features_path}/  (batch compute, {feature_start}~{feature_end})")
    for _, r in ordered.iterrows():
        print(
            f"  {r['F_id']} {r['uid']} [{r['track']}] "
            f"IC={r['IC']:.4f} ICIR={r['ICIR']:.4f} head10={r['head10_bp']:.2f}bp sign={int(r['sign'])}"
        )
    return formulas_path


# ---------------------------------------------------------------------------
# Features-based quarterly evaluation (default pathway)
# ---------------------------------------------------------------------------


def resolve_features_path(features: Optional[str]) -> Path:
    if features is None:
        features = DEFAULT_FEATURES_STEM
    p = Path(features)
    if not p.is_absolute():
        p = FEATURES_DIR / p
    if p.suffix != ".fea":
        cand = p.with_suffix(".fea")
        p = cand if cand.exists() or not p.exists() else p
    if not p.exists():
        raise FileNotFoundError(f"features fea not found: {features} (resolved {p})")
    return p.resolve()


def _day_str(x: Any) -> str:
    s = str(x).replace("-", "")
    return s[:8]


def load_features_and_label(
    features_path: Path,
    label_path: Path,
    start: str,
    end: str,
    *,
    device: torch.device,
    limit_factors: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Load long-table features/label into panels.
    Returns factor (T,F,S), y (T,S), dates, codes, f_ids.
    """
    import pyarrow as pa

    start_s = pd.Timestamp(start).strftime("%Y%m%d")
    end_s = pd.Timestamp(end).strftime("%Y%m%d")

    print(f"[load] features={features_path}")
    batches = []
    with pa.memory_map(str(features_path), "r") as src:
        reader = pa.ipc.open_file(src)
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            day = _day_str(batch.column("date")[0].as_py())
            if start_s <= day <= end_s:
                batches.append(batch)
    if not batches:
        raise RuntimeError(f"no feature rows in {start_s}~{end_s}")
    table = pa.Table.from_batches(batches)
    df = table.to_pandas()
    df["date"] = df["date"].map(_day_str)

    f_ids = [c for c in df.columns if c not in ("date", "code") and str(c).startswith("F")]
    f_ids = sorted(f_ids, key=lambda x: int("".join(ch for ch in x if ch.isdigit()) or "0"))
    if limit_factors is not None:
        f_ids = f_ids[:limit_factors]

    dates = sorted(df["date"].unique().tolist())
    codes = sorted(df["code"].astype(str).unique().tolist())
    date_to_i = {d: i for i, d in enumerate(dates)}
    code_to_j = {c: j for j, c in enumerate(codes)}
    n_t, n_f, n_s = len(dates), len(f_ids), len(codes)

    factor = np.full((n_t, n_f, n_s), np.nan, dtype=np.float32)
    di_s = df["date"].map(date_to_i)
    cj_s = df["code"].astype(str).map(code_to_j)
    mask = di_s.notna() & cj_s.notna()
    di = di_s[mask].astype(np.int64).to_numpy()
    cj = cj_s[mask].astype(np.int64).to_numpy()
    for k, fid in enumerate(tqdm(f_ids, desc="pack_factors")):
        vals = df.loc[mask, fid].to_numpy(dtype=np.float32)
        factor[di, k, cj] = vals

    print(f"[load] label={label_path}")
    lab = pd.read_feather(label_path)
    need = {"date", "code", "y"}
    if missing := (need - set(lab.columns)):
        raise ValueError(f"label missing columns: {sorted(missing)}")
    lab = lab.copy()
    lab["date"] = lab["date"].map(_day_str)
    lab = lab[(lab["date"] >= start_s) & (lab["date"] <= end_s)]
    lab = lab[lab["date"].isin(date_to_i) & lab["code"].astype(str).isin(code_to_j)]

    y = np.full((n_t, n_s), np.nan, dtype=np.float32)
    li = lab["date"].map(date_to_i).to_numpy(dtype=np.int64)
    lj = lab["code"].astype(str).map(code_to_j).to_numpy(dtype=np.int64)
    y[li, lj] = lab["y"].to_numpy(dtype=np.float32)

    factor_t = torch.tensor(factor, dtype=torch.float, device=device)
    y_t = torch.tensor(y, dtype=torch.float, device=device)
    print(
        f"[data] days={n_t} ({dates[0]}~{dates[-1]}) stocks={n_s} factors={n_f} "
        f"y_finite={float(np.isfinite(y).mean()):.2%} factor_finite={float(np.isfinite(factor).mean()):.2%}"
    )
    return {
        "factor": factor_t,
        "y": y_t,
        "dates": dates,
        "codes": codes,
        "f_ids": f_ids,
    }


def daily_head_pct_return(
    factor: torch.Tensor,
    target: torch.Tensor,
    *,
    sign: float,
    pct: float = HEAD_PCT,
) -> torch.Tensor:
    """Daily equal-weight return of top pct stocks by sign*factor among finite(y,factor)."""
    signed = factor * float(sign)
    n_days, n_stocks = signed.shape
    out = torch.full((n_days,), float("nan"), device=factor.device, dtype=torch.float)
    bad = (~torch.isfinite(signed)) | (~torch.isfinite(target))
    score = signed.masked_fill(bad, float("-inf"))
    for i in range(n_days):
        row = score[i]
        valid = row > float("-inf")
        n_valid = int(valid.sum().item())
        if n_valid <= 0:
            continue
        k = max(1, int(np.floor(n_valid * pct)))
        k = min(k, n_valid)
        topk = torch.topk(row, k=k, largest=True)
        idx = topk.indices[topk.values > float("-inf")]
        if idx.numel() == 0:
            continue
        out[i] = target[i].index_select(0, idx).mean()
    return out


def _normalize_by_day(x: torch.Tensor) -> torch.Tensor:
    """Cross-sectional zscore; NaN-safe."""
    finite = torch.isfinite(x)
    out = torch.zeros_like(x)
    for i in range(x.shape[0]):
        row = x[i]
        m = finite[i]
        if int(m.sum().item()) < 3:
            out[i] = float("nan")
            continue
        v = row[m]
        mu = v.mean()
        std = v.std(unbiased=False)
        if float(std) < 1e-12:
            z = torch.zeros_like(v)
        else:
            z = (v - mu) / std
        out[i, m] = z
        out[i, ~m] = float("nan")
    return out


def compute_daily_ic(factor: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pearson IC per day; factor/y shape (T,S)."""
    fx = _normalize_by_day(factor)
    yx = _normalize_by_day(y)
    return batch_pearsonr(fx, yx)


def mean_abs_corr_per_factor(
    factor: torch.Tensor,
    *,
    stride: int = CORR_SAMPLE_STRIDE,
) -> np.ndarray:
    """
    factor: (T, F, S)
    Sampled days: pairwise cross-sectional Pearson among factors (stocks with both finite).
    Return each factor's mean |corr| to other factors.
    """
    t, f, _s = factor.shape
    if f <= 1:
        return np.zeros(f, dtype=np.float64)
    idx = list(range(0, t, max(1, stride)))
    acc = np.zeros((f, f), dtype=np.float64)
    cnt = np.zeros((f, f), dtype=np.float64)
    fac_np = factor.detach().float().cpu().numpy()
    for i in idx:
        mat = fac_np[i]  # F, S
        # require enough coverage that day
        col_ok = np.isfinite(mat).sum(axis=1) >= 50  # per factor
        if int(col_ok.sum()) < 2:
            continue
        for a in range(f):
            if not col_ok[a]:
                continue
            xa = mat[a]
            for b in range(a + 1, f):
                if not col_ok[b]:
                    continue
                xb = mat[b]
                m = np.isfinite(xa) & np.isfinite(xb)
                n = int(m.sum())
                if n < 30:
                    continue
                va = xa[m]
                vb = xb[m]
                va = va - va.mean()
                vb = vb - vb.mean()
                sa = float(np.sqrt((va * va).mean()))
                sb = float(np.sqrt((vb * vb).mean()))
                if sa < 1e-12 or sb < 1e-12:
                    continue
                corr = float((va * vb).mean() / (sa * sb))
                if not np.isfinite(corr):
                    continue
                acc[a, b] += abs(corr)
                acc[b, a] += abs(corr)
                cnt[a, b] += 1
                cnt[b, a] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_abs = acc / cnt
    np.fill_diagonal(mean_abs, np.nan)
    return np.nanmean(mean_abs, axis=1)


def _quarter_of(day: str) -> str:
    ts = pd.Timestamp(day)
    return f"{ts.year}Q{ts.quarter}"


def _year_of(day: str) -> int:
    return int(day[:4])


def run_features_eval(
    features_path: Path,
    label_path: Path,
    out_dir: Path,
    *,
    start: str = DEFAULT_EVAL_START,
    end: str = DEFAULT_EVAL_END,
    device: str = "cuda:0",
    limit: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Path]:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, fallback to cpu")
        device = "cpu"
    torch_device = torch.device(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_features_and_label(
        features_path,
        label_path,
        start,
        end,
        device=torch_device,
        limit_factors=limit,
    )
    factor = panel["factor"]  # T,F,S
    y = panel["y"]
    dates: List[str] = panel["dates"]
    f_ids: List[str] = panel["f_ids"]
    n_t, n_f, _ = factor.shape

    q_of = [_quarter_of(d) for d in dates]
    y_of = [_year_of(d) for d in dates]
    quarters = sorted(set(q_of), key=lambda q: (int(q[:4]), int(q[-1])))

    print("[corr] computing mean |corr| among factors ...")
    mean_abs_corr = mean_abs_corr_per_factor(factor, stride=CORR_SAMPLE_STRIDE)

    # Precompute daily IC and head returns need per-factor sign from 2021-2022 IC
    train_mask = torch.tensor([(2021 <= yy <= 2022) for yy in y_of], device=torch_device)
    val_mask = torch.tensor([(yy == 2023) for yy in y_of], device=torch_device)

    signs: List[int] = []
    ic_daily_all: List[torch.Tensor] = []
    for k in tqdm(range(n_f), desc="daily_ic"):
        ic_d = compute_daily_ic(factor[:, k, :], y)
        ic_daily_all.append(ic_d)
        train_ic = ic_d[train_mask]
        ic_tr, _, _ = _safe_ir(train_ic)
        signs.append(1 if (np.isfinite(ic_tr) and ic_tr >= 0) else -1)

    # quarterly rows
    q_rows: List[Dict[str, Any]] = []
    head_daily_cache: Dict[int, torch.Tensor] = {}
    for k in tqdm(range(n_f), desc="head10pct"):
        head_daily_cache[k] = daily_head_pct_return(
            factor[:, k, :], y, sign=float(signs[k]), pct=HEAD_PCT
        )

    for k, fid in enumerate(f_ids):
        ic_d = ic_daily_all[k]
        head_d = head_daily_cache[k]
        for q in quarters:
            idx = [i for i, lab in enumerate(q_of) if lab == q]
            if not idx:
                continue
            idx_t = torch.tensor(idx, device=torch_device, dtype=torch.long)
            ic_q = ic_d.index_select(0, idx_t)
            head_q = head_d.index_select(0, idx_t)
            ic_mean, icir, n_ic = _safe_ir(ic_q)
            head_arr = head_q.detach().float().cpu().numpy()
            head_arr = head_arr[np.isfinite(head_arr)]
            head_mean = float(np.mean(head_arr)) if len(head_arr) else float("nan")
            q_rows.append(
                {
                    "F_id": fid,
                    "quarter": q,
                    "IC": ic_mean,
                    "ICIR": icir,
                    "n_ic_days": n_ic,
                    "head10pct": head_mean,
                    "head10pct_bp": head_mean * 1e4 if np.isfinite(head_mean) else float("nan"),
                    "n_head_days": int(len(head_arr)),
                    "sign_train": signs[k],
                    "mean_abs_corr": float(mean_abs_corr[k]) if np.isfinite(mean_abs_corr[k]) else float("nan"),
                }
            )

    q_df = pd.DataFrame(q_rows)

    # per-factor summary + flags
    summaries: List[Dict[str, Any]] = []
    for k, fid in enumerate(f_ids):
        ic_d = ic_daily_all[k]
        head_d = head_daily_cache[k]
        sign = signs[k]

        def _win_metrics(mask: torch.Tensor) -> Dict[str, float]:
            ic_m, icir_m, n_m = _safe_ir(ic_d[mask])
            h = head_d[mask].detach().float().cpu().numpy()
            h = h[np.isfinite(h)]
            hm = float(np.mean(h)) if len(h) else float("nan")
            return {"IC": ic_m, "ICIR": icir_m, "n_days": float(n_m), "head10pct": hm}

        m_train = _win_metrics(train_mask)
        m_2023 = _win_metrics(val_mask)
        m_2021 = _win_metrics(torch.tensor([yy == 2021 for yy in y_of], device=torch_device))
        m_2022 = _win_metrics(torch.tensor([yy == 2022 for yy in y_of], device=torch_device))

        # quarterly IC series aligned by train sign
        q_ics = []
        for q in quarters:
            sub = q_df[(q_df["F_id"] == fid) & (q_df["quarter"] == q)]
            if sub.empty or not np.isfinite(sub.iloc[0]["IC"]):
                q_ics.append(np.nan)
            else:
                q_ics.append(float(sub.iloc[0]["IC"]) * sign)

        flags: List[str] = []
        ic_tr = m_train["IC"]
        ic_23 = m_2023["IC"]
        if (
            np.isfinite(ic_tr)
            and np.isfinite(ic_23)
            and abs(ic_23) >= WEAK_IC_THR
            and np.sign(ic_23) != np.sign(ic_tr)
            and np.sign(ic_tr) != 0
        ):
            flags.append("ic_reversal_2023")

        a21, a22, a23 = abs(m_2021["IC"]), abs(m_2022["IC"]), abs(m_2023["IC"])
        if all(np.isfinite(x) for x in (a21, a22, a23)) and (a21 > a22 > a23):
            flags.append("ic_decay")

        q_arr = np.asarray(q_ics, dtype=np.float64)
        valid_q = np.isfinite(q_arr)
        if int(valid_q.sum()) >= 8:
            xs = np.arange(len(q_arr), dtype=np.float64)[valid_q]
            ys = q_arr[valid_q]
            # linear slope
            slope = float(np.polyfit(xs, ys, 1)[0])
            if slope < 0:
                flags.append("q_trend_down")
        else:
            slope = float("nan")

        if (
            np.isfinite(ic_23)
            and abs(ic_23) < WEAK_IC_THR
            and np.isfinite(m_2023["head10pct"])
            and m_2023["head10pct"] < 0
        ):
            flags.append("weak_2023")

        mac = float(mean_abs_corr[k]) if np.isfinite(mean_abs_corr[k]) else float("nan")
        if np.isfinite(mac) and mac > HIGH_CORR_THR:
            flags.append("high_corr")

        summaries.append(
            {
                "F_id": fid,
                "sign_train": sign,
                "IC_2021": m_2021["IC"],
                "IC_2022": m_2022["IC"],
                "IC_2021_2022": m_train["IC"],
                "ICIR_2021_2022": m_train["ICIR"],
                "IC_2023": m_2023["IC"],
                "ICIR_2023": m_2023["ICIR"],
                "head10pct_2021_2022": m_train["head10pct"],
                "head10pct_2023": m_2023["head10pct"],
                "mean_abs_corr": mac,
                "q_ic_slope": slope,
                "flags": "|".join(flags) if flags else "",
                "suspect": bool(flags),
                "n_flags": len(flags),
            }
        )

    summary_df = pd.DataFrame(summaries)

    q_csv = out_dir / "quarterly_metrics_2021_2023.csv"
    s_csv = out_dir / "factor_summary_2021_2023.csv"
    report = out_dir / "suspect_report.md"

    q_df.to_csv(q_csv, index=False)
    summary_df.to_csv(s_csv, index=False)

    suspects = summary_df[summary_df["suspect"]].sort_values("n_flags", ascending=False)
    lines = [
        "# Suspect factor report",
        "",
        f"- features: `{features_path}`",
        f"- label: `{label_path}`",
        f"- window: {start} ~ {end}",
        f"- n_factors: {len(f_ids)}",
        f"- suspects: {len(suspects)}/{len(summary_df)}",
        "",
        "Rules: `ic_reversal_2023` | `ic_decay` | `q_trend_down` | `weak_2023` | `high_corr`",
        "",
    ]
    if suspects.empty:
        lines.append("无命中不合格规则的因子。")
    else:
        lines += [
            "| F_id | flags | IC_21_22 | IC_2023 | head10pct_2023 | mean_abs_corr |",
            "|------|-------|----------|---------|----------------|---------------|",
        ]
        for _, r in suspects.iterrows():
            lines.append(
                f"| {r['F_id']} | {r['flags']} | {r['IC_2021_2022']:.4f} | {r['IC_2023']:.4f} | "
                f"{r['head10pct_2023']:.6f} | {r['mean_abs_corr']:.3f} |"
            )
        lines.append("")
        lines.append("## Detail")
        for _, r in suspects.iterrows():
            lines.append(f"### {r['F_id']} — **{r['flags']}**")
            lines.append(
                f"- IC 2021/2022/2023 = {r['IC_2021']:.4f} / {r['IC_2022']:.4f} / {r['IC_2023']:.4f}"
            )
            lines.append(
                f"- train IC={r['IC_2021_2022']:.4f}, 2023 head10%={r['head10pct_2023']:.6f}, "
                f"mean|corr|={r['mean_abs_corr']:.3f}, q_slope={r['q_ic_slope']:.6f}"
            )
            lines.append("")

    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] quarterly → {q_csv}  rows={len(q_df)}")
    print(f"[done] summary   → {s_csv}  suspects={int(summary_df['suspect'].sum())}/{len(summary_df)}")
    print(f"[done] report    → {report}")
    if not suspects.empty:
        print("[suspects]")
        for _, r in suspects.iterrows():
            print(f"  ! {r['F_id']}: {r['flags']}")
    return q_df, summary_df, report


def main_legacy(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else QUANT_ROOT / "data" / "formulas_RL" / args.factor_set / "filter"

    if args.metrics_csv:
        df = pd.read_csv(args.metrics_csv)
        meta = {
            "factor_set": args.factor_set,
            "start": args.start,
            "end": args.end,
            "feature_start": args.feature_start,
            "feature_end": args.feature_end,
            "source_csv": args.metrics_csv,
        }
        if not args.select:
            print("[warn] --metrics_csv given without --select; nothing to do")
            return 0
        run_select(df, meta, out_dir, version=args.fstar_version)
        return 0

    _, df, meta = run_metrics(
        factor_set=args.factor_set,
        start=args.start,
        end=args.end,
        field_root=args.field_root,
        label_root=args.label_root,
        formula_root=args.formula_root,
        out_dir=str(out_dir),
        load_start=args.load_start,
        max_backtrack_days=args.max_backtrack_days,
        device=args.device,
        dedupe_expr=args.dedupe_expr,
        limit=args.limit,
    )
    meta["feature_start"] = args.feature_start
    meta["feature_end"] = args.feature_end
    if args.select:
        run_select(df, meta, out_dir, version=args.fstar_version)
    else:
        scored = apply_selection_rules(df)
        n = int(scored["selected"].sum())
        print(f"\n[preview] would select {n}/{len(scored)} with current rules (re-run with --select to lock)")
        top = scored.sort_values("IC", key=lambda s: s.abs(), ascending=False).head(10)
        for _, r in top.iterrows():
            flag = "PASS" if r["selected"] else "----"
            print(
                f"  [{flag}] {r['uid']}: IC={r['IC']:.4f} ICIR={r['ICIR']:.4f} "
                f"head10={r['head10_bp']:.2f}bp dir={r['direction_ok']} track={r['track']}"
            )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Factor evaluation from features (default) or legacy formulas")
    p.add_argument(
        "--features",
        type=str,
        default=None,
        help="features fea stem/path under factors/features (default: bs5m_v2_dedup)",
    )
    p.add_argument("--label", type=str, default=str(DEFAULT_LABEL), help="label long-table fea")
    p.add_argument("--eval_start", type=str, default=DEFAULT_EVAL_START)
    p.add_argument("--eval_end", type=str, default=DEFAULT_EVAL_END)
    p.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="default: fresearch/filter/{feature_stem}/",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--limit", type=int, default=None, help="limit N factors (smoke)")
    p.add_argument("--legacy", action="store_true", help="use old AlphaGen-formula metrics pathway")

    # legacy args
    p.add_argument("--factor_set", type=str, default="bs5m_v1")
    p.add_argument("--start", type=str, default=DEFAULT_START, help="legacy screen start")
    p.add_argument("--end", type=str, default=DEFAULT_END, help="legacy screen end")
    p.add_argument("--field_root", type=str, default=None)
    p.add_argument("--label_root", type=str, default=None)
    p.add_argument("--formula_root", type=str, default=None)
    p.add_argument("--load_start", type=str, default=DEFAULT_LOAD_START)
    p.add_argument("--max_backtrack_days", type=int, default=60)
    p.add_argument("--dedupe_expr", action="store_true")
    p.add_argument("--feature_start", type=str, default=DEFAULT_FEATURE_START)
    p.add_argument("--feature_end", type=str, default=DEFAULT_FEATURE_END)
    p.add_argument("--select", action="store_true")
    p.add_argument("--fstar_version", type=str, default="v1")
    p.add_argument("--metrics_csv", type=str, default=None)
    args = p.parse_args()
    os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

    if args.legacy:
        return main_legacy(args)

    features_path = resolve_features_path(args.features)
    label_path = Path(args.label)
    stem = features_path.stem
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else QUANT_ROOT / "fresearch" / "filter" / stem
    )

    run_features_eval(
        features_path=features_path,
        label_path=label_path,
        out_dir=out_dir,
        start=args.eval_start,
        end=args.eval_end,
        device=args.device,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
