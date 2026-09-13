"""MSE XGBRegressor 超参扫描（2024Q1 四折，看测试集 IC / TopN）。

结构与 mresearch 相同：XGBRegressor + reg:squarederror + valid_criterion 早停。
只写 mresearch_new。对照是已有的 XGB_240（同结构默认超参）。

用法:
  python run_xgb_sweep.py              # 全网格
  python run_xgb_sweep.py depth3 lr0.01
  python run_xgb_sweep.py --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from scripts.config import build_config
from scripts.pipeline import run_pipeline

FEATURES = "sz_240_20220101_20251231"
Q1S, Q1E = "20240102", "20240329"
OUT_CSV = _HERE / "logs" / "xgb_hp_sweep.csv"
BASE_NAME = "XGB_240"

# 与 mresearch/config.py 默认超参一致
DEFAULTS: Dict[str, Any] = {
    "xgb_n_estimators": 500,
    "xgb_max_depth": 4,
    "xgb_learning_rate": 0.03,
    "xgb_subsample": 0.7,
    "xgb_colsample_bytree": 0.3,
    "xgb_min_child_weight": 20.0,
    "xgb_reg_lambda": 3.0,
    "xgb_early_stopping_rounds": 50,
}


def _spec(name: str, **overrides: Any) -> Tuple[str, Dict[str, Any]]:
    hp = dict(DEFAULTS)
    hp.update(overrides)
    return name, hp


def sweep_grid() -> List[Tuple[str, Dict[str, Any]]]:
    """默认超参附近单因子扰动 + 几组常见二维组合。"""
    g: List[Tuple[str, Dict[str, Any]]] = []
    for d in (3, 5, 6):
        g.append(_spec(f"depth{d}", xgb_max_depth=d))
    for lr in (0.01, 0.05, 0.10):
        tag = str(lr).replace(".", "p")
        g.append(_spec(f"lr{tag}", xgb_learning_rate=lr))
    for c in (0.2, 0.5, 0.8):
        tag = str(c).replace(".", "p")
        g.append(_spec(f"col{tag}", xgb_colsample_bytree=c))
    for s in (0.5, 0.9):
        tag = str(s).replace(".", "p")
        g.append(_spec(f"sub{tag}", xgb_subsample=s))
    for m in (5, 50, 100):
        g.append(_spec(f"mcw{m}", xgb_min_child_weight=float(m)))
    for lam in (1.0, 10.0):
        tag = str(int(lam)) if lam == int(lam) else str(lam).replace(".", "p")
        g.append(_spec(f"lam{tag}", xgb_reg_lambda=float(lam)))
    # 浅树加快学习率 / 深树放慢 + 更强正则
    g.append(_spec("d3_lr0p05", xgb_max_depth=3, xgb_learning_rate=0.05))
    g.append(_spec("d5_lr0p01", xgb_max_depth=5, xgb_learning_rate=0.01))
    g.append(
        _spec(
            "d6_col0p5_mcw50",
            xgb_max_depth=6,
            xgb_colsample_bytree=0.5,
            xgb_min_child_weight=50.0,
        )
    )
    return g


def model_dir_name(spec_name: str) -> str:
    return f"XGB_hp_{spec_name}"


def _apply_hp(cfg, hp: Dict[str, Any]) -> None:
    for k, v in hp.items():
        setattr(cfg, k, v)


def _run_one(name: str, hp: Dict[str, Any], *, device: str) -> None:
    cfg = build_config(
        features=FEATURES,
        arch="xgb",
        model_name=model_dir_name(name),
        device=device,
        no_parallel=True,
        smoke=False,
    )
    cfg.test_seasons = ["2024Q1"]
    _apply_hp(cfg, hp)
    print(
        f"\n========== HP SWEEP {name} device={device} dir={cfg.model_dir} "
        f"depth={cfg.xgb_max_depth} lr={cfg.xgb_learning_rate} "
        f"col={cfg.xgb_colsample_bytree} sub={cfg.xgb_subsample} "
        f"mcw={cfg.xgb_min_child_weight} lam={cfg.xgb_reg_lambda} "
        f"trees={cfg.xgb_n_estimators} ==========",
        flush=True,
    )
    run_pipeline(cfg)


_EVAL_CACHE: Optional[tuple] = None


def _eval_context():
    global _EVAL_CACHE
    if _EVAL_CACHE is not None:
        return _EVAL_CACHE
    from backtest import (
        load_label_panel,
        overlay_has_label,
        build_tradable_mask,
        mask_to_panel,
    )

    label = load_label_panel(start=Q1S, end=Q1E)
    mask_long = overlay_has_label(build_tradable_mask(label, force=False), label)
    mask_long = mask_long[(mask_long["date"] >= Q1S) & (mask_long["date"] <= Q1E)]
    _EVAL_CACHE = (label, mask_long)
    return _EVAL_CACHE


def eval_model(model_name: str) -> Optional[Dict[str, Any]]:
    from backtest import load_scores, mask_to_panel, backtest_one

    pkl = _HERE / "model" / model_name / f"{model_name}.pkl"
    if not pkl.exists():
        return None
    label, mask_long = _eval_context()
    scores = load_scores(model_name)
    scores = scores.loc[(scores.index >= Q1S) & (scores.index <= Q1E)]
    codes = sorted(set(scores.columns.astype(str)) & set(label.columns.astype(str)))
    sc = scores.reindex(columns=codes)
    lab = label.reindex(columns=codes)
    can_buy = (
        mask_to_panel(mask_long)
        .reindex(index=lab.index, columns=codes)
        .fillna(False)
    )
    row: Dict[str, Any] = {"model": model_name, "days": int(len(sc.index))}
    for n in (50, 100, 200, 500):
        daily, m = backtest_one(sc, lab, can_buy, capital=1_000_000, top_n=n)
        row["ic"] = float(m["mean_ic"])
        row[f"top{n}_bp"] = float(daily["daily_return"].mean() * 1e4)
    return row


def _write_csv(rows: List[Dict[str, Any]]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "days",
        "ic",
        "top50_bp",
        "top100_bp",
        "top200_bp",
        "top500_bp",
        "xgb_max_depth",
        "xgb_learning_rate",
        "xgb_colsample_bytree",
        "xgb_subsample",
        "xgb_min_child_weight",
        "xgb_reg_lambda",
        "xgb_n_estimators",
    ]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[sweep] wrote {OUT_CSV} n={len(rows)}", flush=True)


def _print_table(rows: List[Dict[str, Any]]) -> None:
    print(
        f"{'model':28s} {'IC':>7s} {'T50':>8s} {'T100':>8s} {'T200':>8s} {'T500':>8s}",
        flush=True,
    )
    for r in rows:
        print(
            f"{r['model']:28s} {r.get('ic', float('nan')):7.4f} "
            f"{r.get('top50_bp', float('nan')):8.2f} "
            f"{r.get('top100_bp', float('nan')):8.2f} "
            f"{r.get('top200_bp', float('nan')):8.2f} "
            f"{r.get('top500_bp', float('nan')):8.2f}",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", help="subset of spec names; default = full grid")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    grid = sweep_grid()
    if args.names:
        wanted = set(args.names)
        grid = [(n, hp) for n, hp in grid if n in wanted]
        missing = wanted - {n for n, _ in grid}
        if missing:
            raise SystemExit(f"unknown specs: {sorted(missing)}")

    rows: List[Dict[str, Any]] = []
    # 对照：默认超参全量模型的 2024Q1 切片
    for ref in ("ResNet_240", BASE_NAME):
        try:
            r = eval_model(ref)
        except Exception:
            traceback.print_exc()
            r = None
        if r:
            if ref == BASE_NAME:
                r.update(DEFAULTS)
            rows.append(r)
            print(f"[eval] {r}", flush=True)

    if not args.eval_only:
        for name, hp in grid:
            try:
                _run_one(name, hp, device=args.device)
            except Exception:
                print(f"[sweep] FAILED {name}", flush=True)
                traceback.print_exc()
                continue
            try:
                r = eval_model(model_dir_name(name))
            except Exception:
                traceback.print_exc()
                r = None
            if r:
                r.update(hp)
                rows.append(r)
                print(f"[eval] {r}", flush=True)
                _write_csv(rows)
                _print_table(rows)
    else:
        for name, hp in grid:
            r = eval_model(model_dir_name(name))
            if r:
                r.update(hp)
                rows.append(r)

        _write_csv(rows)
        _print_table(rows)

    if rows:
        _write_csv(rows)
        _print_table(rows)


if __name__ == "__main__":
    os.chdir(_HERE)
    main()
