"""OOS 回测。窗 20260101–20260831，只跑 50 万等权 top 10，不读 mresearch/results。"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from typing import Any

import spec as oos

MRESEARCH = oos.MRESEARCH_ROOT
if str(MRESEARCH) not in sys.path:
    sys.path.insert(0, str(MRESEARCH))


def _load_mresearch_py(module_name: str, filename: str) -> Any:
    path = MRESEARCH / filename
    loaded = importlib.util.spec_from_file_location(module_name, path)
    if loaded is None or loaded.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(loaded)
    sys.modules[module_name] = mod
    loaded.loader.exec_module(mod)
    return mod


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OOS 50w top10 backtest 20260101–20260831")
    p.add_argument(
        "recipe",
        help="OOS/scripts 下的配方文件，如 ResNet_314.py（可省略 .py）",
    )
    p.add_argument(
        "--rebuild-mask",
        action="store_true",
        help="已废弃：OOS 只读 label/tradable_mask.fea，禁止从这里重建",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.rebuild_mask:
        raise SystemExit("OOS 使用 label/tradable_mask.fea，禁止 --rebuild-mask。")
    recipe = oos.load_recipe(args.recipe)
    model_name = recipe.MODEL_NAME
    oos.RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    bt = _load_mresearch_py("mresearch_backtest", "backtest.py")
    oos.bind_backtest(bt)
    # 选股/可买/零成本仍走官方 backtest_one；不画三档对比和 score-label 热力图。
    bt.save_nav_all_png = lambda *a, **k: None
    bt.save_score_label_heatmap = lambda *a, **k: None
    spec = next(iter(oos.CAPITAL_SPECS.values()))
    print(
        f"[oos] backtest {model_name} {bt.TEST_START}–{bt.TEST_END} "
        f"capital={spec['capital']:,} top_n={spec['top_n']} "
        f"scores={bt.MODEL_ROOT / model_name} → {bt.RESULT_ROOT / model_name}",
        flush=True,
    )
    bt.run(
        model_name,
        rebuild_mask=args.rebuild_mask,
        label_path=oos.LABEL_PATH,
    )


if __name__ == "__main__":
    main()
