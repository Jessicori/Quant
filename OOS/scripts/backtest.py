"""OOS 回测。窗 20260101–20260831，只跑 50 万等权 top 10，不读 mresearch/results。"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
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
        "model",
        help="OOS/model 下的模型目录名，如 ResNet_328 或融合模型 ResXGB_328",
    )
    p.add_argument(
        "--rebuild-mask",
        action="store_true",
        help="已废弃：OOS 只读 label/tradable_mask.fea，禁止从这里重建",
    )
    p.add_argument("--out-dir", type=Path, default=None, help="结果目录；默认直接写results/{model}并更新回测文件")
    return p.parse_args()


def _resolve_model_name(raw: str) -> str:
    """接受 OOS/model 下的模型目录名（容忍尾随 .py 或路径写法）。"""
    text = str(raw).strip()
    if not text:
        raise SystemExit("未指定模型名。")
    name = Path(text).name
    if name.lower().endswith(".py"):
        name = name[:-3]
    model_dir = oos.MODEL_ROOT / name
    if not model_dir.is_dir():
        raise SystemExit(f"模型目录不存在: {model_dir}")
    return name


def main() -> None:
    args = parse_args()
    if args.rebuild_mask:
        raise SystemExit("OOS 使用 label/tradable_mask.fea，禁止 --rebuild-mask。")
    model_name = _resolve_model_name(args.model)
    oos.RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    bt = _load_mresearch_py("mresearch_backtest", "backtest.py")
    oos.bind_backtest(bt)
    try:
        bt.resolve_pred_path(model_name)
    except FileNotFoundError as exc:
        raise SystemExit(f"打分文件缺失: {exc}")
    # 复用公共研究引擎及其标签对应路径；OOS只有一档，不画三档净值对比。
    bt.save_nav_all_png = lambda *a, **k: None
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
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
