"""OOS 滚动训练。读 spec（盘位/窗）+ {Name}.py（配方），产物只写 OOS/model。"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
import warnings
from typing import Any

import spec as oos

MRESEARCH = oos.MRESEARCH_ROOT
if str(MRESEARCH) not in sys.path:
    sys.path.insert(0, str(MRESEARCH))

warnings.filterwarnings("ignore")

from scripts.config import build_config  # noqa: E402
from scripts import pipeline as pipeline_mod  # noqa: E402
from scripts.calendar_utils import get_season_dates as _season_dates  # noqa: E402


def _clip_infer_dates(season_str, date_list):
    """只裁测试季推理日（2026Q3 去掉 9 月）。

    pipeline.get_season_dates 同时用于折内验证日。若对所有季裁到
    TEST_START–TEST_END，2024Q1 等验证季会变成空集，valid_score=-1e9，
    从不落盘 ckpt，随后 load 报 FileNotFoundError。
    训练窗仍走 calendar_utils.get_train_dates，不受此函数影响。
    """
    dates = _season_dates(season_str, date_list)
    if season_str not in oos.TEST_SEASONS:
        return dates
    clipped = [d for d in dates if oos.TEST_START <= d <= oos.TEST_END]
    if not clipped:
        raise ValueError(
            f"no trade days for {season_str} in {oos.TEST_START}–{oos.TEST_END}"
        )
    return clipped


pipeline_mod.get_season_dates = _clip_infer_dates
run_pipeline = pipeline_mod.run_pipeline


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
    p = argparse.ArgumentParser(description="OOS rolling train 20260101–20260831")
    p.add_argument(
        "recipe",
        help="OOS/scripts 下的配方文件，如 ResNet_314.py（可省略 .py）",
    )
    p.add_argument(
        "--devices",
        default="cuda:0,cuda:1",
        help="train GPUs, fold0-1→first, fold2-3→second",
    )
    p.add_argument(
        "--device",
        default=None,
        help="single-GPU fallback (disables parallel); also used for infer",
    )
    p.add_argument("--no-parallel", action="store_true", help="disable multi-GPU fold parallel")
    p.add_argument("--smoke", action="store_true", help="1 season + few epochs")
    p.add_argument("--rebuild-cache", action="store_true", help="rebuild normalized day cache")
    p.add_argument("--force", action="store_true", help="overwrite existing fused pkl")
    return p.parse_args()


def _train_one(
    *,
    recipe: Any,
    model_name: str,
    arch: str,
    args: argparse.Namespace,
) -> None:
    no_parallel = args.no_parallel or arch == "xgb"
    cfg = build_config(
        features=recipe.FEATURES,
        label=str(oos.LABEL_PATH),
        model_name=model_name,
        device=args.device,
        devices=None if args.device else args.devices,
        arch=arch,
        smoke=args.smoke,
        no_parallel=no_parallel,
    )
    oos.apply_board(cfg)
    recipe.apply_to_config(cfg, model_name=model_name, arch=arch)
    if args.smoke:
        cfg.test_seasons = oos.TEST_SEASONS[:1]
        cfg.max_epochs = cfg.smoke_epochs
        cfg.n_valid_folds = 1
        cfg._smoke_single_fold = True  # type: ignore[attr-defined]
    if args.rebuild_cache and cfg.cache_dir.exists():
        shutil.rmtree(cfg.cache_dir)
        print(f"[cache] cleared {cfg.cache_dir}")
    print(
        f"[oos] train {model_name} arch={arch} "
        f"test={cfg.test_seasons} infer={oos.TEST_START}–{oos.TEST_END} "
        f"→ {cfg.model_dir}",
        flush=True,
    )
    run_pipeline(cfg)


def _fuse(recipe: Any, force: bool) -> None:
    parents = recipe.FUSE_PARENTS
    if not parents:
        return
    fuse = _load_mresearch_py("mresearch_fuse", "fuse.py")
    oos.bind_fuse(fuse)
    print(
        f"[oos] fuse {parents[0]['name']} + {parents[1]['name']} "
        f"→ {recipe.MODEL_NAME}",
        flush=True,
    )
    fuse.run(
        parents[0]["name"],
        parents[1]["name"],
        recipe.MODEL_NAME,
        force=force,
    )


def main() -> None:
    args = parse_args()
    recipe = oos.load_recipe(args.recipe)
    oos.MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    oos.CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    oos.LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for job in recipe.train_jobs():
        _train_one(
            recipe=recipe,
            model_name=job["name"],
            arch=job["arch"],
            args=args,
        )
    if recipe.FUSE_PARENTS:
        _fuse(recipe, force=args.force)


if __name__ == "__main__":
    main()
