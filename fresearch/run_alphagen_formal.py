#!/usr/bin/env python3
"""
AlphaGen formal / smoke launcher for bs5m_v2.

- Mining window fixed in alphagen/scripts/rl.py: 2021-01-01 ~ 2022-12-31
- Seeds run sequentially with live tqdm progress
- After all seeds: write data/formulas_RL/bs5m_v2/bs5m_v2.csv (all pool formulas)

Usage:
  cd /home/wzw/Quant/fresearch
  ./run_alphagen_formal.py --smoke
  ./run_alphagen_formal.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, List

import pandas as pd
from tqdm import tqdm

QUANT_ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = QUANT_ROOT / "fresearch" / "alphagen"
VENV_PYTHON = ALPHAGEN_ROOT / ".venv" / "bin" / "python"
RL_SCRIPT = ALPHAGEN_ROOT / "scripts" / "rl.py"

FORMAL = {
    "pool_capacity": 20,
    "seeds": (0, 1, 42),
    "steps": 250_000,
    "max_backtrack_days": 60,
    "field_root": QUANT_ROOT / "data" / "fields" / "bs5m_v2",
    "label_root": QUANT_ROOT / "label" / "label_1.fea",
    "formula_root": QUANT_ROOT / "data" / "formulas_RL" / "bs5m_v2",
}

SMOKE = {
    **FORMAL,
    "pool_capacity": 5,
    "seeds": (0,),
    "steps": 1_000,
}


def _read_progress(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _format_status(prog: dict[str, Any]) -> str:
    status = prog.get("status", "?")
    seed = prog.get("seed", "?")
    ts = prog.get("timesteps", 0)
    total = prog.get("total_timesteps", 0)
    pool_ic = prog.get("pool_ic", 0.0)
    pool_size = prog.get("pool_size", 0)
    eval_cnt = prog.get("eval_cnt", 0)
    pct = f"{100 * ts / total:.1f}%" if total else "?"
    return (
        f"status={status} seed={seed} steps={ts}/{total} ({pct}) "
        f"pool_ic={pool_ic:.4f} pool_size={pool_size} eval={eval_cnt}"
    )


def _build_cmd(cfg: dict[str, Any], seed: int, progress_file: Path) -> list[str]:
    return [
        str(VENV_PYTHON),
        str(RL_SCRIPT),
        f"--pool_capacity={cfg['pool_capacity']}",
        f"--random_seeds={seed}",
        f"--steps={cfg['steps']}",
        f"--max_backtrack_days={cfg['max_backtrack_days']}",
        f"--field_root={cfg['field_root']}",
        f"--label_root={cfg['label_root']}",
        f"--formula_root={cfg['formula_root']}",
        f"--progress_file={progress_file}",
        "--save_model_checkpoint=False",
        "--use_llm=False",
        "--use_qlib=False",
    ]


def _start_tensorboard(logdir: Path, port: int) -> subprocess.Popen | None:
    tb_bin = ALPHAGEN_ROOT / ".venv" / "bin" / "tensorboard"
    if not tb_bin.exists():
        tqdm.write("[warn] tensorboard not found in venv; skip --tensorboard")
        return None
    logdir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [str(tb_bin), "--logdir", str(logdir), "--port", str(port), "--bind_all"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tqdm.write(f"[tensorboard] http://127.0.0.1:{port}  logdir={logdir}")
    return proc


def _drain_stream(stream, buf: list[str]) -> None:
    if stream is None:
        return
    for line in stream:
        buf.append(line)


def _parse_seed_from_dirname(name: str) -> int | None:
    if not name.endswith("_rl"):
        return None
    parts = name[: -len("_rl")].split("_")
    if len(parts) < 3:
        return None
    try:
        return int(parts[-2])
    except ValueError:
        return None


def export_combined_csv(formula_root: Path, out_csv: Path | None = None) -> Path:
    """Merge all seed latest_formulas.json into {formula_root.name}.csv."""
    rows: List[dict[str, Any]] = []
    for run_dir in sorted(formula_root.glob("*_rl")):
        latest = run_dir / "latest_formulas.json"
        if not latest.exists() or latest.stat().st_size == 0:
            continue
        seed = _parse_seed_from_dirname(run_dir.name)
        raw = json.loads(latest.read_text(encoding="utf-8"))
        factors = raw.get("factors") or []
        meta = raw.get("meta") or {}
        if seed is None:
            seed = meta.get("seed")
        for fac in factors:
            fid = fac.get("id", "")
            rows.append(
                {
                    "seed": seed,
                    "uid": f"s{seed}_{fid}" if seed is not None else fid,
                    "id": fid,
                    "expr": fac.get("expr", ""),
                    "weight": fac.get("weight"),
                    "ic": fac.get("ic"),
                    "source": str(latest),
                    "pool_ic": raw.get("pool_ic"),
                    "n_factors_pool": raw.get("n_factors"),
                }
            )
    if not rows:
        raise FileNotFoundError(f"no latest_formulas.json under {formula_root}")

    out_csv = out_csv or (formula_root / f"{formula_root.name}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    tqdm.write(f"[export] {len(df)} formulas → {out_csv}")
    return out_csv


def run(cfg: dict[str, Any], *, tensorboard: bool, tb_port: int) -> int:
    if not VENV_PYTHON.exists():
        print(f"venv python not found: {VENV_PYTHON}", file=sys.stderr)
        return 1
    if not RL_SCRIPT.exists():
        print(f"rl script not found: {RL_SCRIPT}", file=sys.stderr)
        return 1
    if not Path(cfg["label_root"]).exists():
        print(f"label not found: {cfg['label_root']}", file=sys.stderr)
        return 1
    if not Path(cfg["field_root"]).exists():
        print(f"field_root not found: {cfg['field_root']}", file=sys.stderr)
        return 1

    cfg["formula_root"].mkdir(parents=True, exist_ok=True)
    progress_dir = cfg["formula_root"] / ".progress"
    progress_dir.mkdir(parents=True, exist_ok=True)

    tb_proc = None
    if tensorboard:
        tb_proc = _start_tensorboard(cfg["formula_root"] / "tensorboard", tb_port)

    seeds = cfg["seeds"]
    total_steps = cfg["steps"] * len(seeds)
    overall = tqdm(
        total=total_steps,
        desc="AlphaGen",
        unit="step",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ALPHAGEN_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONWARNINGS"] = "ignore::FutureWarning"

    failed = 0
    for seed_idx, seed in enumerate(seeds):
        progress_file = progress_dir / f"seed_{seed}.json"
        if progress_file.exists():
            progress_file.unlink()

        cmd = _build_cmd(cfg, seed, progress_file)
        tqdm.write(f"\n[run] seed={seed} ({seed_idx + 1}/{len(seeds)})")
        tqdm.write(f"      field_root={cfg['field_root']}")
        tqdm.write(f"      label_root={cfg['label_root']}")
        tqdm.write(f"      formula_root={cfg['formula_root']}")
        tqdm.write("      mining_window=2021-01-01~2022-12-31")

        stderr_buf: list[str] = []
        proc = subprocess.Popen(
            cmd,
            cwd=str(ALPHAGEN_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        threading.Thread(
            target=_drain_stream,
            args=(proc.stderr, stderr_buf),
            daemon=True,
        ).start()

        base_steps = seed_idx * cfg["steps"]
        last_ts = 0
        while proc.poll() is None:
            prog = _read_progress(progress_file)
            ts = int(prog.get("timesteps", 0))
            if ts >= last_ts:
                overall.n = min(base_steps + ts, total_steps)
                overall.set_postfix_str(_format_status(prog), refresh=True)
                last_ts = ts
            time.sleep(0.5)

        overall.n = min(base_steps + cfg["steps"], total_steps)
        overall.refresh()

        if proc.returncode != 0:
            failed += 1
            err = "".join(stderr_buf)
            tqdm.write(f"[error] seed={seed} exit={proc.returncode}")
            if err.strip():
                tqdm.write(err.strip()[-2000:])
        else:
            prog = _read_progress(progress_file)
            tqdm.write(f"[done] seed={seed} {_format_status(prog)}")
            out_dir = prog.get("output_dir")
            if out_dir:
                tqdm.write(f"       formulas -> {out_dir}/latest_formulas.json")
                # Keep latest + final step json only.
                out_path = Path(out_dir)
                keep_steps = {
                    int(prog.get("timesteps", -1)),
                    int(cfg["steps"]),
                }
                for p in out_path.glob("*_steps_formulas.json"):
                    try:
                        steps_n = int(p.name.split("_")[0])
                    except ValueError:
                        p.unlink(missing_ok=True)
                        continue
                    if steps_n not in keep_steps:
                        p.unlink(missing_ok=True)

    overall.close()

    if failed == 0:
        try:
            export_combined_csv(cfg["formula_root"])
        except Exception as e:
            tqdm.write(f"[warn] combined csv export failed: {e}")
            failed += 1

    if tb_proc is not None:
        tqdm.write("[tensorboard] still running; Ctrl+C here will not stop training child if already finished")
        tqdm.write(f"[tensorboard] view: http://127.0.0.1:{tb_port}")

    if failed:
        tqdm.write(f"[summary] {failed} failure(s)")
        return 1
    tqdm.write(f"[summary] all {len(seeds)} seed run(s) completed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AlphaGen formal/smoke run (bs5m_v2)")
    parser.add_argument("--smoke", action="store_true", help="quick smoke: pool=5, steps=1000, seed=0")
    parser.add_argument("--tensorboard", action="store_true", help="start TensorBoard in background")
    parser.add_argument("--tensorboard_port", type=int, default=6006)
    parser.add_argument("--pool_capacity", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seeds", type=str, default=None, help="comma-separated, e.g. 0,1,42")
    parser.add_argument(
        "--export_csv_only",
        action="store_true",
        help="only rebuild bs5m_v2.csv from existing *_rl/latest_formulas.json",
    )
    args = parser.parse_args()

    cfg = dict(SMOKE if args.smoke else FORMAL)
    if args.pool_capacity is not None:
        cfg["pool_capacity"] = args.pool_capacity
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.seeds is not None:
        cfg["seeds"] = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    if args.export_csv_only:
        export_combined_csv(cfg["formula_root"])
        return 0

    mode = "smoke" if args.smoke else "formal"
    tqdm.write(
        f"[config] mode={mode} pool={cfg['pool_capacity']} steps={cfg['steps']} "
        f"seeds={cfg['seeds']} backtrack={cfg['max_backtrack_days']}"
    )
    tqdm.write(f"         field={cfg['field_root']}")
    tqdm.write(f"         label={cfg['label_root']}")
    tqdm.write(f"         formulas={cfg['formula_root']}")
    return run(cfg, tensorboard=args.tensorboard, tb_port=args.tensorboard_port)


if __name__ == "__main__":
    raise SystemExit(main())
