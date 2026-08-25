#!/usr/bin/env python3
"""
Gplearn formal / smoke launcher for bs5m_v2 → factor_library/tmp.

- Mining window: 2021-01-04 ~ 2022-12-31
- Seeds run sequentially with live tqdm progress (same pattern as run_alphagen_formal.py)
- During each run: write numbered candidate metadata under factor_library/tmp,
  while asynchronously invoking factor_library.validate_candidate for every candidate.

Usage:
  cd /home/wzw/Quant/fresearch
  ./run_gplearn_formal.py --smoke
  ./run_gplearn_formal.py

  # 后台（与常用 RL 挂法一致）:
  nohup ./run_gplearn_formal.py > /tmp/gp_formal.log 2>&1 &
  # 看进度:
  cat /home/wzw/Quant/factor_library/tmp/.gp_progress/seed_*.json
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
from typing import Any

from tqdm import tqdm

QUANT_ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = QUANT_ROOT / "fresearch" / "alphagen"
GP_ROOT = QUANT_ROOT / "fresearch" / "GplearnFramework"
VENV_PYTHON = ALPHAGEN_ROOT / ".venv" / "bin" / "python"
GP_SCRIPT = GP_ROOT / "scripts" / "gp.py"
VALIDATOR_MODULE = "factor_library.validate_candidate"

FORMAL = {
    "populations": 128,
    "gens": 32,
    "tournament_size": 20,
    "max_factors": 100,
    "factor_input_ratio": 1.0,
    "seeds": (0, 1, 42),
    "max_backtrack_days": 60,
    "field_root": QUANT_ROOT / "data" / "fields" / "bs5m_v2",
    "label_root": QUANT_ROOT / "label" / "label_1.fea",
    "formula_root": QUANT_ROOT / "factor_library" / "tmp",
    "start_date": "20210104",
    "end_date": "20221231",
}

SMOKE = {
    **FORMAL,
    "populations": 8,
    "gens": 1,
    "tournament_size": 3,
    "max_factors": 10,
    "seeds": (0,),
}


def _read_progress(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _format_status(prog: dict[str, Any]) -> str:
    status = prog.get("status", "?")
    seed = prog.get("seed", "?")
    gen = prog.get("gen", 0)
    total = prog.get("total_gens", 0)
    best_ic = float(prog.get("best_ic", 0.0) or 0.0)
    pool_size = prog.get("pool_size", 0)
    eval_cnt = prog.get("eval_cnt", 0)
    pct = f"{100 * gen / total:.1f}%" if total else "?"
    return (
        f"status={status} seed={seed} gen={gen}/{total} ({pct}) "
        f"best_ic={best_ic:.4f} n_pass={pool_size} eval={eval_cnt}"
    )


def _build_cmd(
    cfg: dict[str, Any],
    seed: int,
    progress_file: Path,
    *,
    max_factors: int | None = None,
) -> list[str]:
    return [
        str(VENV_PYTHON),
        str(GP_SCRIPT),
        f"--populations={cfg['populations']}",
        f"--gens={cfg['gens']}",
        f"--tournament_size={cfg['tournament_size']}",
        f"--max_factors={cfg['max_factors'] if max_factors is None else max_factors}",
        f"--factor_input_ratio={cfg['factor_input_ratio']}",
        f"--seed={seed}",
        f"--max_backtrack_days={cfg['max_backtrack_days']}",
        f"--field_root={cfg['field_root']}",
        f"--label_root={cfg['label_root']}",
        f"--formula_root={cfg['formula_root']}",
        f"--start_date={cfg['start_date']}",
        f"--end_date={cfg['end_date']}",
        f"--progress_file={progress_file}",
        "--num_workers=0",
    ]


def _drain_stream(stream, buf: list[str]) -> None:
    if stream is None:
        return
    for line in stream:
        buf.append(line)


def _dispatch_validation(
    candidate_dir: Path,
    cfg: dict[str, Any],
    env: dict[str, str],
) -> int:
    """Start validation in the background without waiting for its metrics."""
    field_root = Path(cfg["field_root"])
    cmd = [
        str(VENV_PYTHON),
        "-m",
        VALIDATOR_MODULE,
        "--metadata",
        str(candidate_dir / "metadata.json"),
        "--field-root",
        str(field_root.parent),
        "--max-backtrack-days",
        str(cfg["max_backtrack_days"]),
    ]
    log_path = candidate_dir / "validation.log"
    log_file = log_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            cmd,
            cwd=str(QUANT_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_file.close()
    job_payload = {
        "status": "running",
        "pid": process.pid,
        "command": cmd,
        "log": str(log_path),
    }
    (candidate_dir / "validation_job.json").write_text(
        json.dumps(job_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tqdm.write(f"[validation-dispatched] {candidate_dir} pid={process.pid}")
    return process.pid


def _candidate_dirs(root: Path) -> set[Path]:
    return {
        path.parent
        for path in root.glob("[0-9]*/metadata.json")
        if path.parent.is_dir()
    }


def _dispatch_new_candidates(
    root: Path,
    seen: set[Path],
    cfg: dict[str, Any],
    env: dict[str, str],
) -> int:
    dispatched = 0
    for candidate_dir in sorted(_candidate_dirs(root) - seen):
        _dispatch_validation(candidate_dir, cfg, env)
        seen.add(candidate_dir)
        dispatched += 1
    return dispatched


def run(cfg: dict[str, Any]) -> int:
    if not VENV_PYTHON.exists():
        print(f"venv python not found: {VENV_PYTHON}", file=sys.stderr)
        return 1
    if not GP_SCRIPT.exists():
        print(f"gp script not found: {GP_SCRIPT}", file=sys.stderr)
        return 1

    cfg["formula_root"].mkdir(parents=True, exist_ok=True)
    progress_dir = cfg["formula_root"] / ".gp_progress"
    progress_dir.mkdir(parents=True, exist_ok=True)

    seeds = cfg["seeds"]
    overall = tqdm(
        total=len(seeds) * cfg["gens"],
        desc="Gplearn",
        unit="gen",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(QUANT_ROOT),
            str(ALPHAGEN_ROOT),
            str(GP_ROOT),
            env.get("PYTHONPATH", ""),
        ]
    )
    env["PYTHONUNBUFFERED"] = "1"

    failed = 0
    validation_dispatched = 0
    candidate_write_errors = 0
    produced_total = 0
    for seed_idx, seed in enumerate(seeds):
        remaining = cfg["max_factors"] - produced_total
        if remaining <= 0:
            tqdm.write(
                f"[skip] max_factors={cfg['max_factors']} reached before seed={seed}"
            )
            break
        progress_file = progress_dir / f"seed_{seed}.json"
        if progress_file.exists():
            progress_file.unlink()

        candidate_root = Path(cfg["formula_root"])
        seen_candidates = _candidate_dirs(candidate_root)
        cmd = _build_cmd(cfg, seed, progress_file, max_factors=remaining)
        tqdm.write(f"\n[run] seed={seed} ({seed_idx + 1}/{len(seeds)})")
        tqdm.write(f"      field_root={cfg['field_root']}")
        tqdm.write(f"      label_root={cfg['label_root']}")
        tqdm.write(f"      candidate_root={cfg['formula_root']}")
        tqdm.write("      mining_window=2021-01-04~2022-12-31")

        stderr_buf: list[str] = []
        proc = subprocess.Popen(
            cmd,
            cwd=str(GP_ROOT),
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

        last_gen = 0
        current_seed_dispatched = 0
        while proc.poll() is None:
            current_seed_dispatched += _dispatch_new_candidates(
                candidate_root,
                seen_candidates,
                cfg,
                env,
            )
            prog = _read_progress(progress_file)
            gen = int(prog.get("gen", 0))
            if gen >= last_gen:
                overall.n = min(seed_idx * cfg["gens"] + gen, overall.total)
                overall.set_postfix_str(_format_status(prog), refresh=True)
                last_gen = gen
            time.sleep(0.5)

        # Catch candidates created immediately before the GP process exited.
        current_seed_dispatched += _dispatch_new_candidates(
            candidate_root,
            seen_candidates,
            cfg,
            env,
        )
        overall.n = min((seed_idx + 1) * cfg["gens"], overall.total)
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
                tqdm.write(f"       candidates -> {out_dir}")
            write_errors = int(prog.get("n_candidate_write_errors", 0) or 0)
            if write_errors:
                candidate_write_errors += write_errors
                tqdm.write(
                    f"       skipped {write_errors} candidate metadata write error(s)"
                )
            validation_dispatched += current_seed_dispatched
            produced_total += current_seed_dispatched
            prog["status"] = "validation_dispatched"
            prog["validation_dispatched"] = current_seed_dispatched
            progress_file.write_text(
                json.dumps(prog, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    overall.close()

    if failed:
        tqdm.write(f"[summary] {failed} failure(s)")
        return 1
    tqdm.write(
        f"[summary] generated {produced_total} temporary candidate(s); "
        f"validation_dispatched={validation_dispatched}; "
        f"candidate_write_errors={candidate_write_errors}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gplearn formal/smoke run (bs5m_v2)")
    parser.add_argument("--smoke", action="store_true", help="quick smoke: pop=8, gens=1, seed=0")
    parser.add_argument("--populations", type=int, default=None)
    parser.add_argument("--gens", type=int, default=None)
    parser.add_argument("--max_factors", type=int, default=None)
    parser.add_argument("--seeds", type=str, default=None, help="comma-separated, e.g. 0,1,42")
    args = parser.parse_args()

    cfg = dict(SMOKE if args.smoke else FORMAL)
    if args.populations is not None:
        cfg["populations"] = args.populations
    if args.gens is not None:
        cfg["gens"] = args.gens
    if args.max_factors is not None:
        cfg["max_factors"] = args.max_factors
    if args.seeds is not None:
        cfg["seeds"] = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    mode = "smoke" if args.smoke else "formal"
    tqdm.write(
        f"[config] mode={mode} pop={cfg['populations']} gens={cfg['gens']} "
        f"tourn={cfg['tournament_size']} feat_ratio={cfg['factor_input_ratio']} "
        f"max_factors={cfg['max_factors']} seeds={cfg['seeds']} "
        f"backtrack={cfg['max_backtrack_days']}"
    )
    tqdm.write(f"         field={cfg['field_root']}")
    tqdm.write(f"         label={cfg['label_root']}")
    tqdm.write(f"         candidates={cfg['formula_root']}")
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
