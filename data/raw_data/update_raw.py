#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run AmazingData pull scripts for every raw_data dataset, one at a time.

The Xingyao account allows a single login, so datasets are sequential.

morning  noon panels: 5m, tick.
         1d is daily-only. adj_factor / financial / industry have no morning pull.
daily    after the close, every dataset:
         1d, 5m, tick, adj_factor, financial, industry.

--date defaults to today in Asia/Shanghai and is always forwarded, so a
morning/daily run never falls through to a multi-year backfill.

Examples:
    /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
      /home/wzw/Quant/data/raw_data/update_raw.py morning

    /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
      /home/wzw/Quant/data/raw_data/update_raw.py daily --date 2026-09-24
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path("/home/wzw/Quant")
SCRIPTS = REPO / "scripts"
VENV_PYTHON = REPO / "fresearch" / "alphagen" / ".venv" / "bin" / "python"
SHANGHAI = ZoneInfo("Asia/Shanghai")

# (dataset, script, extra argv before --date). None script-mode means the
# child has no morning/daily positional argument.
MORNING_JOBS: list[tuple[str, str, list[str]]] = [
    ("5m", "xy_sz_5m.py", ["morning"]),
    ("tick", "xy_sz_tick.py", ["morning"]),
]
DAILY_JOBS: list[tuple[str, str, list[str]]] = [
    ("1d", "xy_sz_1d.py", ["daily"]),
    ("5m", "xy_sz_5m.py", ["daily"]),
    ("tick", "xy_sz_tick.py", ["daily"]),
    ("adj_factor", "xy_sz_adj_factor.py", []),
    ("financial", "xy_sz_financial.py", ["daily"]),
    ("industry", "xy_sz_industry.py", ["daily"]),
]


def shanghai_today() -> str:
    return datetime.now(SHANGHAI).date().isoformat()


def jobs_for(mode: str) -> list[tuple[str, str, list[str]]]:
    if mode == "morning":
        return list(MORNING_JOBS)
    if mode == "daily":
        return list(DAILY_JOBS)
    raise ValueError(f"unknown mode {mode!r}")


def build_command(python: Path, script: str, extra: list[str], day: str) -> list[str]:
    return [str(python), str(SCRIPTS / script), *extra, "--date", day]


def python_bin() -> Path:
    if VENV_PYTHON.is_file():
        return VENV_PYTHON
    return Path(sys.executable)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sequentially pull every raw_data dataset from AmazingData",
    )
    parser.add_argument(
        "mode",
        choices=["morning", "daily"],
        help="morning=5m/tick noon panels; daily=all six datasets after the close",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="session date YYYY-MM-DD or YYYYMMDD (default: today, Asia/Shanghai)",
    )
    args = parser.parse_args(argv)
    day = args.date or shanghai_today()
    python = python_bin()
    jobs = jobs_for(args.mode)
    print(
        f"[start] mode={args.mode} date={day} datasets={len(jobs)} python={python}",
        flush=True,
    )
    for name, script, extra in jobs:
        cmd = build_command(python, script, extra, day)
        print(f"[dataset] {name} -> {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    print(f"[done] mode={args.mode} date={day} datasets={len(jobs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
