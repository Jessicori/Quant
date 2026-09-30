#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run field updates for every dataset under data/fields, one at a time.

morning  noon panels only (two commands):
         5m/morning_v1, tick/morning_v1.
daily    all four datasets. If that day's morning fea is missing, run the
         noon panel first, then the daily panels. That is 5, 6, or 7 commands:
         5m/daily_v1, tick/daily_v1, financial/daily_v1, financial/daily_v2,
         industry/daily_v1, plus whichever of the two morning panels is not
         already on disk.

--date defaults to today in Asia/Shanghai and is always forwarded, so a
morning/daily run never falls through to a multi-year backfill. Each child
is called with --overwrite.

Examples:
    /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
      /home/wzw/Quant/data/fields/update_fields.py morning

    /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
      /home/wzw/Quant/data/fields/update_fields.py daily --date 2026-09-24
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path("/home/wzw/Quant")
FIELDS = REPO / "data" / "fields"
VENV_PYTHON = REPO / "fresearch" / "alphagen" / ".venv" / "bin" / "python"
SHANGHAI = ZoneInfo("Asia/Shanghai")

# (name, script under data/fields, extra argv before --date)
MORNING_JOBS: list[tuple[str, str, list[str]]] = [
    ("5m/morning_v1", "5m/scripts/update_fields.py", ["--panel", "morning_v1", "--overwrite"]),
    ("tick/morning_v1", "tick/scripts/update_fields.py", ["--panel", "morning_v1", "--overwrite"]),
]
DAILY_JOBS: list[tuple[str, str, list[str]]] = [
    ("5m/daily_v1", "5m/scripts/update_fields.py", ["--panel", "daily_v1", "--overwrite"]),
    ("tick/daily_v1", "tick/scripts/update_fields.py", ["--panel", "daily_v1", "--overwrite"]),
    ("financial/daily_v1", "financial/scripts/update_fields.py", ["--panel", "daily_v1", "--overwrite"]),
    ("financial/daily_v2", "financial/scripts/update_fields.py", ["--panel", "daily_v2", "--overwrite"]),
    ("industry/daily_v1", "industry/scripts/update_fields.py", ["--panel", "daily_v1", "--overwrite"]),
]
MORNING_FEA_DIR = {
    "5m/morning_v1": FIELDS / "5m" / "morning_v1" / "morning",
    "tick/morning_v1": FIELDS / "tick" / "morning_v1" / "morning",
}


def shanghai_today() -> str:
    return datetime.now(SHANGHAI).date().isoformat()


def date_tag(day: str) -> str:
    return day.replace("-", "")


def morning_fea(name: str, day: str) -> Path:
    return MORNING_FEA_DIR[name] / f"{date_tag(day)}.fea"


def jobs_for(mode: str, day: str) -> list[tuple[str, str, list[str]]]:
    if mode == "morning":
        return list(MORNING_JOBS)
    if mode == "daily":
        pending = [job for job in MORNING_JOBS if not morning_fea(job[0], day).is_file()]
        return pending + list(DAILY_JOBS)
    raise ValueError(f"unknown mode {mode!r}")


def build_command(python: Path, script: str, extra: list[str], day: str) -> list[str]:
    return [str(python), str(FIELDS / script), *extra, "--date", day]


def python_bin() -> Path:
    if VENV_PYTHON.is_file():
        return VENV_PYTHON
    return Path(sys.executable)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sequentially update field panels under data/fields",
    )
    parser.add_argument(
        "mode",
        choices=["morning", "daily"],
        help="morning=5m/tick noon panels; daily=five daily panels, morning filled in if missing",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="source day YYYY-MM-DD or YYYYMMDD (default: today, Asia/Shanghai)",
    )
    args = parser.parse_args(argv)
    day = args.date or shanghai_today()
    python = python_bin()
    jobs = jobs_for(args.mode, day)
    print(
        f"[start] mode={args.mode} date={day} jobs={len(jobs)} python={python}",
        flush=True,
    )
    for name, script, extra in jobs:
        cmd = build_command(python, script, extra, day)
        print(f"[panel] {name} -> {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    print(f"[done] mode={args.mode} date={day} jobs={len(jobs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
