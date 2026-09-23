#!/usr/bin/env python3
"""Update or backfill every industry field panel under data/fields/industry/.

Scans industry/daily_v* for compute_*_fields.py at the batch root and
forwards the same date / skip / overwrite flags. Batches without a compute
script are skipped.

Examples:
    python3 /home/wzw/Quant/data/fields/industry/scripts/update_fields.py \\
      --date 2026-09-18 --overwrite

    python3 /home/wzw/Quant/data/fields/industry/scripts/update_fields.py \\
      --panel daily_v1 --start 2020-01-02 --skip-existing
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


INDUSTRY_FIELD_ROOT = Path("/home/wzw/Quant/data/fields/industry")


def discover_panels() -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for pattern in ("morning_v*", "daily_v*"):
        for batch_dir in sorted(INDUSTRY_FIELD_ROOT.glob(pattern)):
            if not batch_dir.is_dir():
                continue
            scripts = sorted(batch_dir.glob("compute_*_fields.py"))
            if scripts:
                found.append((batch_dir.name, scripts[0]))
    return found


def normalize_panel(value: str) -> str:
    name = value.strip().strip("/")
    if name.startswith("industry/"):
        name = name[len("industry/") :]
    return name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Update all industry field panels")
    dates = parser.add_mutually_exclusive_group(required=True)
    dates.add_argument("--date", help="single source day YYYYMMDD or YYYY-MM-DD")
    dates.add_argument("--start", help="inclusive start date")
    parser.add_argument("--end", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--panel", help="limit to one panel, e.g. daily_v1")
    parser.add_argument("--symbols", default=None, help="forwarded to compute scripts")
    args = parser.parse_args(argv)

    panels = discover_panels()
    if args.panel:
        wanted = normalize_panel(args.panel)
        panels = [(name, script) for name, script in panels if name == wanted]
        if not panels:
            known = ", ".join(name for name, _ in discover_panels()) or "(none)"
            raise SystemExit(f"unknown panel {args.panel!r}; known: {known}")

    if not panels:
        print(f"[done] no industry panels with compute scripts under {INDUSTRY_FIELD_ROOT}")
        return 0

    forwarded: list[str] = []
    if args.date:
        forwarded.extend(["--date", args.date])
    elif args.start:
        forwarded.extend(["--start", args.start])
    if args.end:
        forwarded.extend(["--end", args.end])
    if args.skip_existing:
        forwarded.append("--skip-existing")
    if args.overwrite:
        forwarded.append("--overwrite")
    if args.symbols:
        forwarded.extend(["--symbols", args.symbols])

    for name, script in panels:
        cmd = [sys.executable, str(script), *forwarded]
        print(f"[panel] {name} -> {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    print(f"[done] panels={len(panels)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
