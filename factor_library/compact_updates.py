"""Merge daily factor-value increments into per-factor base parquet files.

Examples:
    python3 -m factor_library.compact_updates
    python3 -m factor_library.compact_updates --availability daily
    python3 -m factor_library.compact_updates --availability morning
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .library import FactorLibrary
from .paths import FACTOR_ZOO_ROOT


AVAILABILITIES = ("daily", "morning")


def compact_updates(
    *,
    library_root: str | Path | None = None,
    availability: str | None = None,
    rebuild_index: bool = True,
) -> dict[str, object]:
    """Fold ``updates/`` partitions into ``values/<availability>/<id>/v*.parquet``."""
    if availability is not None and availability not in AVAILABILITIES:
        raise ValueError(f"unsupported availability={availability!r}")

    library = FactorLibrary(library_root or FACTOR_ZOO_ROOT)
    updates_root = library.store.updates_root
    before_paths = (
        list(updates_root.glob("*/*/part-*.parquet"))
        + list(updates_root.glob("availability=*/date=*/part-*.parquet"))
    )
    if availability is not None:
        before_paths = [
            path
            for path in before_paths
            if availability in path.parts
            or f"availability={availability}" in path.parts
        ]

    compacted = library.compact_updates(
        availability,
        rebuild_index=rebuild_index,
    )
    remaining = (
        list(updates_root.glob("*/*/part-*.parquet"))
        + list(updates_root.glob("availability=*/date=*/part-*.parquet"))
    )
    if availability is not None:
        remaining = [
            path
            for path in remaining
            if availability in path.parts
            or f"availability={availability}" in path.parts
        ]

    return {
        "library_root": str(library.root),
        "availability": availability or "all",
        "update_files_before": len(before_paths),
        "compacted_files": compacted,
        "update_files_remaining": len(remaining),
        "rebuild_index": rebuild_index,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge factorZoo/updates into factorZoo/values base parquet files"
    )
    parser.add_argument(
        "--library-root",
        default=str(FACTOR_ZOO_ROOT),
        help="formal factor library root (default: factor_library/factorZoo)",
    )
    parser.add_argument(
        "--availability",
        choices=AVAILABILITIES,
        default=None,
        help="only compact daily or morning updates (default: both)",
    )
    parser.add_argument(
        "--no-rebuild-index",
        action="store_true",
        help="skip rebuilding date/code indexes after compaction",
    )
    args = parser.parse_args()

    try:
        report = compact_updates(
            library_root=args.library_root,
            availability=args.availability,
            rebuild_index=not args.no_rebuild_index,
        )
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"[done] availability={report['availability']} "
        f"compacted={report['compacted_files']} "
        f"before={report['update_files_before']} "
        f"remaining={report['update_files_remaining']} "
        f"library={report['library_root']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
