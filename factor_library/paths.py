"""Canonical paths for the temporary and formal factor-library layers."""

from __future__ import annotations

from pathlib import Path


FACTOR_LIBRARY_ROOT = Path(__file__).resolve().parent
FACTOR_ZOO_ROOT = FACTOR_LIBRARY_ROOT / "factorZoo"


def resolve_library_root(root: str | Path | None = None) -> Path:
    """Resolve the formal library root while keeping the old root compatible."""
    if root is None:
        return FACTOR_ZOO_ROOT
    path = Path(root).expanduser()
    try:
        if path.resolve() == FACTOR_LIBRARY_ROOT.resolve():
            return FACTOR_ZOO_ROOT
    except OSError:
        pass
    return path
