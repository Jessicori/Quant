"""注册表快照导出工具。"""

from __future__ import annotations

from pathlib import Path

from .paths import resolve_library_root
from .registry import FactorRegistry


def export_registry(
    root: str | Path | None = None,
    output: str | Path | None = None,
) -> Path:
    library_root = resolve_library_root(root)
    registry = FactorRegistry(library_root)
    target = Path(output) if output is not None else library_root / "factors.json"
    return registry.export_manifest(target)
