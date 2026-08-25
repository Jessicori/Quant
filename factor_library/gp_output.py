"""Write GP results as temporary factor-library candidates."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .registry import expression_hash


_NUMBERED_DIR_RE = re.compile(r"^(\d+)$")


def _next_candidate_dir(root: Path) -> tuple[int, Path]:
    """Reserve the next numeric candidate directory atomically."""
    root.mkdir(parents=True, exist_ok=True)
    while True:
        numbers = [
            int(match.group(1))
            for path in root.iterdir()
            if path.is_dir()
            and (match := _NUMBERED_DIR_RE.fullmatch(path.name)) is not None
        ]
        number = max(numbers, default=0) + 1
        candidate_dir = root / f"{number:03d}"
        try:
            candidate_dir.mkdir()
        except FileExistsError:
            # Another GP process reserved this number; rescan and retry.
            continue
        return number, candidate_dir


def _relative_project_path(path: Path, project_root: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def infer_field_batch(field_root: Path) -> str:
    """Read the field batch identifier from feature metadata."""
    feature_meta = field_root / "meta" / "feature_list.json"
    if feature_meta.is_file():
        payload = json.loads(feature_meta.read_text(encoding="utf-8"))
        batch = payload.get("batch")
        if batch:
            return str(batch)
    return field_root.name


def infer_availability(field_root: Path) -> str:
    """Infer availability from the directory consumed by the GP loader."""
    daily_dir = field_root / "daily"
    morning_dir = field_root / "morning"
    if daily_dir.exists():
        return "daily"
    if morning_dir.exists():
        return "morning"
    raise FileNotFoundError(
        f"cannot infer factor availability: neither {daily_dir} nor {morning_dir} exists"
    )


def write_gp_candidates(
    records: Sequence[Mapping[str, Any]],
    *,
    output_root: Path,
    field_root: Path,
    label_root: Path,
    project_root: Path,
    availability: str | None = None,
    raw_data: str | None = None,
    field_batch: str | None = None,
    validation_start: str = "2021-01-01",
    validation_end: str = "2023-12-31",
) -> list[Path]:
    """Create one metadata-only candidate directory for each GP record."""
    if raw_data is None and field_batch is None:
        field_batch = infer_field_batch(field_root)
    if availability is None:
        availability = infer_availability(field_root)
    if availability not in {"daily", "morning"}:
        raise ValueError(f"unsupported availability={availability!r}")

    label_path = _relative_project_path(label_root, project_root)
    label_definition = {
        "name": label_root.stem,
        "path": label_path,
        "description": "按当前项目约定计算的未来收益标签",
    }
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    output_paths: list[Path] = []

    for record in records:
        formula = str(record["expr"])
        number, candidate_dir = _next_candidate_dir(output_root)
        metadata = {
            "schema_version": 2,
            "status": "candidate",
            "source_candidate_id": (
                f"TMP-{datetime.now().astimezone():%Y%m%d}-{number:03d}"
            ),
            "name": "",
            "meaning": "",
            "formula": formula,
            "source_type": "gp",
            "expression_hash": expression_hash(formula),
            "raw_data": raw_data,
            "field_batch": field_batch,
            "label_definition": label_definition,
            "availability": availability,
            "generated_at": generated_at,
            "validated_at": None,
            "code_commit": "",
            "validation_config": {
                "validation_start": validation_start,
                "validation_end": validation_end,
            },
        }
        try:
            metadata_path = candidate_dir / "metadata.json"
            temp_metadata_path = candidate_dir / "metadata.json.tmp"
            temp_metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temp_metadata_path.replace(metadata_path)
        except Exception:
            shutil.rmtree(candidate_dir, ignore_errors=True)
            raise
        output_paths.append(candidate_dir)
    return output_paths
