"""Promote approved temporary factor candidates into the factor library.

Usage:
    # Ingest every approved tmp/001+ candidate in numeric order.
    python3 -m factor_library.ingest_candidate

    # Ingest one candidate only.
    python3 -m factor_library.ingest_candidate \
        /home/wzw/Quant/factor_library/tmp/001
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .library import FactorLibrary
from .registry import expression_hash
from .validate_candidate import (
    CandidateValidationError,
    discover_tmp_candidates,
    evaluate_factor_values,
)


QUANT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY_ROOT = QUANT_ROOT / "factor_library" / "factorZoo"
DEFAULT_CALC_START = "2021-01-01"
FACTOR_ID_RE = re.compile(r"^FL(\d+)$")


class CandidateIngestError(RuntimeError):
    """Raised when a temporary candidate is not ready for ingestion."""


def _date_text(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")


def _date_iso(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _next_day(value: str) -> str:
    return (pd.Timestamp(value) + timedelta(days=1)).strftime("%Y-%m-%d")


def _previous_day(value: str) -> str:
    return (pd.Timestamp(value) - timedelta(days=1)).strftime("%Y-%m-%d")


def _latest_raw_daily_date(raw_root: Path) -> str:
    """Return the latest completed SZSE raw daily panel date."""
    directory = raw_root / "1d" / "fea"
    dates = [
        _date_iso(path.stem.removeprefix("sz_daily_"))
        for path in directory.glob("sz_daily_*.fea")
        if path.stem.removeprefix("sz_daily_").isdigit()
        and len(path.stem.removeprefix("sz_daily_")) == 8
    ]
    if not dates:
        raise CandidateIngestError(
            f"no sz_daily_YYYYMMDD.fea files found under {directory}"
        )
    return max(dates)


def _load_candidate(candidate_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata_path = candidate_dir / "metadata.json"
    report_path = candidate_dir / "validation_report.json"
    if not metadata_path.is_file():
        raise CandidateIngestError(f"metadata.json not found: {metadata_path}")
    if not report_path.is_file():
        raise CandidateIngestError(
            f"validation_report.json not found: {report_path}; "
            "run candidate validation before ingestion"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if metadata.get("status") not in (None, "candidate"):
        raise CandidateIngestError(
            f"candidate metadata status must be candidate, got {metadata.get('status')!r}"
        )
    candidate_id = metadata.get("source_candidate_id")
    if not candidate_id:
        raise CandidateIngestError("metadata.source_candidate_id is required")
    if report.get("source_candidate_id") != candidate_id:
        raise CandidateIngestError("validation report does not match source_candidate_id")
    formula = str(metadata.get("formula", ""))
    declared_hash = str(metadata.get("expression_hash", ""))
    report_hash = str(report.get("expression_hash", ""))
    expected_hash = expression_hash(formula)
    if declared_hash and declared_hash != expected_hash:
        raise CandidateIngestError("metadata expression_hash does not match formula")
    if report_hash and report_hash != expected_hash:
        raise CandidateIngestError("validation report expression_hash does not match formula")
    for key in ("monthly_mean_ic", "monthly_mean_icir", "factor_missing_probability"):
        value = report.get(key)
        if value is None or not np.isfinite(float(value)):
            raise CandidateIngestError(f"validation report missing finite {key}")
    return metadata, report


def _next_factor_id(library: FactorLibrary) -> str:
    used: set[int] = set()
    for row in library.registry.list_factors(include_candidates=True):
        match = FACTOR_ID_RE.fullmatch(str(row.get("factor_id") or ""))
        if match:
            used.add(int(match.group(1)))
    number = 1
    while number in used:
        number += 1
    return f"FL{number:06d}"


def _load_reusable_values(candidate_dir: Path, start: str, end: str) -> pd.DataFrame:
    path = candidate_dir / "validation_values.fea"
    if not path.is_file():
        raise CandidateIngestError(f"validation_values.fea not found: {path}")
    values = pd.read_feather(path)
    required = {"date", "code", "value"}
    missing = required - set(values.columns)
    if missing:
        raise CandidateIngestError(f"validation values missing columns: {sorted(missing)}")
    values = values[["date", "code", "value"]].copy()
    values["date"] = values["date"].map(_date_text)
    values["code"] = values["code"].astype(str)
    values["value"] = pd.to_numeric(values["value"], errors="coerce")
    values = values[(values["date"] >= start) & (values["date"] <= end)]
    return values.dropna(subset=["value"])


def _compute_full_values(
    metadata: dict[str, Any],
    candidate_dir: Path,
    *,
    calc_start: str,
    calc_end: str,
    quant_root: Path,
    raw_root: Path | None,
    field_root: Path | None,
) -> pd.DataFrame:
    config = metadata.get("validation_config") or {}
    validation_start = _date_iso(config["validation_start"])
    validation_end = _date_iso(config["validation_end"])
    pieces = [
        _load_reusable_values(
            candidate_dir, _date_text(validation_start), _date_text(validation_end)
        )
    ]

    calculation_metadata = dict(metadata)
    calculation_metadata["validation_config"] = {
        "validation_start": calc_start,
        "validation_end": calc_end,
    }
    missing_windows: list[tuple[str, str]] = []
    if calc_start < validation_start:
        missing_windows.append((calc_start, _previous_day(validation_start)))
    if validation_end < calc_end:
        missing_windows.append((_next_day(validation_end), calc_end))
    for window_start, window_end in missing_windows:
        if window_start > window_end:
            continue
        try:
            pieces.append(
                evaluate_factor_values(
                    calculation_metadata,
                    quant_root=quant_root,
                    raw_root=raw_root,
                    field_root=field_root,
                    window_start=window_start,
                    window_end=window_end,
                )
            )
        except CandidateValidationError as exc:
            if any(
                message in str(exc)
                for message in (
                    "no daily source files found",
                    "no factor data in validation window",
                    "no overlapping dates across factor sources",
                )
            ):
                continue
            raise

    values = pd.concat(pieces, ignore_index=True)
    values["date"] = values["date"].map(_date_text)
    values["code"] = values["code"].astype(str)
    values["value"] = pd.to_numeric(values["value"], errors="coerce")
    if "source_available" in values.columns:
        values["source_available"] = values["source_available"].fillna(True).astype(bool)
        values = values[values["source_available"]].drop(columns=["source_available"])
    values = values.dropna(subset=["value"])
    values = values[
        (values["date"] >= _date_text(calc_start))
        & (values["date"] <= _date_text(calc_end))
    ]
    return (
        values[["date", "code", "value"]]
        .drop_duplicates(["date", "code"], keep="last")
        .sort_values(["date", "code"])
        .reset_index(drop=True)
    )


def ingest_candidate(
    candidate_dir: str | Path,
    *,
    library_root: str | Path = DEFAULT_LIBRARY_ROOT,
    factor_id: str | None = None,
    calc_start: str = DEFAULT_CALC_START,
    calc_end: str | None = None,
    quant_root: Path = QUANT_ROOT,
    raw_root: Path | None = None,
    field_root: Path | None = None,
) -> dict[str, Any]:
    candidate_dir = Path(candidate_dir).expanduser().resolve()
    metadata, report = _load_candidate(candidate_dir)
    calc_start = _date_iso(calc_start)
    calc_end = _date_iso(calc_end or date.today().isoformat())
    if calc_start > calc_end:
        raise CandidateIngestError("calc_start must not be after calc_end")

    library = FactorLibrary(library_root)
    candidate_id = str(metadata["source_candidate_id"])
    if library.registry.get_record(candidate_id) is not None:
        raise CandidateIngestError(f"candidate already exists in registry: {candidate_id}")
    factor_id = factor_id or _next_factor_id(library)

    formal_metadata = dict(metadata)
    formal_metadata.pop("validation_config", None)
    formal_metadata["validation_ic"] = float(report["monthly_mean_ic"])
    formal_metadata["validation_icir"] = float(report["monthly_mean_icir"])
    formal_metadata["validation_missing_rate"] = float(
        report["factor_missing_probability"]
    )

    values = _compute_full_values(
        formal_metadata | {
            "validation_config": metadata.get("validation_config", {})
        },
        candidate_dir,
        calc_start=calc_start,
        calc_end=calc_end,
        quant_root=quant_root,
        raw_root=raw_root,
        field_root=field_root,
    )
    if values.empty:
        raise CandidateIngestError("no factor values available for formal ingestion")

    library.register_candidate(formal_metadata, candidate_id=candidate_id)
    library.record_validation(
        candidate_id,
        metrics={
            "validation_ic": formal_metadata["validation_ic"],
            "validation_icir": formal_metadata["validation_icir"],
            "validation_missing_rate": formal_metadata["validation_missing_rate"],
        },
        config={},
        passed=True,
    )
    active = library.promote_candidate(candidate_id, factor_id, values)
    active["calculation_window"] = {"start": calc_start, "end": calc_end}
    return active


def ingest_tmp_candidates(
    *,
    tmp_root: str | Path,
    library_root: str | Path = DEFAULT_LIBRARY_ROOT,
    calc_start: str = DEFAULT_CALC_START,
    calc_end: str | None = None,
    quant_root: Path = QUANT_ROOT,
    raw_root: Path | None = None,
    field_root: Path | None = None,
    summary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Sequentially promote every validated tmp/001+ candidate.

    Existing candidates are skipped so an interrupted batch can be resumed by
    rerunning the same command.  Per-candidate failures are recorded and do
    not prevent later candidates from being processed.

    Each successful promote incrementally unions that factor's ``(date, code)``
    into the canonical index.  After the batch finishes, daily and morning
    indexes are rebuilt from all stored files so the union matches disk.
    """
    tmp_root = Path(tmp_root).expanduser().resolve()
    raw_root = raw_root or quant_root / "data" / "raw_data"
    resolved_calc_end = _date_iso(calc_end) if calc_end else _latest_raw_daily_date(raw_root)
    try:
        candidates = discover_tmp_candidates(tmp_root)
    except FileNotFoundError as exc:
        raise CandidateIngestError(str(exc)) from exc
    if not candidates:
        raise CandidateIngestError(f"no tmp/001+ candidates found under {tmp_root}")

    results: list[dict[str, Any]] = []
    for candidate_dir in candidates:
        started = time.perf_counter()
        try:
            active = ingest_candidate(
                candidate_dir,
                library_root=library_root,
                calc_start=calc_start,
                calc_end=resolved_calc_end,
                quant_root=quant_root,
                raw_root=raw_root,
                field_root=field_root,
            )
            result = {
                "candidate": candidate_dir.name,
                "status": "ok",
                "factor_id": active["factor_id"],
                "version": active["version"],
                "value_store_path": active["value_store_path"],
            }
            print(
                f"[done] candidate={candidate_dir.name} "
                f"factor={active['factor_id']} v{active['version']}",
                flush=True,
            )
        except CandidateIngestError as exc:
            message = str(exc)
            result = {
                "candidate": candidate_dir.name,
                "status": "skipped"
                if "candidate already exists in registry" in message
                else "error",
                "error": message,
            }
            print(
                f"[{result['status']}] candidate={candidate_dir.name}: {message}",
                flush=True,
            )
        except Exception as exc:
            result = {
                "candidate": candidate_dir.name,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(
                f"[error] candidate={candidate_dir.name}: {result['error']}",
                flush=True,
            )
        result["seconds"] = round(time.perf_counter() - started, 1)
        results.append(result)

    library = FactorLibrary(library_root)
    index_rebuild: dict[str, Any] = {}
    for availability in ("daily", "morning"):
        started_idx = time.perf_counter()
        print(f"[index] rebuilding {availability}", flush=True)
        path = library.store.rebuild_index(availability)
        elapsed = round(time.perf_counter() - started_idx, 1)
        index_rebuild[availability] = {"path": str(path), "seconds": elapsed}
        print(f"[index] rebuilt {availability} in {elapsed}s -> {path}", flush=True)

    summary = {
        "tmp_root": str(tmp_root),
        "calculation_window": {
            "start": _date_iso(calc_start),
            "end": resolved_calc_end,
        },
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "index_rebuild": index_rebuild,
        "results": results,
        "counts": {
            status: sum(result["status"] == status for result in results)
            for status in ("ok", "skipped", "error")
        },
    }
    output = Path(summary_path) if summary_path else tmp_root / "ingest_batch_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] {output}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest one approved candidate, or every validated tmp/001+ candidate"
    )
    parser.add_argument(
        "candidate_dir",
        nargs="?",
        help="optional temporary factor directory; omit to ingest all tmp/001+ candidates",
    )
    parser.add_argument("--library-root", default=str(DEFAULT_LIBRARY_ROOT))
    parser.add_argument("--factor-id", default=None)
    parser.add_argument("--calc-start", default=DEFAULT_CALC_START)
    parser.add_argument(
        "--calc-end",
        default=None,
        help="calculation end date; defaults to the latest raw_data/1d daily panel",
    )
    parser.add_argument("--quant-root", default=str(QUANT_ROOT))
    parser.add_argument("--raw-root", default=None)
    parser.add_argument("--field-root", default=None)
    parser.add_argument(
        "--tmp-root",
        default=str(QUANT_ROOT / "factor_library" / "tmp"),
        help="temporary candidate root used when candidate_dir is omitted",
    )
    parser.add_argument(
        "--summary-path",
        default=None,
        help="batch summary JSON path (default: <tmp-root>/ingest_batch_summary.json)",
    )
    args = parser.parse_args()

    try:
        quant_root = Path(args.quant_root)
        raw_root = Path(args.raw_root) if args.raw_root else None
        field_root = Path(args.field_root) if args.field_root else None
        if args.candidate_dir:
            resolved_calc_end = args.calc_end or _latest_raw_daily_date(
                raw_root or quant_root / "data" / "raw_data"
            )
            active = ingest_candidate(
                args.candidate_dir,
                library_root=args.library_root,
                factor_id=args.factor_id,
                calc_start=args.calc_start,
                calc_end=resolved_calc_end,
                quant_root=quant_root,
                raw_root=raw_root,
                field_root=field_root,
            )
        else:
            if args.factor_id:
                parser.error("--factor-id requires an explicit candidate_dir")
            summary = ingest_tmp_candidates(
                tmp_root=args.tmp_root,
                library_root=args.library_root,
                calc_start=args.calc_start,
                calc_end=args.calc_end,
                quant_root=quant_root,
                raw_root=raw_root,
                field_root=field_root,
                summary_path=args.summary_path,
            )
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if not args.candidate_dir:
        counts = summary["counts"]
        print(
            f"[batch] ok={counts['ok']} skipped={counts['skipped']} "
            f"error={counts['error']}",
        )
        return 1 if counts["error"] else 0
    print(
        f"[done] factor={active['factor_id']} v{active['version']} "
        f"status={active['status']}"
    )
    print(f"[values] {active['value_store_path']}")
    print(f"[calculation] {active['calculation_window']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
