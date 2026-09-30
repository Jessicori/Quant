"""Incrementally calculate active factor values for one execution date.

Examples:
    python3 -m factor_library.update_daily_values --date 2026-08-17
    python3 -m factor_library.update_daily_values --date 20260817

The job only evaluates active factors lacking values for the requested date.
Daily factors use the prior trading date from the trade calendar; morning
factors use the requested execution date's morning sources.  After writes, the
canonical date/code index is updated from stored values for that date only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .library import FactorLibrary
from .registry import iter_field_batches
from .validate_candidate import CandidateValidationError, evaluate_factor_values


QUANT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY_ROOT = QUANT_ROOT / "factor_library" / "factorZoo"
DEFAULT_CALENDAR_PATH = QUANT_ROOT / "label" / "meta" / "trade_calendar.json"


class DailyValueUpdateError(RuntimeError):
    """Raised when a requested execution-date update cannot be started."""


def _date_text(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")


def _date_iso(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _load_trade_dates(path: str | Path) -> list[str]:
    calendar_path = Path(path).expanduser().resolve()
    if not calendar_path.is_file():
        raise DailyValueUpdateError(f"trade calendar not found: {calendar_path}")
    try:
        payload = json.loads(calendar_path.read_text(encoding="utf-8"))
        dates = sorted({_date_text(value) for value in payload["dates"]})
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise DailyValueUpdateError(
            f"invalid trade calendar: {calendar_path}"
        ) from exc
    if not dates:
        raise DailyValueUpdateError(f"trade calendar has no dates: {calendar_path}")
    return dates


def _previous_trade_date(execution_date: str, trade_dates: list[str]) -> str:
    try:
        position = trade_dates.index(execution_date)
    except ValueError as exc:
        raise DailyValueUpdateError(
            f"execution date {_date_iso(execution_date)} is not in the trade calendar"
        ) from exc
    if position == 0:
        raise DailyValueUpdateError(
            f"execution date {_date_iso(execution_date)} has no prior trading date"
        )
    return trade_dates[position - 1]


def _calculation_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "formula": record["formula"],
        "raw_data": record.get("raw_data"),
        "field_batch": record.get("field_batch"),
        "availability": record["availability"],
        "validation_config": {
            # The updater always supplies an explicit window.  This remains
            # present only because the evaluator requires this metadata shape.
            "validation_start": "2000-01-01",
            "validation_end": "2000-01-01",
        },
    }


def _required_source_paths(
    record: Mapping[str, Any],
    *,
    source_date: str,
    execution_date: str,
    raw_root: Path,
    field_root: Path,
) -> list[Path]:
    """Return source files that must exist for this factor's target value."""
    availability = str(record["availability"])
    source_tag = source_date if availability == "daily" else execution_date
    required: list[Path] = []
    raw_data = record.get("raw_data")
    if raw_data:
        if raw_data == "1d":
            raw_prefix = "sz_daily_" if availability == "daily" else "sz_morning_"
            required.append(raw_root / "1d" / "fea" / f"{raw_prefix}{source_tag}.fea")
            required.append(
                raw_root / "adj_factor" / "fea" / f"sz_daily_{source_tag}.fea"
            )
    for field_batch in iter_field_batches(record.get("field_batch")):
        required.append(
            field_root / field_batch / availability / f"{source_tag}.fea"
        )
    return required


def _is_data_unavailable_error(error: CandidateValidationError) -> bool:
    message = str(error)
    return any(
        text in message
        for text in (
            "no daily source files found",
            "no factor data in validation window",
            "no overlapping dates across factor sources",
            "missing cumulative backward-adjustment panels",
            "adjustment panel lacks",
            "adjustment panel has",
            "adjustment panel missing raw symbols",
            "field batch daily directory not found",
            "field batch has no morning daily fields",
        )
    )


def update_daily_values(
    execution_date: str,
    *,
    library_root: str | Path = DEFAULT_LIBRARY_ROOT,
    calendar_path: str | Path = DEFAULT_CALENDAR_PATH,
    quant_root: Path = QUANT_ROOT,
    raw_root: Path | None = None,
    field_root: Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Update missing active-factor values for one execution date.

    A factor with any existing value rows for the exact factor/version/date is
    treated as already completed.  Successful per-factor writes are atomic;
    therefore rerunning an interrupted job does not duplicate completed work.
    """
    target_day = _date_text(execution_date)
    trade_dates = _load_trade_dates(calendar_path)
    source_day = _previous_trade_date(target_day, trade_dates)
    raw_root = (raw_root or quant_root / "data" / "raw_data").expanduser().resolve()
    field_root = (field_root or quant_root / "data" / "fields").expanduser().resolve()
    library = FactorLibrary(library_root)
    active_factors = library.list_factors(status="active")
    results: list[dict[str, Any]] = []
    existing_rows_by_availability: dict[str, dict[tuple[str, int], int]] = {}

    for record in active_factors:
        factor_id = str(record["factor_id"])
        version = int(record["version"])
        availability = str(record["availability"])
        factor_result: dict[str, Any] = {
            "factor_id": factor_id,
            "version": version,
            "availability": availability,
            "execution_date": target_day,
            "source_date": source_day if availability == "daily" else target_day,
        }
        if availability not in existing_rows_by_availability:
            existing_rows_by_availability[availability] = (
                library.store.existing_factor_versions_on_date(target_day, availability)
            )
        existing_rows = existing_rows_by_availability[availability].get(
            (factor_id, version), 0
        )
        if existing_rows:
            factor_result.update(
                {
                    "status": "skipped_existing",
                    "existing_rows": existing_rows,
                }
            )
            results.append(factor_result)
            continue

        required_paths = _required_source_paths(
            record,
            source_date=source_day,
            execution_date=target_day,
            raw_root=raw_root,
            field_root=field_root,
        )
        missing_paths = [str(path) for path in required_paths if not path.is_file()]
        if missing_paths:
            factor_result.update(
                {
                    "status": "skipped_incomplete_data",
                    "reason": "required source file is missing",
                    "missing_paths": missing_paths,
                }
            )
            results.append(factor_result)
            continue

        source_window_day = source_day if availability == "daily" else target_day
        try:
            values = evaluate_factor_values(
                _calculation_metadata(record),
                quant_root=quant_root,
                raw_root=raw_root,
                field_root=field_root,
                window_start=source_window_day,
                window_end=source_window_day,
                daily_execution_date=target_day if availability == "daily" else None,
            )
        except CandidateValidationError as exc:
            factor_result.update(
                {
                    "status": "skipped_incomplete_data"
                    if _is_data_unavailable_error(exc)
                    else "error",
                    "reason": str(exc),
                }
            )
            results.append(factor_result)
            continue
        except Exception as exc:
            factor_result.update(
                {
                    "status": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            results.append(factor_result)
            continue

        eligible = values[
            (values["date"].map(_date_text) == target_day)
            & values["source_available"].astype(bool)
            & np.isfinite(pd.to_numeric(values["value"], errors="coerce"))
        ][["date", "code", "value"]].copy()
        if eligible.empty:
            factor_result.update(
                {
                    "status": "skipped_incomplete_data",
                    "reason": "no finite values from available source data",
                }
            )
            results.append(factor_result)
            continue

        eligible["factor_id"] = factor_id
        eligible["version"] = version
        library.append_daily_values(
            target_day,
            eligible,
            availability,
            rebuild_index=False,
        )
        factor_result.update({"status": "updated", "value_rows": int(len(eligible))})
        results.append(factor_result)

    # Refresh the export row set from stored values for this date, not from
    # this run's "updated" factors.  Rerunning after a crash (all factors
    # skipped_existing) still picks up codes written by the interrupted job.
    index_paths: dict[str, str] = {}
    for availability in sorted({str(record["availability"]) for record in active_factors}):
        path = library.store.upsert_index_for_date(target_day, availability)
        if path is not None:
            index_paths[availability] = str(path)

    report = {
        "execution_date": _date_iso(target_day),
        "daily_source_date": _date_iso(source_day),
        "calendar_path": str(Path(calendar_path).expanduser().resolve()),
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "results": results,
        "counts": {
            status: sum(result["status"] == status for result in results)
            for status in ("updated", "skipped_existing", "skipped_incomplete_data", "error")
        },
        "index_paths": index_paths,
    }
    output = (
        Path(report_path).expanduser()
        if report_path
        else Path(library_root) / "update_reports" / f"{target_day}.json"
    )
    report["report_path"] = str(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Update missing active factor values for one execution date"
    )
    parser.add_argument("--date", required=True, help="execution trading date")
    parser.add_argument("--library-root", default=str(DEFAULT_LIBRARY_ROOT))
    parser.add_argument("--calendar-path", default=str(DEFAULT_CALENDAR_PATH))
    parser.add_argument("--quant-root", default=str(QUANT_ROOT))
    parser.add_argument("--raw-root", default=None)
    parser.add_argument("--field-root", default=None)
    parser.add_argument("--report-path", default=None)
    args = parser.parse_args()

    try:
        report = update_daily_values(
            args.date,
            library_root=args.library_root,
            calendar_path=args.calendar_path,
            quant_root=Path(args.quant_root),
            raw_root=Path(args.raw_root) if args.raw_root else None,
            field_root=Path(args.field_root) if args.field_root else None,
            report_path=args.report_path,
        )
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    counts = report["counts"]
    print(
        f"[done] date={report['execution_date']} updated={counts['updated']} "
        f"existing={counts['skipped_existing']} "
        f"incomplete={counts['skipped_incomplete_data']} error={counts['error']}"
    )
    print(f"[report] {report['report_path']}")
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
