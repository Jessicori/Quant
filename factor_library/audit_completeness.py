"""Audit historical completeness of active factor values.

A trading day is treated as missing when the factor/version has no finite
value for any stock on that execution date.  ``--start`` is required and
defines the audit window start for every factor.

Examples:
    python3 -m factor_library.audit_completeness --start 2021-01-01
    python3 -m factor_library.audit_completeness \
        --start 2021-01-01 --end 2026-08-21
    python3 -m factor_library.audit_completeness \
        --start 2021-01-01 --availability morning
    python3 -m factor_library.audit_completeness \
        --start 2021-01-01 --factor-id FL000001
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .library import FactorLibrary
from .store import AVAILABILITIES


QUANT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY_ROOT = QUANT_ROOT / "factor_library" / "factorZoo"
DEFAULT_CALENDAR_PATH = QUANT_ROOT / "label" / "meta" / "trade_calendar.json"


class CompletenessAuditError(RuntimeError):
    """Raised when a completeness audit cannot be started."""


def _date_text(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")


def _date_iso(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _load_trade_dates(path: str | Path) -> list[str]:
    calendar_path = Path(path).expanduser().resolve()
    if not calendar_path.is_file():
        raise CompletenessAuditError(f"trade calendar not found: {calendar_path}")
    try:
        payload = json.loads(calendar_path.read_text(encoding="utf-8"))
        dates = sorted({_date_text(value) for value in payload["dates"]})
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CompletenessAuditError(
            f"invalid trade calendar: {calendar_path}"
        ) from exc
    if not dates:
        raise CompletenessAuditError(f"trade calendar has no dates: {calendar_path}")
    return dates


def _finite_present_dates(values: pd.DataFrame) -> set[str]:
    if values.empty:
        return set()
    finite = values[np.isfinite(pd.to_numeric(values["value"], errors="coerce"))]
    if finite.empty:
        return set()
    return {_date_text(value) for value in finite["date"]}


def _expected_trade_dates(
    trade_dates: list[str],
    *,
    start: str,
    end: str,
) -> list[str]:
    return [day for day in trade_dates if start <= day <= end]


def audit_factor_completeness(
    *,
    start: str,
    library_root: str | Path = DEFAULT_LIBRARY_ROOT,
    calendar_path: str | Path = DEFAULT_CALENDAR_PATH,
    availability: str | None = None,
    factor_id: str | None = None,
    end: str | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Report each active factor's first present date and missing execution dates.

    ``start`` is required and is the shared audit-window start for every factor.
    ``missing_dates`` lists trading days in ``[start, end]`` where the factor
    has no finite value for any stock.  Partial coverage on a day is not
    treated as a full omission.
    """
    if availability is not None and availability not in AVAILABILITIES:
        raise CompletenessAuditError(f"unsupported availability={availability!r}")

    trade_dates = _load_trade_dates(calendar_path)
    library = FactorLibrary(library_root)
    factors = library.list_factors(
        status="active",
        availability=availability,
        factor_id=factor_id,
    )
    if not factors:
        raise CompletenessAuditError("no active factors matched the audit filters")

    audit_start = _date_text(start)
    end_cap = _date_text(end) if end is not None else None
    if end_cap is not None and audit_start > end_cap:
        raise CompletenessAuditError("start must not be after end")
    if audit_start < trade_dates[0]:
        raise CompletenessAuditError(
            f"start {_date_iso(audit_start)} is before the trade calendar"
        )

    present_by_key: dict[tuple[str, int], set[str]] = {}
    availabilities = sorted({str(item["availability"]) for item in factors})
    for item_availability in availabilities:
        values = library.read_values(availability=item_availability)
        if values.empty:
            continue
        if factor_id is not None:
            values = values[values["factor_id"].astype(str) == str(factor_id)]
        if values.empty:
            continue
        for (fid, version), group in values.groupby(["factor_id", "version"], sort=False):
            present_by_key[(str(fid), int(version))] = _finite_present_dates(group)

    library_max_dates = [
        max(dates) for dates in present_by_key.values() if dates
    ]
    default_end = max(library_max_dates) if library_max_dates else trade_dates[-1]
    audit_end = end_cap or default_end
    if audit_end not in set(trade_dates) and audit_end > trade_dates[-1]:
        raise CompletenessAuditError(
            f"end {_date_iso(audit_end)} is after the trade calendar"
        )
    if audit_start > audit_end:
        raise CompletenessAuditError("start must not be after end")

    expected = _expected_trade_dates(
        trade_dates,
        start=audit_start,
        end=audit_end,
    )
    results: list[dict[str, Any]] = []
    for record in factors:
        fid = str(record["factor_id"])
        version = int(record["version"])
        present_dates = sorted(present_by_key.get((fid, version), set()))
        present_set = set(present_dates)
        missing = [day for day in expected if day not in present_set]
        first_present = present_dates[0] if present_dates else None
        if not present_dates:
            audit_status = "empty"
        elif missing:
            audit_status = "missing"
        else:
            audit_status = "complete"
        results.append(
            {
                "factor_id": fid,
                "version": version,
                "name": record.get("name"),
                "availability": str(record["availability"]),
                "status": record.get("status"),
                "start_date": _date_iso(audit_start),
                "first_present_date": (
                    _date_iso(first_present) if first_present is not None else None
                ),
                "end_date": _date_iso(audit_end),
                "present_days": len([day for day in expected if day in present_set]),
                "expected_days": len(expected),
                "missing_days": len(missing),
                "missing_dates": [_date_iso(day) for day in missing],
                "audit_status": audit_status,
            }
        )

    report = {
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "library_root": str(Path(library_root).expanduser().resolve()),
        "calendar_path": str(Path(calendar_path).expanduser().resolve()),
        "filters": {
            "availability": availability,
            "factor_id": factor_id,
            "start": _date_iso(audit_start),
            "end": _date_iso(audit_end),
        },
        "results": results,
        "counts": {
            "factors": len(results),
            "complete": sum(item["audit_status"] == "complete" for item in results),
            "missing": sum(item["audit_status"] == "missing" for item in results),
            "empty": sum(item["audit_status"] == "empty" for item in results),
            "missing_date_total": sum(int(item["missing_days"]) for item in results),
        },
    }
    output = (
        Path(report_path).expanduser()
        if report_path
        else Path(library_root) / "audit_reports" / "completeness_latest.json"
    )
    report["report_path"] = str(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _print_report(report: dict[str, Any]) -> None:
    counts = report["counts"]
    print(
        f"[summary] factors={counts['factors']} complete={counts['complete']} "
        f"missing={counts['missing']} empty={counts['empty']} "
        f"missing_date_total={counts['missing_date_total']}"
    )
    for item in report["results"]:
        first_present = item["first_present_date"] or "none"
        print(
            f"[factor] {item['factor_id']} v{item['version']} "
            f"{item['availability']} start={item['start_date']} "
            f"first_present={first_present} end={item['end_date']} "
            f"present={item['present_days']}/{item['expected_days']} "
            f"missing={item['missing_days']} status={item['audit_status']}"
        )
        missing_dates = item["missing_dates"]
        if missing_dates:
            preview = ", ".join(missing_dates[:12])
            if len(missing_dates) > 12:
                preview = f"{preview}, ... (+{len(missing_dates) - 12})"
            print(f"  missing_dates: {preview}")
    print(f"[report] {report['report_path']}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit active factor value completeness: report each factor start "
            "date and trading days with no finite values for any stock"
        )
    )
    parser.add_argument("--library-root", default=str(DEFAULT_LIBRARY_ROOT))
    parser.add_argument("--calendar-path", default=str(DEFAULT_CALENDAR_PATH))
    parser.add_argument(
        "--availability",
        choices=sorted(AVAILABILITIES),
        default=None,
        help="only audit daily or morning factors",
    )
    parser.add_argument("--factor-id", default=None, help="only audit one factor_id")
    parser.add_argument(
        "--start",
        required=True,
        help="audit start date for every factor (YYYY-MM-DD or YYYYMMDD)",
    )
    parser.add_argument(
        "--end",
        default=None,
        help=(
            "audit end date; default is the latest present date across audited "
            "active factors"
        ),
    )
    parser.add_argument("--report-path", default=None)
    args = parser.parse_args()

    try:
        report = audit_factor_completeness(
            start=args.start,
            library_root=args.library_root,
            calendar_path=args.calendar_path,
            availability=args.availability,
            factor_id=args.factor_id,
            end=args.end,
            report_path=args.report_path,
        )
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    _print_report(report)
    return 1 if report["counts"]["missing"] or report["counts"]["empty"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
