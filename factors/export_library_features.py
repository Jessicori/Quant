#!/usr/bin/env python3
"""从正式因子库导出模型侧可用的 ``date, code, F*`` Feather 宽表。

列名使用因子库编号：FL000001 → F001。daily 与 morning 因子合并到同一张表。
行集合取两类 availability 的 canonical index 的并集。

单日走 Parquet 谓词下推 + dataset 扫描，避免把每个因子的全历史读进内存。

单日文件名：sz_{n}_{YYYYMMDD}.fea
区间文件名：sz_{n}_{start}_{end}.fea
``{n}`` 是本次导出的因子个数。不传编号范围时导出全部 active 因子。

Usage:
  python3 /home/wzw/Quant/factors/export_library_features.py \\
    --start 2021-01-01 --end 2026-08-21

  python3 /home/wzw/Quant/factors/export_library_features.py \\
    --date 2026-08-21

  python3 /home/wzw/Quant/factors/export_library_features.py \\
    --start 2022-01-01 --end 2025-12-31 \\
    --factor-start 001 --factor-end 328

  python3 /home/wzw/Quant/factors/export_library_features.py \\
    --start 2022-01-01 --end 2025-12-31 \\
    --factor-start 329 --factor-end 350
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

QUANT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = Path(__file__).resolve().parent / "features"
if str(QUANT_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANT_ROOT))

from factor_library import FactorLibrary  # noqa: E402


_DATE_RE = re.compile(r"^\d{8}$")
_FACTOR_DIGITS_RE = re.compile(r"(\d+)")
_VALUE_COLUMNS = ["date", "code", "factor_id", "version", "value"]


def normalize_date(value: str) -> str:
    text = str(value).strip().replace("-", "").replace("/", "")
    if not _DATE_RE.fullmatch(text):
        raise ValueError(f"invalid date: {value!r}; expected YYYYMMDD or YYYY-MM-DD")
    return text


def factor_number(factor_id: str) -> int:
    match = _FACTOR_DIGITS_RE.search(str(factor_id))
    if match is None:
        raise ValueError(f"factor_id has no numeric id: {factor_id!r}")
    return int(match.group(1))


def parse_factor_bound(value: str) -> int:
    text = str(value).strip()
    if not text:
        raise ValueError(f"empty factor id bound: {value!r}")
    return factor_number(text)


def column_from_factor_id(factor_id: str) -> str:
    return f"F{factor_number(factor_id):03d}"


def filter_members_by_id_range(
    members: list[dict[str, Any]],
    id_start: int | None,
    id_end: int | None,
    *,
    skip_numbers: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Keep an inclusive factor-number window, or every member when unbounded.

    Numbers in ``skip_numbers`` are deprecated factors and are omitted.
    Any other hole in the window is still an error.
    """
    if id_start is None and id_end is None:
        return members
    if id_start is None or id_end is None:
        raise ValueError("--factor-start and --factor-end must be given together")
    if id_start > id_end:
        raise ValueError(f"factor start {id_start} is after end {id_end}")

    by_number: dict[int, dict[str, Any]] = {}
    for item in members:
        number = factor_number(item["factor_id"])
        previous = by_number.get(number)
        if previous is not None:
            raise RuntimeError(
                f"duplicate factor number {number}: "
                f"{previous['factor_id']} and {item['factor_id']}"
            )
        by_number[number] = item

    skip = set(skip_numbers or ())
    kept: list[dict[str, Any]] = []
    skipped: list[int] = []
    missing: list[int] = []
    for number in range(id_start, id_end + 1):
        item = by_number.get(number)
        if item is not None:
            kept.append(item)
        elif number in skip:
            skipped.append(number)
        else:
            missing.append(number)
    if missing:
        shown = ", ".join(f"FL{n:06d}" for n in missing[:20])
        suffix = "" if len(missing) <= 20 else f" ... (+{len(missing) - 20})"
        raise RuntimeError(
            f"active factors missing in FL{id_start:06d}-FL{id_end:06d}: "
            f"{shown}{suffix}"
        )
    if skipped:
        shown = ", ".join(f"FL{n:06d}" for n in skipped)
        print(f"[export] skip deprecated: {shown}", flush=True)
    return kept


def output_filename(n_factors: int, start: str, end: str) -> str:
    if start == end:
        return f"sz_{n_factors}_{start}.fea"
    return f"sz_{n_factors}_{start}_{end}.fea"


def _pandas_date_filters(start: str, end: str) -> list[tuple[str, str, str]]:
    if start == end:
        return [("date", "==", start)]
    return [("date", ">=", start), ("date", "<=", end)]


def _arrow_date_filter(start: str, end: str):
    date = ds.field("date")
    if start == end:
        return date == start
    return (date >= start) & (date <= end)


def _index_frame(index: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    out = index[["date", "code"]].copy()
    out["date"] = (
        out["date"].astype(str).str.replace("-", "", regex=False).str[:8]
    )
    out["code"] = out["code"].astype(str)
    out = out[(out["date"] >= start) & (out["date"] <= end)]
    return out.drop_duplicates(["date", "code"])


def select_active_members(
    library: FactorLibrary,
    *,
    id_start: int | None = None,
    id_end: int | None = None,
) -> list[dict[str, Any]]:
    records = library.list_factors(status="active")
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        factor_id = str(record["factor_id"])
        version = int(record["version"])
        current = latest.get(factor_id)
        if current is None or version > int(current["version"]):
            latest[factor_id] = record

    members: list[dict[str, Any]] = []
    for factor_id in sorted(latest, key=factor_number):
        record = latest[factor_id]
        members.append(
            {
                "factor_id": factor_id,
                "version": int(record["version"]),
                "availability": str(record["availability"]),
                "column_name": column_from_factor_id(factor_id),
            }
        )
    deprecated_numbers = {
        factor_number(str(record["factor_id"]))
        for record in library.list_factors(status="deprecated")
    }
    members = filter_members_by_id_range(
        members, id_start, id_end, skip_numbers=deprecated_numbers,
    )
    if not members:
        raise RuntimeError("no active factors in the library")
    names = [item["column_name"] for item in members]
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate F* column names from factor ids")
    return members


def build_row_index(
    library: FactorLibrary,
    members: list[dict[str, Any]],
    start: str,
    end: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    filters = _pandas_date_filters(start, end)
    for availability in sorted({item["availability"] for item in members}):
        path = library.store.index_path(availability)
        if not path.exists():
            print(f"[warn] missing index for availability={availability}")
            continue
        index = pd.read_parquet(path, columns=["date", "code"], filters=filters)
        frames.append(_index_frame(index, start, end))
    if not frames:
        return pd.DataFrame(columns=["date", "code"])
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(["date", "code"])
        .sort_values(["date", "code"])
        .reset_index(drop=True)
    )


def _read_parquet_window(
    paths: Sequence[Path],
    start: str,
    end: str,
    columns: Sequence[str] = _VALUE_COLUMNS,
) -> pd.DataFrame:
    existing = [str(path) for path in paths if path.exists()]
    if not existing:
        return pd.DataFrame(columns=list(columns))
    table = ds.dataset(existing, format="parquet").to_table(
        columns=list(columns),
        filter=_arrow_date_filter(start, end),
    )
    if table.num_rows == 0:
        return pd.DataFrame(columns=list(columns))
    return table.to_pandas()


def _last_write_wins(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    out["_ord"] = range(len(out))
    return (
        out.sort_values("_ord")
        .drop_duplicates(["date", "code", "factor_id", "version"], keep="last")
        .drop(columns="_ord")
    )


def _member_paths(
    library: FactorLibrary,
    members: list[dict[str, Any]],
    start: str,
    end: str,
) -> tuple[list[Path], list[Path]]:
    store = library.store
    bases = [
        store.base_path(item["factor_id"], item["version"], item["availability"])
        for item in members
    ]
    updates: list[Path] = []
    for availability in sorted({item["availability"] for item in members}):
        updates.extend(store._update_paths(availability, start, end))
    return bases, updates


def _load_member_values(
    library: FactorLibrary,
    members: list[dict[str, Any]],
    start: str,
    end: str,
) -> pd.DataFrame:
    bases, updates = _member_paths(library, members, start, end)
    values = _read_parquet_window(bases, start, end)
    if updates:
        update_values = _read_parquet_window(updates, start, end)
        values = pd.concat([values, update_values], ignore_index=True)
    if values.empty:
        return pd.DataFrame(columns=_VALUE_COLUMNS)
    values["date"] = values["date"].astype(str)
    values["code"] = values["code"].astype(str)
    values["factor_id"] = values["factor_id"].astype(str)
    values["version"] = values["version"].astype(int)
    wanted = {f"{item['factor_id']}|{item['version']}" for item in members}
    keys = values["factor_id"].astype(str) + "|" + values["version"].astype(str)
    values = values.loc[keys.isin(wanted)]
    return _last_write_wins(values)


def _value_series(values: pd.DataFrame, column: str) -> pd.Series:
    if values.empty:
        return pd.Series(dtype="float32")
    subset = values[["date", "code", "value"]].drop_duplicates(
        ["date", "code"], keep="last"
    )
    series = subset.set_index(
        [subset["date"].astype(str), subset["code"].astype(str)]
    )["value"]
    series.index.names = ["date", "code"]
    if series.index.has_duplicates:
        series = series[~series.index.duplicated(keep="last")]
    series.name = column
    return pd.to_numeric(series, errors="coerce").astype("float32")


def _series_on_index(index: pd.Index, column: str, series: pd.Series | None) -> pd.Series:
    """Align one factor onto the canonical ``(date, code)`` index as float32."""
    if series is None or series.empty:
        aligned = pd.Series(np.float32("nan"), index=index, dtype="float32")
    else:
        aligned = pd.to_numeric(series.reindex(index), errors="coerce").astype("float32")
    aligned.name = column
    return aligned


def _assemble_wide(
    index: pd.Index,
    columns: Sequence[str],
    series_by_column: dict[str, pd.Series],
) -> pd.DataFrame:
    """Build the F* block in one concat so the frame is not fragmented."""
    if not columns:
        return pd.DataFrame(index=index)
    pieces = [
        _series_on_index(index, column, series_by_column.get(column))
        for column in columns
    ]
    wide = pd.concat(pieces, axis=1)
    wide.index = index
    return wide.astype("float32")


def _wide_from_long(
    values: pd.DataFrame,
    members: list[dict[str, Any]],
) -> pd.DataFrame:
    columns = [item["column_name"] for item in members]
    if values.empty:
        return pd.DataFrame(columns=columns)
    key_to_column = {
        (item["factor_id"], item["version"]): item["column_name"] for item in members
    }
    mapped = values.copy()
    mapped["column"] = [
        key_to_column.get((str(factor_id), int(version)))
        for factor_id, version in zip(mapped["factor_id"], mapped["version"])
    ]
    mapped = mapped.dropna(subset=["column"])
    if mapped.empty:
        return pd.DataFrame(columns=columns)
    wide = mapped.pivot_table(
        index=["date", "code"],
        columns="column",
        values="value",
        aggfunc="last",
    )
    wide.index = wide.index.set_names(["date", "code"])
    return wide.reindex(columns=columns).astype("float32")


def export_library_features(
    *,
    start: str,
    end: str,
    output: Path,
    library_root: str | Path | None = None,
    id_start: int | None = None,
    id_end: int | None = None,
) -> Path:
    library = FactorLibrary(library_root)
    members = select_active_members(library, id_start=id_start, id_end=id_end)
    start = normalize_date(start)
    end = normalize_date(end)
    if start > end:
        raise ValueError(f"start {start} is after end {end}")

    single_day = start == end
    rows = build_row_index(library, members, start, end)
    keyed = (
        rows.set_index(["date", "code"])
        if not rows.empty
        else pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["date", "code"]))
    )
    span = (
        f" ids=FL{id_start:06d}-FL{id_end:06d}"
        if id_start is not None and id_end is not None
        else ""
    )
    print(
        f"[export] factors={len(members)}{span} window={start}~{end} "
        f"index_rows={len(keyed)} mode={'single-day' if single_day else 'range'}"
    )

    factor_columns = [item["column_name"] for item in members]
    series_by_column: dict[str, pd.Series] = {}

    if single_day:
        values = _load_member_values(library, members, start, end)
        wide = _wide_from_long(values, members)
        if rows.empty and not wide.empty:
            keyed = pd.DataFrame(index=wide.index)
            keyed.index.names = ["date", "code"]
            print(f"[warn] canonical index empty; using value keys rows={len(keyed)}")
        series_by_column = {
            column: wide[column] for column in factor_columns if column in wide.columns
        }
    else:
        for i, item in enumerate(members, start=1):
            factor_id = item["factor_id"]
            column = item["column_name"]
            print(
                f"  [{i}/{len(members)}] {factor_id} v{item['version']} "
                f"{item['availability']} → {column}"
            )
            values = _read_parquet_window(
                [
                    library.store.base_path(
                        factor_id, item["version"], item["availability"]
                    ),
                    *library.store._update_paths(
                        item["availability"], start, end
                    ),
                ],
                start,
                end,
                columns=["date", "code", "factor_id", "version", "value"],
            )
            if not values.empty:
                values = values[
                    (values["factor_id"].astype(str) == factor_id)
                    & (values["version"].astype(int) == item["version"])
                ]
                values = _last_write_wins(values)
            series_by_column[column] = _value_series(values, column)
        if rows.empty:
            indexes = [
                series.index
                for series in series_by_column.values()
                if not series.empty
            ]
            if indexes:
                union = indexes[0]
                for index in indexes[1:]:
                    union = union.union(index)
                keyed = pd.DataFrame(index=union)
                keyed.index.names = ["date", "code"]
                print(
                    f"[warn] canonical index empty; using value keys rows={len(keyed)}"
                )

    keyed = _assemble_wide(keyed.index, factor_columns, series_by_column)
    columns = ["date", "code"] + factor_columns
    out = keyed.reset_index()[columns].sort_values(["date", "code"]).reset_index(
        drop=True
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_feather(output)
    print(
        f"[done] {output} rows={len(out)} dates="
        f"{0 if out.empty else out['date'].nunique()} "
        f"codes={0 if out.empty else out['code'].nunique()} "
        f"factors={len(members)}"
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export active factor-library values to factors/features/*.fea"
    )
    parser.add_argument("--start", type=str, default=None, help="inclusive start date")
    parser.add_argument("--end", type=str, default=None, help="inclusive end date")
    parser.add_argument("--date", type=str, default=None, help="single execution date")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="output path; default factors/features/sz_{n}_{dates}.fea",
    )
    parser.add_argument(
        "--library-root",
        type=str,
        default=None,
        help="factor zoo root; default factor_library/factorZoo",
    )
    parser.add_argument(
        "--factor-start",
        type=str,
        default=None,
        help="inclusive first factor number, e.g. 001 or FL000001",
    )
    parser.add_argument(
        "--factor-end",
        type=str,
        default=None,
        help="inclusive last factor number, e.g. 328 or FL000328",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.date:
        if args.start or args.end:
            raise SystemExit("use either --date or --start/--end, not both")
        start = end = normalize_date(args.date)
    else:
        if not args.start or not args.end:
            raise SystemExit("provide --start and --end, or a single --date")
        start = normalize_date(args.start)
        end = normalize_date(args.end)

    if (args.factor_start is None) != (args.factor_end is None):
        raise SystemExit("--factor-start and --factor-end must be given together")
    try:
        id_start = (
            parse_factor_bound(args.factor_start) if args.factor_start else None
        )
        id_end = parse_factor_bound(args.factor_end) if args.factor_end else None
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    library = FactorLibrary(args.library_root)
    n_factors = len(
        select_active_members(library, id_start=id_start, id_end=id_end)
    )
    output = (
        Path(args.out)
        if args.out
        else FEATURES_DIR / output_filename(n_factors, start, end)
    )
    if not output.is_absolute():
        output = FEATURES_DIR / output

    export_library_features(
        start=start,
        end=end,
        output=output,
        library_root=args.library_root,
        id_start=id_start,
        id_end=id_end,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
