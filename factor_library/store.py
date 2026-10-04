"""Parquet 因子值存储：base 文件、按日增量和 canonical index。"""

from __future__ import annotations

import re
import os
import uuid
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .paths import resolve_library_root


REQUIRED_VALUE_COLUMNS = ("date", "code", "value")
KEY_COLUMNS = ("date", "code", "factor_id", "version")
AVAILABILITIES = frozenset({"daily", "morning"})


class ValueStoreError(RuntimeError):
    """因子值存储错误。"""


def _safe_component(value: str) -> str:
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
        raise ValueError(f"unsafe path component: {value!r}")
    return value


def _normalize_date(value: object) -> str:
    if value is None or pd.isna(value):
        raise ValueError("date cannot be null")
    if isinstance(value, (int, np.integer)) and 19000000 <= int(value) <= 21000000:
        return str(int(value))
    text = str(value).strip()
    if re.fullmatch(r"\d{8}", text):
        return text
    return pd.Timestamp(value).strftime("%Y%m%d")


def _normalize_dates(values: pd.Series) -> pd.Series:
    """Vectorized form of :func:`_normalize_date` for a column."""
    if len(values) == 0:
        return pd.Series([], dtype=object, index=values.index)
    if values.isna().any():
        raise ValueError("date cannot be null")
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.dt.strftime("%Y%m%d")
    if pd.api.types.is_integer_dtype(values):
        as_int = values.to_numpy(dtype="int64", copy=False)
        if int(as_int.min()) >= 19000000 and int(as_int.max()) <= 21000000:
            return pd.Series(as_int.astype(str), index=values.index)
        return pd.Series([_normalize_date(value) for value in values], index=values.index)
    if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values):
        text = values.astype("string").str.strip()
        if bool(text.str.fullmatch(r"\d{8}").all()):
            return text.astype(object)
        return pd.Series([_normalize_date(value) for value in values], index=values.index)
    return pd.Series([_normalize_date(value) for value in values], index=values.index)


def _combine_chunks(column: pa.Array | pa.ChunkedArray) -> pa.Array:
    if isinstance(column, pa.ChunkedArray):
        return column.combine_chunks()
    return column


def _normalize_dates_arrow(column: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Normalize a parquet date column to ``YYYYMMDD`` strings."""
    column = _combine_chunks(column)
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        text = pc.cast(column, pa.string())
        if pc.any(pc.is_null(text)).as_py():
            raise ValueError("date cannot be null")
        trimmed = pc.utf8_trim_whitespace(text)
        if pc.all(pc.match_substring_regex(trimmed, "^[0-9]{8}$")).as_py():
            return trimmed
    return pa.array(_normalize_dates(column.to_pandas()))


def _codes_arrow(column: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Match ``Series.astype(str)`` for a parquet code column."""
    column = _combine_chunks(column)
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        text = pc.cast(column, pa.string())
        if not pc.any(pc.is_null(text)).as_py():
            return text
    return pa.array(column.to_pandas().astype(str))


def _ids_for(values: pa.Array, vocab: pa.Array | None) -> tuple[pa.Array, pa.Array]:
    """Map values to stable integer ids, extending ``vocab`` with new entries."""
    if vocab is None or len(vocab) == 0:
        vocab = pc.unique(values)
        idx = pc.index_in(values, value_set=vocab)
    else:
        idx = pc.index_in(values, value_set=vocab)
        if pc.any(pc.is_null(idx)).as_py():
            extra = pc.unique(values.filter(pc.is_null(idx)))
            vocab = pa.concat_arrays([vocab, extra])
            idx = pc.index_in(values, value_set=vocab)
    if pc.any(pc.is_null(idx)).as_py():
        raise RuntimeError("failed to assign date/code ids")
    return idx, vocab


def _union_packed(seen: pa.Array | None, packed: pa.Array) -> pa.Array:
    """Union int64 pair keys. ``packed`` may contain duplicates."""
    if seen is None or len(seen) == 0:
        return pc.unique(packed)
    new_mask = pc.invert(pc.is_in(packed, value_set=seen))
    if not pc.any(new_mask).as_py():
        return seen
    new_keys = pc.unique(packed.filter(new_mask))
    if len(new_keys) == 0:
        return seen
    return pa.concat_arrays([seen, new_keys])


def _pairs_from_packed(
    seen: pa.Array | None,
    date_vocab: pa.Array | None,
    code_vocab: pa.Array | None,
) -> pd.DataFrame:
    if seen is None or len(seen) == 0:
        return pd.DataFrame(columns=["date", "code"])
    date_ids = pc.cast(pc.shift_right(seen, 32), pa.int64())
    code_ids = pc.cast(
        pc.bit_wise_and(seen, pa.scalar(0xFFFFFFFF, type=pa.int64())),
        pa.int64(),
    )
    return pa.table(
        {
            "date": pc.take(date_vocab, date_ids),
            "code": pc.take(code_vocab, code_ids),
        }
    ).to_pandas()


def _as_date_code_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Unique ``(date, code)`` pairs for the canonical index."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["date", "code"])
    missing = {"date", "code"} - set(frame.columns)
    if missing:
        raise ValueError(f"value frame missing columns: {sorted(missing)}")
    out = frame[["date", "code"]].copy()
    out["date"] = _normalize_dates(out["date"])
    out["code"] = out["code"].astype(str)
    return out.drop_duplicates(["date", "code"], ignore_index=True)


def _normalize_frame(
    frame: pd.DataFrame,
    *,
    availability: str,
    factor_id: str | None = None,
    version: int | None = None,
    date: str | None = None,
) -> pd.DataFrame:
    if availability not in AVAILABILITIES:
        raise ValueError(f"unsupported availability={availability!r}")
    out = frame.copy()
    if date is not None:
        out["date"] = date
    missing = [column for column in REQUIRED_VALUE_COLUMNS if column not in out]
    if missing:
        raise ValueError(f"value frame missing columns: {', '.join(missing)}")
    if factor_id is not None:
        out["factor_id"] = factor_id
    if version is not None:
        out["version"] = int(version)
    if "factor_id" not in out or "version" not in out:
        raise ValueError("value frame requires factor_id and version")
    out["date"] = _normalize_dates(out["date"])
    out["code"] = out["code"].astype(str)
    out["factor_id"] = out["factor_id"].astype(str)
    out["version"] = out["version"].astype(int)
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float32")
    if "available_at" not in out:
        out["available_at"] = availability
    else:
        out["available_at"] = out["available_at"].fillna(availability).astype(str)
    if "quality_flag" in out:
        out["quality_flag"] = out["quality_flag"].astype(str)
    if out.duplicated(list(KEY_COLUMNS)).any():
        duplicate = out.loc[out.duplicated(list(KEY_COLUMNS), keep=False), list(KEY_COLUMNS)]
        raise ValueError(f"duplicate factor value rows: {duplicate.head().to_dict('records')}")
    columns = ["date", "code", "factor_id", "version", "value", "available_at"]
    if "quality_flag" in out:
        columns.append("quality_flag")
    return out[columns].sort_values(list(KEY_COLUMNS)).reset_index(drop=True)


class ParquetValueStore:
    """按 daily/morning 管理因子值的 Parquet 存储。"""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = resolve_library_root(root)
        self.values_root = self.root / "values"
        self.updates_root = self.root / "updates"
        self.index_root = self.root / "index"
        for path in (self.values_root, self.updates_root, self.index_root):
            path.mkdir(parents=True, exist_ok=True)

    def index_path(self, availability: str) -> Path:
        if availability not in AVAILABILITIES:
            raise ValueError(f"unsupported availability={availability!r}")
        return self.index_root / f"{availability}_rows.parquet"

    def write_index(
        self,
        rows: pd.DataFrame,
        availability: str,
        *,
        overwrite: bool = False,
    ) -> Path:
        if availability not in AVAILABILITIES:
            raise ValueError(f"unsupported availability={availability!r}")
        required = {"date", "code"}
        missing = required - set(rows.columns)
        if missing:
            raise ValueError(f"index frame missing columns: {sorted(missing)}")
        out = rows.copy()
        out["date"] = _normalize_dates(out["date"])
        out["code"] = out["code"].astype(str)
        if out.duplicated(["date", "code"]).any():
            raise ValueError("canonical index contains duplicate date/code rows")
        out = out.sort_values(["date", "code"]).reset_index(drop=True)
        path = self.index_path(availability)
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        self._atomic_write(out, path)
        return path

    def read_index(self, availability: str) -> pd.DataFrame:
        path = self.index_path(availability)
        if not path.exists():
            raise FileNotFoundError(path)
        return pd.read_parquet(path)

    def rebuild_index(self, availability: str) -> Path:
        """Rebuild the canonical date/code index from base files and updates.

        The index is the union of ``(date, code)`` across every stored factor.
        Only those two columns are read, and the unique set is accumulated
        file-by-file so a full rebuild does not load value columns or
        concatenate every factor's history into one giant frame.
        """
        if availability not in AVAILABILITIES:
            raise ValueError(f"unsupported availability={availability!r}")
        seen: pa.Array | None = None
        date_vocab: pa.Array | None = None
        code_vocab: pa.Array | None = None
        paths = list(self._base_paths(None, None, availability))
        paths.extend(self._update_paths(availability, None, None))
        for path in paths:
            if not path.exists():
                continue
            table = pq.ParquetFile(path).read(columns=["date", "code"])
            if table.num_rows == 0:
                continue
            dates = _normalize_dates_arrow(table.column("date"))
            codes = _codes_arrow(table.column("code"))
            date_ids, date_vocab = _ids_for(dates, date_vocab)
            code_ids, code_vocab = _ids_for(codes, code_vocab)
            packed = pc.bit_wise_or(
                pc.shift_left(pc.cast(date_ids, pa.int64()), 32),
                pc.bit_wise_and(
                    pc.cast(code_ids, pa.int64()),
                    pa.scalar(0xFFFFFFFF, type=pa.int64()),
                ),
            )
            seen = _union_packed(seen, packed)
            del table, dates, codes, date_ids, code_ids, packed
        rows = _pairs_from_packed(seen, date_vocab, code_vocab)
        return self.write_index(rows, availability, overwrite=True)

    def _paths_for_date(self, date: str, availability: str) -> tuple[str, list[Path]]:
        if availability not in AVAILABILITIES:
            raise ValueError(f"unsupported availability={availability!r}")
        day = _normalize_date(date)
        paths = [
            path
            for path in self._base_paths(None, None, availability)
            if self._parquet_may_contain_date(path, day)
        ]
        paths.extend(self._update_paths(availability, day, day))
        return day, paths

    def date_code_rows_on_date(self, date: str, availability: str) -> pd.DataFrame:
        """Return unique ``(date, code)`` rows stored for one execution date.

        This scans only parquet files that can contain the requested date, so
        daily index updates do not read the full historical value store.
        """
        day, paths = self._paths_for_date(date, availability)
        frames: list[pd.DataFrame] = []
        for path in paths:
            frame = pd.read_parquet(
                path,
                columns=["date", "code"],
                filters=[("date", "==", day)],
            )
            if not frame.empty:
                frames.append(frame)
        if not frames:
            return pd.DataFrame(columns=["date", "code"])
        rows = pd.concat(frames, ignore_index=True)
        rows["date"] = _normalize_dates(rows["date"])
        rows["code"] = rows["code"].astype(str)
        return rows[["date", "code"]].drop_duplicates().reset_index(drop=True)

    def upsert_index_for_date(self, date: str, availability: str) -> Path | None:
        """Merge stored ``(date, code)`` for one day into the canonical index.

        The row set is taken from all base and update files for that date, not
        from the current process's newly written factors.  A crashed daily
        update that already wrote values can therefore repair the index on
        rerun even when every factor is ``skipped_existing``.

        If the index file is missing and this date has stored values, fall
        back to a full rebuild so historical export rows are not dropped.
        """
        new_rows = self.date_code_rows_on_date(date, availability)
        path = self.index_path(availability)
        if new_rows.empty:
            return path if path.exists() else None
        if not path.exists():
            return self.rebuild_index(availability)
        existing = self.read_index(availability)[["date", "code"]]
        combined = pd.concat([existing, new_rows], ignore_index=True)
        combined["date"] = _normalize_dates(combined["date"])
        combined["code"] = combined["code"].astype(str)
        combined = combined.drop_duplicates(["date", "code"])
        return self.write_index(combined, availability, overwrite=True)

    def upsert_index_from_values(
        self,
        values: pd.DataFrame,
        availability: str,
    ) -> Path:
        """Merge ``(date, code)`` from a just-written factor into the index.

        Used after promoting one candidate so ingest does not reread the whole
        value store.  Missing index files fall back to a full rebuild, which
        already includes the parquet written immediately before this call.
        """
        if availability not in AVAILABILITIES:
            raise ValueError(f"unsupported availability={availability!r}")
        path = self.index_path(availability)
        if not path.exists():
            return self.rebuild_index(availability)
        if values is None or values.empty:
            return path
        new_rows = _as_date_code_rows(values)
        if new_rows.empty:
            return path
        existing = self.read_index(availability)[["date", "code"]]
        combined = pd.concat([existing, new_rows], ignore_index=True)
        combined = _as_date_code_rows(combined)
        return self.write_index(combined, availability, overwrite=True)

    def migrate_legacy_layout(self) -> list[tuple[Path, Path]]:
        """Move old availability= and factor_id=/version= paths to compact layout."""
        migrated: list[tuple[Path, Path]] = []
        old_paths = list(self.values_root.glob("availability=*/*/*.parquet"))
        old_paths.extend(
            self.values_root.glob("availability=*/factor_id=*/version=v*/base.parquet")
        )
        for old in sorted(set(old_paths)):
            availability = next(
                part.removeprefix("availability=")
                for part in old.parts
                if part.startswith("availability=")
            )
            if old.parent.name.startswith("version="):
                factor_id = old.parts[-3].removeprefix("factor_id=")
                version = old.parts[-2].removeprefix("version=")
            else:
                factor_id = old.parts[-2]
                version = old.stem
            new = self.values_root / availability / factor_id / f"{version}.parquet"
            new.parent.mkdir(parents=True, exist_ok=True)
            if new.exists():
                raise FileExistsError(f"cannot migrate; destination exists: {new}")
            os.replace(old, new)
            try:
                old.parent.rmdir()
                old.parent.parent.rmdir()
            except OSError:
                pass
            migrated.append((old, new))
        for old_root in sorted(self.updates_root.glob("availability=*")):
            availability = old_root.name.removeprefix("availability=")
            new_root = self.updates_root / availability
            if new_root.exists():
                raise FileExistsError(f"cannot migrate; destination exists: {new_root}")
            os.replace(old_root, new_root)
        for update_root in sorted(self.updates_root.glob("*")):
            if not update_root.is_dir():
                continue
            for old_day in sorted(update_root.glob("date=*")):
                new_day = update_root / old_day.name.removeprefix("date=")
                if new_day.exists():
                    raise FileExistsError(f"cannot migrate; destination exists: {new_day}")
                os.replace(old_day, new_day)
        return migrated

    def base_path(self, factor_id: str, version: int, availability: str) -> Path:
        if availability not in AVAILABILITIES:
            raise ValueError(f"unsupported availability={availability!r}")
        factor_id = _safe_component(factor_id)
        return (
            self.values_root
            / availability
            / factor_id
            / f"v{int(version)}.parquet"
        )

    def write_base(
        self,
        factor_id: str,
        version: int,
        values: pd.DataFrame,
        availability: str,
        *,
        overwrite: bool = False,
    ) -> Path:
        path = self.base_path(factor_id, version, availability)
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        out = _normalize_frame(
            values,
            availability=availability,
            factor_id=factor_id,
            version=version,
        )
        self._atomic_write(out, path)
        return path

    def append_daily_values(
        self,
        date: str,
        values: pd.DataFrame,
        availability: str,
    ) -> Path:
        """追加某个交易日的一个或多个因子值，不改写历史分区。"""
        day = _normalize_date(date)
        out = _normalize_frame(values, availability=availability, date=day)
        day_dir = self.updates_root / availability / day
        day_dir.mkdir(parents=True, exist_ok=True)
        path = day_dir / f"part-{uuid.uuid4().hex}.parquet"
        self._atomic_write(out, path)
        return path

    def _base_paths(
        self,
        factor_ids: Sequence[str] | None,
        versions: Sequence[int] | None,
        availability: str,
    ) -> list[Path]:
        root = self.values_root / availability
        legacy_root = self.values_root / f"availability={availability}"
        paths = sorted(
            set(root.glob("*/*.parquet"))
            | set(legacy_root.glob("*/*.parquet"))
            | set(legacy_root.glob("factor_id=*/version=v*/base.parquet"))
        )
        if factor_ids is not None:
            allowed = {str(item) for item in factor_ids}
            paths = [
                p for p in paths
                if (
                    p.parts[-3].removeprefix("factor_id=")
                    if p.parent.name.startswith("version=")
                    else p.parent.name
                ) in allowed
            ]
        if versions is not None:
            allowed_versions = {f"version=v{int(item)}" for item in versions}
            allowed_names = {f"v{int(item)}.parquet" for item in versions}
            paths = [
                p for p in paths
                if p.name in allowed_names
                or p.parent.name in allowed_versions
            ]
        return paths

    def _update_paths(
        self,
        availability: str,
        start: str | None,
        end: str | None,
    ) -> list[Path]:
        root = self.updates_root / availability
        if not root.exists():
            root = self.updates_root / f"availability={availability}"
        if not root.exists():
            return []
        paths = sorted(
            set(root.glob("*/part-*.parquet"))
            | set(root.glob("date=*/part-*.parquet"))
        )
        if start is not None:
            start = _normalize_date(start)
        if end is not None:
            end = _normalize_date(end)
        selected: list[Path] = []
        for path in paths:
            day = path.parent.name.removeprefix("date=")
            if start is not None and day < start:
                continue
            if end is not None and day > end:
                continue
            selected.append(path)
        return selected

    @staticmethod
    def _read_paths(paths: Iterable[Path]) -> list[pd.DataFrame]:
        frames: list[pd.DataFrame] = []
        for path in paths:
            if path.exists():
                frames.append(pd.read_parquet(path))
        return frames

    def read_values(
        self,
        *,
        factor_ids: Sequence[str] | None = None,
        versions: Sequence[int] | None = None,
        availability: str,
        start: str | None = None,
        end: str | None = None,
        codes: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        if availability not in AVAILABILITIES:
            raise ValueError(f"unsupported availability={availability!r}")
        base = self._base_paths(factor_ids, versions, availability)
        updates = self._update_paths(availability, start, end)
        frames = self._read_paths(base)
        frames.extend(self._read_paths(updates))
        if not frames:
            return pd.DataFrame(
                columns=["date", "code", "factor_id", "version", "value", "available_at"]
            )
        out = pd.concat(frames, ignore_index=True)
        out["date"] = _normalize_dates(out["date"])
        out["code"] = out["code"].astype(str)
        if start is not None:
            out = out[out["date"] >= _normalize_date(start)]
        if end is not None:
            out = out[out["date"] <= _normalize_date(end)]
        if factor_ids is not None:
            out = out[out["factor_id"].isin({str(item) for item in factor_ids})]
        if versions is not None:
            out = out[out["version"].isin({int(item) for item in versions})]
        if codes is not None:
            out = out[out["code"].isin({str(item) for item in codes})]
        out["_source_order"] = range(len(out))
        out = (
            out.sort_values("_source_order")
            .drop_duplicates(list(KEY_COLUMNS), keep="last")
            .drop(columns="_source_order")
            .sort_values(list(KEY_COLUMNS))
            .reset_index(drop=True)
        )
        return out

    @staticmethod
    def _parquet_may_contain_date(path: Path, date: str) -> bool:
        """Use row-group statistics to avoid reading irrelevant date ranges."""
        try:
            parquet = pq.ParquetFile(path)
            column_i = parquet.schema_arrow.get_field_index("date")
            if column_i < 0:
                return True
            for row_group_i in range(parquet.metadata.num_row_groups):
                stats = parquet.metadata.row_group(row_group_i).column(
                    column_i
                ).statistics
                if stats is None or not stats.has_min_max:
                    return True
                minimum = _normalize_date(stats.min)
                maximum = _normalize_date(stats.max)
                if minimum <= date <= maximum:
                    return True
            return False
        except Exception:
            # Missing or incomplete statistics must never cause a false
            # negative. Let Parquet's filtered reader evaluate the file.
            return True

    def existing_factor_versions_on_date(
        self,
        date: str,
        availability: str,
    ) -> dict[tuple[str, int], int]:
        """Return deduplicated row counts by factor/version for one date.

        This has the same base-plus-update, last-write-wins semantics as
        :meth:`read_values`, but only reads row groups that can contain the
        requested date. It is intended for daily incremental update checks.
        """
        day, paths = self._paths_for_date(date, availability)
        frames: list[pd.DataFrame] = []
        for path in paths:
            frame = pd.read_parquet(
                path,
                columns=["date", "code", "factor_id", "version"],
                filters=[("date", "==", day)],
            )
            if not frame.empty:
                frames.append(frame)
        if not frames:
            return {}
        values = pd.concat(frames, ignore_index=True)
        values["date"] = _normalize_dates(values["date"])
        values["code"] = values["code"].astype(str)
        values["factor_id"] = values["factor_id"].astype(str)
        values["version"] = values["version"].astype(int)
        values["_source_order"] = range(len(values))
        values = (
            values.sort_values("_source_order")
            .drop_duplicates(list(KEY_COLUMNS), keep="last")
            .drop(columns="_source_order")
        )
        return {
            (str(factor_id), int(version)): int(count)
            for (factor_id, version), count in values.groupby(
                ["factor_id", "version"], sort=False
            ).size().items()
        }

    def compact(self, availability: str | None = None) -> int:
        """合并增量文件到各因子 base，成功后删除对应增量文件。"""
        availabilities = [availability] if availability else sorted(AVAILABILITIES)
        compacted = 0
        for avail in availabilities:
            if avail not in AVAILABILITIES:
                raise ValueError(f"unsupported availability={avail!r}")
            paths = self._update_paths(avail, None, None)
            if not paths:
                continue
            update_frames = self._read_paths(paths)
            all_updates = pd.concat(update_frames, ignore_index=True)
            del update_frames
            grouped = all_updates.groupby(["factor_id", "version"], sort=False)
            for (factor_id, version), group in grouped:
                base_frames = self._read_paths(
                    self._base_paths([str(factor_id)], [int(version)], avail)
                )
                # Base paths are sorted. Group rows keep update-file order.
                # keep="last" is the same winner as read_values().
                merged = pd.concat([*base_frames, group], ignore_index=True)
                del base_frames
                merged["date"] = _normalize_dates(merged["date"])
                merged["code"] = merged["code"].astype(str)
                merged = merged.drop_duplicates(list(KEY_COLUMNS), keep="last")
                self.write_base(
                    str(factor_id),
                    int(version),
                    merged,
                    avail,
                    overwrite=True,
                )
                del merged
            del all_updates, grouped
            for path in paths:
                path.unlink(missing_ok=True)
                try:
                    path.parent.rmdir()
                except OSError:
                    pass
            compacted += len(paths)
        return compacted

    def validate(self) -> dict[str, object]:
        """检查 base/updates 的 schema 和重复主键。"""
        errors: list[str] = []
        base_count = 0
        update_count = 0
        base_paths = set(self.values_root.glob("*/*/*.parquet"))
        base_paths.update(
            self.values_root.glob("availability=*/factor_id=*/version=v*/base.parquet")
        )
        base_paths.update(self.values_root.glob("availability=*/*/*.parquet"))
        for path in sorted(base_paths):
            try:
                frame = pd.read_parquet(path)
                availability = (
                    next(
                        part.removeprefix("availability=")
                        for part in path.parts
                        if part.startswith("availability=")
                    )
                    if any(part.startswith("availability=") for part in path.parts)
                    else path.parts[-3]
                )
                _normalize_frame(
                    frame,
                    availability=availability,
                    factor_id=str(frame["factor_id"].iloc[0]),
                    version=int(frame["version"].iloc[0]),
                )
                base_count += 1
            except Exception as exc:
                errors.append(f"{path}: {type(exc).__name__}: {exc}")
        update_paths = set(self.updates_root.glob("*/*/part-*.parquet"))
        update_paths.update(self.updates_root.glob("availability=*/date=*/part-*.parquet"))
        for path in sorted(update_paths):
            try:
                frame = pd.read_parquet(path)
                availability = (
                    path.parts[-3].removeprefix("availability=")
                    if path.parts[-3].startswith("availability=")
                    else path.parts[-3]
                )
                _normalize_frame(frame, availability=availability)
                update_count += 1
            except Exception as exc:
                errors.append(f"{path}: {type(exc).__name__}: {exc}")
        return {
            "ok": not errors,
            "base_files": base_count,
            "update_files": update_count,
            "errors": errors,
        }

    @staticmethod
    def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            frame.to_parquet(temp, index=False)
            temp.replace(path)
        finally:
            if temp.exists():
                temp.unlink()
