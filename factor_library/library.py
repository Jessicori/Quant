"""因子库门面：让注册表驱动因子值入库并提供一致性检查。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from .registry import FactorRegistry
from .store import ParquetValueStore
from .paths import resolve_library_root


LOGGER = logging.getLogger(__name__)


class FactorLibrary:
    """注册表和 Parquet 值存储之间的事务编排层。"""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = resolve_library_root(root)
        self.registry = FactorRegistry(self.root)
        self.store = ParquetValueStore(self.root)

    def export_manifest(self, output: str | Path | None = None) -> Path:
        """Write the current registry snapshot to factorZoo/factors.json."""
        target = Path(output) if output is not None else self.root / "factors.json"
        return self.registry.export_manifest(target)

    def _refresh_manifest(self) -> None:
        try:
            self.export_manifest()
        except Exception:
            LOGGER.warning("could not refresh factor manifest", exc_info=True)

    def register_candidate(
        self,
        metadata: Mapping[str, Any],
        *,
        candidate_id: str | None = None,
    ) -> dict[str, Any]:
        result = self.registry.register_candidate(metadata, candidate_id=candidate_id)
        self._refresh_manifest()
        return result

    def record_validation(
        self,
        candidate_id: str,
        metrics: Mapping[str, Any],
        config: Mapping[str, Any],
        *,
        passed: bool,
    ) -> dict[str, Any]:
        result = self.registry.record_validation(
            candidate_id,
            metrics,
            config,
            passed=passed,
        )
        self._refresh_manifest()
        return result

    def promote_candidate(
        self,
        candidate_id: str,
        factor_id: str,
        values: pd.DataFrame,
    ) -> dict[str, Any]:
        """验证通过后完成正式注册和 base Parquet 写入。"""
        promoted = self.registry.begin_promotion(candidate_id, factor_id)
        version = int(promoted["version"])
        availability = str(promoted["availability"])
        try:
            path = self.store.write_base(
                factor_id,
                version,
                values,
                availability,
            )
            self.store.upsert_index_from_values(values, availability)
            completed = self.registry.complete_promotion(
                factor_id,
                version,
                str(path.relative_to(self.root)),
            )
            self._refresh_manifest()
            return completed
        except Exception as exc:
            self.registry.fail_promotion(factor_id, version, str(exc))
            raise

    def create_version(
        self,
        factor_id: str,
        metadata: Mapping[str, Any],
        *,
        candidate_id: str | None = None,
    ) -> dict[str, Any]:
        result = self.registry.create_version(
            factor_id,
            metadata,
            candidate_id=candidate_id,
        )
        self._refresh_manifest()
        return result

    def append_daily_values(
        self,
        date: str,
        values: pd.DataFrame,
        availability: str,
        *,
        rebuild_index: bool = True,
    ) -> Path:
        path = self.store.append_daily_values(date, values, availability)
        if rebuild_index:
            self.store.rebuild_index(availability)
        return path

    def upsert_index_for_date(self, date: str, availability: str) -> Path | None:
        """Merge one execution date's stored date/code pairs into the index."""
        return self.store.upsert_index_for_date(date, availability)

    def compact_updates(
        self,
        availability: str | None = None,
        *,
        rebuild_index: bool = True,
    ) -> int:
        """Merge daily update partitions into per-factor base parquet files."""
        compacted = self.store.compact(availability)
        if rebuild_index:
            targets = (
                [availability]
                if availability is not None
                else ["daily", "morning"]
            )
            for item in targets:
                self.store.rebuild_index(item)
        return compacted

    def migrate_storage_layout(self) -> list[tuple[Path, Path]]:
        """Migrate legacy factor_id/version directory paths and registry links."""
        migrated = self.store.migrate_legacy_layout()
        for old, new in migrated:
            availability = next(
                part.removeprefix("availability=")
                for part in old.parts
                if part.startswith("availability=")
            )
            if old.parts[-2].startswith("version="):
                factor_id = old.parts[-3].removeprefix("factor_id=")
                version = int(old.parts[-2].removeprefix("version=v"))
            else:
                factor_id = old.parts[-2]
                version = int(old.stem.removeprefix("v"))
            self.registry.update_value_store_path(
                factor_id,
                version,
                str(new.relative_to(self.root)),
            )
        for availability in ("daily", "morning"):
            self.store.rebuild_index(availability)
        return migrated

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
        return self.store.read_values(
            factor_ids=factor_ids,
            versions=versions,
            availability=availability,
            start=start,
            end=end,
            codes=codes,
        )

    def list_factors(self, **filters: Any) -> list[dict[str, Any]]:
        return self.registry.list_factors(**filters)

    def snapshot_factor_set(
        self,
        name: str,
        members: Iterable[tuple[str, int] | Mapping[str, Any]],
        *,
        description: str = "",
        metadata: Mapping[str, Any] | None = None,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        return self.registry.snapshot_factor_set(
            name,
            members,
            description=description,
            metadata=metadata,
            snapshot_id=snapshot_id,
        )

    def export_fea(self, **kwargs: Any) -> pd.DataFrame:
        from .export import export_fea

        return export_fea(self, **kwargs)

    def validate_integrity(self) -> dict[str, Any]:
        report: dict[str, Any] = {"ok": True, "errors": []}
        store_report = self.store.validate()
        report["store"] = store_report
        if not bool(store_report["ok"]):
            report["ok"] = False
            report["errors"].extend(store_report["errors"])

        for item in self.registry.list_factors(status="active"):
            path_text = item.get("value_store_path")
            if not path_text:
                report["ok"] = False
                report["errors"].append(
                    f"{item['factor_id']} v{item['version']} has no value_store_path"
                )
                continue
            path = self.root / str(path_text)
            if not path.is_file():
                report["ok"] = False
                report["errors"].append(f"missing value file: {path}")
        return report
