"""因子注册表：候选登记、版本生命周期和因子集合快照。"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .paths import FACTOR_ZOO_ROOT, resolve_library_root


SOURCE_TYPES = frozenset({"manual", "gp", "rl", "ai"})
RAW_DATA_TYPES = frozenset({"1d", "5m", "tick"})
AVAILABILITIES = frozenset({"daily", "morning"})
STATUSES = frozenset(
    {"candidate", "validated", "materializing", "active", "rejected", "deprecated"}
)
TIME_PROFILES = {
    "daily": {
        "data_lag": "T-1",
        "data_cutoff_time": "15:00",
    },
    "morning": {
        "data_lag": "T",
        "data_cutoff_time": "11:30",
    },
}
_FACTOR_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class RegistryError(RuntimeError):
    """因子注册表业务错误。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _unjson(value: str | None) -> Any:
    if not value:
        return {}
    return json.loads(value)


def expression_hash(formula: str) -> str:
    normalized = " ".join(str(formula).strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _new_candidate_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"TMP-{stamp}-{uuid.uuid4().hex[:10]}"


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def iter_field_batches(value: Any) -> list[str]:
    """Return field-batch paths from a string, a list, or a stored JSON list.

    One batch stays a plain path. Several batches are a list of paths.
    """
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return [text]
            if isinstance(parsed, list):
                return _field_batch_names(parsed)
        return [text]
    if isinstance(value, (list, tuple)):
        return _field_batch_names(value)
    raise ValueError(
        f"field_batch must be a string or a list of strings, got {type(value).__name__}"
    )


def _field_batch_names(items: Iterable[Any]) -> list[str]:
    names: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("field_batch entries must be non-empty strings")
        names.append(item.strip())
    if len(names) != len(set(names)):
        raise ValueError("field_batch lists the same batch more than once")
    return names


def stored_field_batch(value: Any) -> str | None:
    """Serialize field batches for the TEXT column. One path stays a string."""
    names = iter_field_batches(value)
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    return json.dumps(names, ensure_ascii=False)


def displayed_field_batch(stored: str | None) -> str | list[str] | None:
    """Decode the TEXT column. A JSON list comes back as a list of paths."""
    if stored is None:
        return None
    names = iter_field_batches(stored)
    if not names:
        return None
    if len(names) == 1 and not stored.strip().startswith("["):
        return names[0]
    return names


def _require_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    required = (
        "name",
        "formula",
        "source_type",
        "label_definition",
        "availability",
    )
    missing = [key for key in required if metadata.get(key) in (None, "")]
    if missing:
        raise ValueError(f"factor metadata missing: {', '.join(missing)}")

    out = dict(metadata)
    # 计算窗口由入库计算流程统一采用 2021 年至今，不再进入正式元数据。
    out.pop("calc_start", None)
    out.pop("calc_end", None)
    out.pop("validation_config", None)
    if out["source_type"] not in SOURCE_TYPES:
        raise ValueError(f"unsupported source_type={out['source_type']!r}")
    if out["availability"] not in AVAILABILITIES:
        raise ValueError(f"unsupported availability={out['availability']!r}")
    out["raw_data"] = _optional_text(out.get("raw_data"))
    out["field_batch"] = stored_field_batch(out.get("field_batch"))
    if out["raw_data"] is not None and out["raw_data"] not in RAW_DATA_TYPES:
        raise ValueError(f"unsupported raw_data={out['raw_data']!r}")
    if out["raw_data"] is None and out["field_batch"] is None:
        raise ValueError("at least one of raw_data or field_batch is required")
    if "status" in out and out["status"] not in STATUSES:
        raise ValueError(f"unsupported status={out['status']!r}")
    out.setdefault("meaning", "")
    out.setdefault("generated_at", utc_now())
    out.setdefault("code_commit", "")
    out.setdefault("expression_hash", expression_hash(str(out["formula"])))
    out.setdefault("metrics", {})
    out.setdefault("extra", {})
    for key in ("validation_ic", "validation_icir", "validation_missing_rate"):
        value = out.setdefault(key, None)
        if value is not None:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
            out[key] = value
    out.update(TIME_PROFILES[out["availability"]])
    return out


class FactorRegistry:
    """SQLite 因子注册表。

    候选记录使用临时 ID 进入 ``factor_versions``，验证通过后再绑定正式
    ``factor_id`` 和版本号。值文件由 ``FactorLibrary`` 在 materializing
    状态下写入，完成后再将版本置为 active。
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = resolve_library_root(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "registry.db"
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _initialize(self) -> None:
        schema_path = FACTOR_ZOO_ROOT / "schema.sql"
        schema = schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        item = dict(row)
        for key in (
            "label_definition_json",
            "metrics_json",
            "extra_json",
            "metadata_json",
        ):
            if key in item:
                item[key.removesuffix("_json")] = _unjson(item.pop(key))
        if item.get("factor_id") is not None:
            item.pop("validation_config", None)
        if "field_batch" in item:
            item["field_batch"] = displayed_field_batch(item.get("field_batch"))
        return item

    def _find_record(
        self, conn: sqlite3.Connection, candidate_id: str
    ) -> sqlite3.Row | None:
        return conn.execute(
            """
            SELECT * FROM factor_versions
            WHERE record_id = ? OR source_candidate_id = ?
            """,
            (candidate_id, candidate_id),
        ).fetchone()

    def register_candidate(
        self,
        metadata: Mapping[str, Any],
        *,
        candidate_id: str | None = None,
    ) -> dict[str, Any]:
        """登记候选因子，初始状态为 candidate。"""
        data = _require_metadata(metadata)
        candidate_id = candidate_id or str(data.get("source_candidate_id") or _new_candidate_id())
        if not candidate_id.startswith("TMP-"):
            raise ValueError("candidate_id must start with TMP-")
        created_at = utc_now()

        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO factor_versions (
                    record_id, factor_id, version, source_candidate_id,
                    parent_factor_id, name, meaning, formula, source_type,
                    expression_hash, raw_data, field_batch, label_definition_json,
                    availability, data_lag, data_cutoff_time,
                    generated_at,
                    created_at, code_commit,
                    metrics_json,
                    validation_ic, validation_icir, validation_missing_rate,
                    extra_json, status
                ) VALUES (
                    :record_id, NULL, NULL, :source_candidate_id,
                    :parent_factor_id, :name, :meaning, :formula, :source_type,
                    :expression_hash, :raw_data, :field_batch, :label_definition_json,
                    :availability, :data_lag, :data_cutoff_time,
                    :generated_at,
                    :created_at, :code_commit,
                    :metrics_json,
                    :validation_ic, :validation_icir, :validation_missing_rate,
                    :extra_json, 'candidate'
                )
                """,
                {
                    "record_id": candidate_id,
                    "source_candidate_id": candidate_id,
                    "parent_factor_id": data.get("parent_factor_id"),
                    "name": str(data["name"]),
                    "meaning": str(data["meaning"]),
                    "formula": str(data["formula"]),
                    "source_type": str(data["source_type"]),
                    "expression_hash": str(data["expression_hash"]),
                    "raw_data": data["raw_data"],
                    "field_batch": data["field_batch"],
                    "label_definition_json": _json(data["label_definition"]),
                    "availability": str(data["availability"]),
                    "data_lag": data["data_lag"],
                    "data_cutoff_time": data["data_cutoff_time"],
                    "generated_at": str(data["generated_at"]),
                    "created_at": created_at,
                    "code_commit": str(data["code_commit"]),
                    "metrics_json": _json(data["metrics"]),
                    "validation_ic": data["validation_ic"],
                    "validation_icir": data["validation_icir"],
                    "validation_missing_rate": data["validation_missing_rate"],
                    "extra_json": _json(data["extra"]),
                },
            )
            self._event(conn, candidate_id, "candidate_registered", data)
        return self.get_record(candidate_id)  # type: ignore[return-value]

    def record_validation(
        self,
        candidate_id: str,
        metrics: Mapping[str, Any],
        config: Mapping[str, Any],
        *,
        passed: bool,
    ) -> dict[str, Any]:
        """登记验证结果；``passed`` 决定进入 validated 或 rejected。"""
        status = "validated" if passed else "rejected"
        now = utc_now()
        with self._transaction() as conn:
            row = self._find_record(conn, candidate_id)
            if row is None:
                raise RegistryError(f"candidate not found: {candidate_id}")
            if row["factor_id"] is not None:
                raise RegistryError("cannot validate an already promoted factor version")
            if row["status"] not in {"candidate", "validated", "rejected"}:
                raise RegistryError(f"invalid validation state: {row['status']}")
            conn.execute(
                """
                UPDATE factor_versions
                SET metrics_json = ?, validated_at = ?, status = ?
                WHERE record_id = ?
                """,
                (_json(metrics), now if passed else None, status, row["record_id"]),
            )
            self._event(
                conn,
                row["record_id"],
                "validation_recorded",
                {"metrics": dict(metrics), "config": dict(config), "passed": passed},
            )
        return self.get_record(candidate_id)  # type: ignore[return-value]

    def begin_promotion(self, candidate_id: str, factor_id: str) -> dict[str, Any]:
        """绑定正式 ID 和版本，并进入 materializing 状态。"""
        if not _FACTOR_ID_RE.fullmatch(factor_id):
            raise ValueError(f"invalid factor_id={factor_id!r}")
        with self._transaction() as conn:
            row = self._find_record(conn, candidate_id)
            if row is None:
                raise RegistryError(f"candidate not found: {candidate_id}")
            if row["status"] != "validated":
                raise RegistryError(
                    f"candidate must be validated before promotion: {row['status']}"
                )
            existing = conn.execute(
                "SELECT * FROM factors WHERE factor_id = ?", (factor_id,)
            ).fetchone()
            parent = row["parent_factor_id"]
            if existing is None:
                version = 1
                conn.execute(
                    """
                    INSERT INTO factors (
                        factor_id, name, current_version, current_status,
                        source_candidate_id, created_at, updated_at, metadata_json
                    ) VALUES (?, ?, ?, 'materializing', ?, ?, ?, '{}')
                    """,
                    (
                        factor_id,
                        row["name"],
                        version,
                        row["source_candidate_id"],
                        utc_now(),
                        utc_now(),
                    ),
                )
            else:
                if parent and parent != factor_id:
                    raise RegistryError(
                        f"candidate parent {parent!r} does not match {factor_id!r}"
                    )
                version_row = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS n FROM factor_versions WHERE factor_id = ?",
                    (factor_id,),
                ).fetchone()
                version = int(version_row["n"]) + 1
                conn.execute(
                    """
                    UPDATE factors
                    SET name = ?, current_version = ?, current_status = 'materializing',
                        updated_at = ?
                    WHERE factor_id = ?
                    """,
                    (row["name"], version, utc_now(), factor_id),
                )
            conn.execute(
                """
                UPDATE factor_versions
                SET factor_id = ?, version = ?, status = 'materializing',
                    promoted_at = ?
                WHERE record_id = ?
                """,
                (factor_id, version, utc_now(), row["record_id"]),
            )
            self._event(
                conn,
                row["record_id"],
                "promotion_started",
                {"factor_id": factor_id, "version": version},
            )
        return self.get_version(factor_id, version)  # type: ignore[return-value]

    def complete_promotion(
        self,
        factor_id: str,
        version: int,
        value_store_path: str,
    ) -> dict[str, Any]:
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM factor_versions
                WHERE factor_id = ? AND version = ?
                """,
                (factor_id, version),
            ).fetchone()
            if row is None:
                raise RegistryError(f"version not found: {factor_id} v{version}")
            if row["status"] != "materializing":
                raise RegistryError(f"version is not materializing: {row['status']}")
            now = utc_now()
            conn.execute(
                """
                UPDATE factor_versions
                SET value_store_path = ?, promoted_at = ?, status = 'active'
                WHERE factor_id = ? AND version = ?
                """,
                (value_store_path, now, factor_id, version),
            )
            conn.execute(
                """
                UPDATE factors
                SET current_version = ?, current_status = 'active', updated_at = ?
                WHERE factor_id = ?
                """,
                (version, now, factor_id),
            )
            self._event(
                conn,
                row["record_id"],
                "promotion_completed",
                {"factor_id": factor_id, "version": version, "value_store_path": value_store_path},
            )
        return self.get_version(factor_id, version)  # type: ignore[return-value]

    def update_value_store_path(
        self,
        factor_id: str,
        version: int,
        value_store_path: str,
    ) -> None:
        with self._transaction() as conn:
            updated = conn.execute(
                """
                UPDATE factor_versions
                SET value_store_path = ?
                WHERE factor_id = ? AND version = ?
                """,
                (value_store_path, factor_id, int(version)),
            ).rowcount
            if updated != 1:
                raise RegistryError(f"version not found: {factor_id} v{version}")

    def fail_promotion(self, factor_id: str, version: int, error: str) -> None:
        """值写入失败时回退到 validated，保留错误事件以便重试。"""
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT record_id FROM factor_versions
                WHERE factor_id = ? AND version = ? AND status = 'materializing'
                """,
                (factor_id, version),
            ).fetchone()
            if row is None:
                raise RegistryError(f"materializing version not found: {factor_id} v{version}")
            conn.execute(
                """
                UPDATE factor_versions
                SET factor_id = NULL, version = NULL, promoted_at = NULL,
                    value_store_path = NULL, status = 'validated'
                WHERE record_id = ?
                """,
                (row["record_id"],),
            )
            previous = conn.execute(
                """
                SELECT version, status FROM factor_versions
                WHERE factor_id = ? AND status IN ('active', 'deprecated')
                ORDER BY version DESC LIMIT 1
                """,
                (factor_id,),
            ).fetchone()
            if previous is None:
                conn.execute("DELETE FROM factors WHERE factor_id = ?", (factor_id,))
            else:
                conn.execute(
                    """
                    UPDATE factors
                    SET current_version = ?, current_status = ?, updated_at = ?
                    WHERE factor_id = ?
                    """,
                    (previous["version"], previous["status"], utc_now(), factor_id),
                )
            self._event(conn, row["record_id"], "promotion_failed", {"error": error})

    def create_version(
        self,
        factor_id: str,
        metadata: Mapping[str, Any],
        *,
        candidate_id: str | None = None,
    ) -> dict[str, Any]:
        """为已有逻辑因子登记下一版本候选。"""
        if self.get_factor(factor_id) is None:
            raise RegistryError(f"factor not found: {factor_id}")
        data = dict(metadata)
        data["parent_factor_id"] = factor_id
        return self.register_candidate(data, candidate_id=candidate_id)

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return self._row_to_dict(self._find_record(conn, record_id))

    def get_factor(self, factor_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM factors WHERE factor_id = ?", (factor_id,)
            ).fetchone()
            return self._row_to_dict(row)

    def get_version(
        self, factor_id: str, version: int | None = None
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            if version is None:
                row = conn.execute(
                    """
                    SELECT v.* FROM factor_versions v
                    JOIN factors f ON f.factor_id = v.factor_id
                    WHERE v.factor_id = ? AND v.version = f.current_version
                    """,
                    (factor_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM factor_versions
                    WHERE factor_id = ? AND version = ?
                    """,
                    (factor_id, version),
                ).fetchone()
            return self._row_to_dict(row)

    def list_factors(
        self,
        *,
        status: str | None = None,
        source_type: str | None = None,
        availability: str | None = None,
        raw_data: str | None = None,
        field_batch: str | None = None,
        factor_id: str | None = None,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if not include_candidates:
            clauses.append("factor_id IS NOT NULL")
        if status:
            if status not in STATUSES:
                raise ValueError(f"unsupported status={status!r}")
            clauses.append("status = ?")
            params.append(status)
        if source_type:
            if source_type not in SOURCE_TYPES:
                raise ValueError(f"unsupported source_type={source_type!r}")
            clauses.append("source_type = ?")
            params.append(source_type)
        if availability:
            if availability not in AVAILABILITIES:
                raise ValueError(f"unsupported availability={availability!r}")
            clauses.append("availability = ?")
            params.append(availability)
        if raw_data:
            if raw_data not in RAW_DATA_TYPES:
                raise ValueError(f"unsupported raw_data={raw_data!r}")
            clauses.append("raw_data = ?")
            params.append(raw_data)
        if field_batch:
            clauses.append("field_batch = ?")
            params.append(field_batch)
        if factor_id:
            clauses.append("factor_id = ?")
            params.append(factor_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM factor_versions
                {where}
                ORDER BY factor_id, version, created_at, record_id
                """,
                params,
            ).fetchall()
            return [self._row_to_dict(row) for row in rows]  # type: ignore[list-item]

    def snapshot_factor_set(
        self,
        name: str,
        members: Iterable[tuple[str, int] | Mapping[str, Any]],
        *,
        description: str = "",
        metadata: Mapping[str, Any] | None = None,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        snapshot_id = snapshot_id or f"SET-{uuid.uuid4().hex[:12]}"
        member_list = list(members)
        if not member_list:
            raise ValueError("factor set must contain at least one member")
        created_at = utc_now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO factor_set_snapshots
                    (snapshot_id, name, created_at, description, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (snapshot_id, name, created_at, description, _json(metadata or {})),
            )
            for ordinal, member in enumerate(member_list):
                if isinstance(member, Mapping):
                    fid = str(member["factor_id"])
                    version = int(member["version"])
                    column_name = str(member.get("column_name") or f"F{ordinal + 1:03d}")
                else:
                    fid, version = str(member[0]), int(member[1])
                    column_name = f"F{ordinal + 1:03d}"
                exists = conn.execute(
                    """
                    SELECT 1 FROM factor_versions
                    WHERE factor_id = ? AND version = ? AND status IN ('active', 'deprecated')
                    """,
                    (fid, version),
                ).fetchone()
                if exists is None:
                    raise RegistryError(f"snapshot member not available: {fid} v{version}")
                conn.execute(
                    """
                    INSERT INTO factor_set_members
                        (snapshot_id, ordinal, factor_id, version, column_name)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (snapshot_id, ordinal, fid, version, column_name),
                )
        return self.get_snapshot(snapshot_id)  # type: ignore[return-value]

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM factor_set_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if row is None:
                return None
            result = self._row_to_dict(row) or {}
            members = conn.execute(
                """
                SELECT ordinal, factor_id, version, column_name
                FROM factor_set_members WHERE snapshot_id = ? ORDER BY ordinal
                """,
                (snapshot_id,),
            ).fetchall()
            result["members"] = [dict(item) for item in members]
            return result

    def export_manifest(self, output: str | Path) -> Path:
        """导出完整注册表快照，支持 JSON 或 Parquet。"""
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        records = self.list_factors(include_candidates=True)
        if output.suffix.lower() == ".parquet":
            import pandas as pd

            frame = pd.DataFrame(records)
            for column in (
                "label_definition",
                "metrics",
                "extra",
            ):
                if column in frame:
                    frame[column] = frame[column].map(_json)
            frame.to_parquet(output, index=False)
        else:
            payload = {
                "schema_version": "5",
                "exported_at": utc_now(),
                "factor_count": len(records),
                "active_factor_count": sum(
                    1 for item in records if item.get("status") == "active"
                ),
                "factor_versions": records,
            }
            output.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        return output

    @staticmethod
    def _event(
        conn: sqlite3.Connection,
        record_id: str,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO factor_events(record_id, event_type, payload_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (record_id, event_type, _json(payload or {}), utc_now()),
        )
