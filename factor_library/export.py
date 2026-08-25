"""从因子库导出模型可直接读取的 ``date, code, F*`` Feather 文件。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .library import FactorLibrary


def _members_from_input(
    library: FactorLibrary,
    members: Iterable[tuple[str, int] | Mapping[str, Any]] | None,
    snapshot_id: str | None,
) -> list[dict[str, Any]]:
    if snapshot_id:
        if members is not None:
            raise ValueError("members and snapshot_id are mutually exclusive")
        snapshot = library.registry.get_snapshot(snapshot_id)
        if snapshot is None:
            raise KeyError(f"factor set not found: {snapshot_id}")
        members = snapshot["members"]
    if members is None:
        raise ValueError("provide members or snapshot_id")
    result: list[dict[str, Any]] = []
    for ordinal, member in enumerate(members):
        if isinstance(member, Mapping):
            result.append(
                {
                    "factor_id": str(member["factor_id"]),
                    "version": int(member["version"]),
                    "column_name": str(member.get("column_name") or f"F{ordinal + 1:03d}"),
                }
            )
        else:
            result.append(
                {
                    "factor_id": str(member[0]),
                    "version": int(member[1]),
                    "column_name": f"F{ordinal + 1:03d}",
                }
            )
    if not result:
        raise ValueError("factor set is empty")
    names = [item["column_name"] for item in result]
    if len(names) != len(set(names)):
        raise ValueError("factor set contains duplicate column_name")
    return result


def export_fea(
    library: FactorLibrary,
    *,
    members: Iterable[tuple[str, int] | Mapping[str, Any]] | None = None,
    snapshot_id: str | None = None,
    availability: str,
    start: str | None = None,
    end: str | None = None,
    codes: Sequence[str] | None = None,
    output: str | Path | None = None,
) -> pd.DataFrame:
    """读取指定因子版本并导出宽表；返回值始终为 DataFrame。"""
    selected = _members_from_input(library, members, snapshot_id)
    factor_ids = [item["factor_id"] for item in selected]
    versions = sorted({int(item["version"]) for item in selected})
    values = library.read_values(
        factor_ids=factor_ids,
        versions=versions,
        availability=availability,
        start=start,
        end=end,
        codes=codes,
    )
    selected_keys = {
        (item["factor_id"], int(item["version"])) for item in selected
    }
    if not values.empty:
        values = values[
            values.apply(
                lambda row: (row["factor_id"], int(row["version"])) in selected_keys,
                axis=1,
            )
        ]

    try:
        index = library.store.read_index(availability)
        index["date"] = (
            index["date"]
            .astype(str)
            .str.replace("-", "", regex=False)
            .str[:8]
        )
        index["code"] = index["code"].astype(str)
        if start is not None:
            index = index[index["date"] >= str(start).replace("-", "")[:8]]
        if end is not None:
            index = index[index["date"] <= str(end).replace("-", "")[:8]]
        if codes is not None:
            index = index[index["code"].isin({str(c) for c in codes})]
        result = index[["date", "code"]].copy()
        result = result.drop_duplicates(["date", "code"])
    except FileNotFoundError:
        if values.empty:
            result = pd.DataFrame(columns=["date", "code"])
        else:
            result = values[["date", "code"]].drop_duplicates().copy()

    value_key = ["date", "code"]
    for item in selected:
        key = (item["factor_id"], int(item["version"]))
        subset = values[
            (values["factor_id"] == key[0]) & (values["version"] == key[1])
        ][value_key + ["value"]].rename(columns={"value": item["column_name"]})
        result = result.merge(subset, on=value_key, how="left")
        if item["column_name"] not in result:
            result[item["column_name"]] = np.nan
    columns = ["date", "code"] + [item["column_name"] for item in selected]
    result = result[columns].sort_values(["date", "code"]).reset_index(drop=True)
    for column in columns[2:]:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("float32")
    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_feather(output_path)
    return result
