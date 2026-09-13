"""Feather / Arrow IPC 读写，避免 pandas.read_feather 弃用警告。"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

PathLike = Union[str, Path]


def read_fea(path: PathLike) -> pd.DataFrame:
    with pa.memory_map(str(path), "r") as src:
        return ipc.open_file(src).read_all().to_pandas()


def write_fea(df: pd.DataFrame, path: PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
