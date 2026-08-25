"""Load precomputed daily field tensors from {date}.fea directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch


class FeaStockData:
    """
    Generic loader for project field fea files (not tied to a single data vendor).

    Tensor layout: (T + backtrack + future, n_features, n_stocks)
    """

    def __init__(
        self,
        field_root: Union[str, Path],
        start_time: str,
        end_time: str,
        feature_names: Optional[List[str]] = None,
        universe: Optional[List[str]] = None,
        max_backtrack_days: int = 30,
        max_future_days: int = 0,
        device: torch.device = torch.device("cuda:0"),
        preloaded_data: Optional[Tuple[torch.Tensor, pd.Index, pd.Index, List[str]]] = None,
    ) -> None:
        self.field_root = Path(field_root)
        self.daily_dir = self.field_root / "daily"
        self.max_backtrack_days = max_backtrack_days
        self.max_future_days = max_future_days
        self._start_time = start_time
        self._end_time = end_time
        self.device = device

        if preloaded_data is not None:
            data, dates, stock_ids, self._features = preloaded_data
            self.data = data
            self._dates = dates
            self._stock_ids = stock_ids
            return

        meta_path = self.field_root / "meta" / "feature_list.json"
        if feature_names is None:
            if not meta_path.exists():
                raise FileNotFoundError(f"missing feature_list.json under {self.field_root}")
            meta = json.loads(meta_path.read_text())
            feature_names = list(meta["feature_names"])
        self._features = list(feature_names)

        if universe is None:
            uni_path = self.field_root / "meta" / "universe.txt"
            if uni_path.exists():
                universe = [ln.strip() for ln in uni_path.read_text().splitlines() if ln.strip()]
            else:
                universe = None

        self.data, self._dates, self._stock_ids = self._load_tensor(
            start_time, end_time, self._features, universe
        )

    def _list_calendar_files(self, start: str, end: str) -> List[Path]:
        files = sorted(self.daily_dir.glob("*.fea"))
        out: List[Path] = []
        for fp in files:
            day = fp.stem
            try:
                ts = pd.Timestamp(day)
            except ValueError:
                continue
            if pd.Timestamp(start) <= ts <= pd.Timestamp(end):
                out.append(fp)
        return out

    def _load_tensor(
        self,
        start: str,
        end: str,
        features: List[str],
        universe: Optional[List[str]],
    ) -> Tuple[torch.Tensor, pd.Index, pd.Index]:
        cal_files = self._list_calendar_files(start, end)
        if not cal_files:
            raise ValueError(f"no fea files in {self.daily_dir} for [{start}, {end}]")

        cal_dates = [pd.Timestamp(fp.stem) for fp in cal_files]
        cal_index = pd.Index(cal_dates)
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        start_idx = int(cal_index.searchsorted(start_ts))
        end_idx = int(cal_index.searchsorted(end_ts))
        if start_idx >= len(cal_index):
            start_idx = len(cal_index) - 1
        if end_idx >= len(cal_index):
            end_idx = len(cal_index) - 1
        elif cal_index[end_idx] != end_ts:
            end_idx = max(0, end_idx - 1)

        bt_start = max(0, start_idx - self.max_backtrack_days)
        fut_end = min(len(cal_files) - 1, end_idx + self.max_future_days)
        use_files = cal_files[bt_start : fut_end + 1]
        use_dates = [pd.Timestamp(fp.stem) for fp in use_files]

        code_set: Optional[set[str]] = set(universe) if universe else None
        stock_order: Optional[List[str]] = list(universe) if universe else None
        rows_by_date: dict[pd.Timestamp, pd.DataFrame] = {}

        for fp, dt in zip(use_files, use_dates):
            df = pd.read_feather(fp)
            if "code" not in df.columns:
                raise ValueError(f"{fp} missing code column")
            if code_set is not None:
                df = df[df["code"].isin(code_set)]
            rows_by_date[dt] = df.set_index("code")

        if stock_order is None:
            codes: set[str] = set()
            for df in rows_by_date.values():
                codes.update(df.index.tolist())
            stock_order = sorted(codes)

        stock_ids = pd.Index(stock_order)
        n_days = len(use_dates)
        n_stocks = len(stock_ids)
        n_feat = len(features)
        arr = np.full((n_days, n_feat, n_stocks), np.nan, dtype=np.float32)

        for i, dt in enumerate(use_dates):
            df = rows_by_date.get(dt)
            if df is None or df.empty:
                continue
            block = df.reindex(stock_order)[features].to_numpy(dtype=np.float32)
            arr[i] = block.T

        tensor = torch.tensor(arr, dtype=torch.float, device=self.device)
        return tensor, pd.Index(use_dates), stock_ids

    def __getitem__(self, slc: slice) -> "FeaStockData":
        if slc.step is not None:
            raise ValueError("Only support slice with step=None")
        if isinstance(slc.start, str):
            return self[self.find_date_slice(slc.start, slc.stop)]
        start, stop = slc.start, slc.stop
        start = 0 if start is None else start
        stop = (self.data.shape[0] if stop is None else stop) + self.max_future_days + self.max_backtrack_days
        start = max(0, start)
        stop = min(self.data.shape[0], stop)
        idx_range = slice(start, stop)
        data = self.data[idx_range]
        remaining = data.isnan().reshape(-1, data.shape[-1]).all(dim=0).logical_not().nonzero().flatten()
        data = data[:, :, remaining]
        return FeaStockData(
            field_root=self.field_root,
            start_time=self._dates[start + self.max_backtrack_days].strftime("%Y-%m-%d"),
            end_time=self._dates[stop - 1 - self.max_future_days].strftime("%Y-%m-%d"),
            feature_names=self._features,
            max_backtrack_days=self.max_backtrack_days,
            max_future_days=self.max_future_days,
            device=self.device,
            preloaded_data=(data, self._dates[idx_range], self._stock_ids[remaining.tolist()], self._features),
        )

    def find_date_index(self, date: str, exclusive: bool = False) -> int:
        ts = pd.Timestamp(date)
        idx: int = self._dates.searchsorted(ts)  # type: ignore
        if exclusive and self._dates[idx] == ts:
            idx += 1
        idx -= self.max_backtrack_days
        if idx < 0 or idx > self.n_days:
            raise ValueError(f"Date {date} is out of range: available [{self._start_time}, {self._end_time}]")
        return idx

    def find_date_slice(self, start_time: Optional[str] = None, end_time: Optional[str] = None) -> slice:
        start = None if start_time is None else self.find_date_index(start_time)
        stop = None if end_time is None else self.find_date_index(end_time, exclusive=False)
        return slice(start, stop)

    @property
    def n_features(self) -> int:
        return len(self._features)

    @property
    def n_stocks(self) -> int:
        return self.data.shape[-1]

    @property
    def n_days(self) -> int:
        return self.data.shape[0] - self.max_backtrack_days - self.max_future_days

    @property
    def stock_ids(self) -> pd.Index:
        return self._stock_ids

    @property
    def feature_names(self) -> List[str]:
        return self._features


def load_label_tensor(
    label_root: Union[str, Path],
    dates: pd.Index,
    stock_ids: pd.Index,
    max_backtrack_days: int,
    max_future_days: int,
    label_col: str = "y",
    device: torch.device = torch.device("cuda:0"),
) -> torch.Tensor:
    """
    Load external labels aligned to FeaStockData core window.

    ``label_root`` may be:
      - a directory of daily ``{YYYYMMDD}.fea`` with columns (code, y)
      - a single long-table ``.fea`` with columns (date, code, y)
    """
    label_root = Path(label_root)
    core_dates = dates[max_backtrack_days : len(dates) - max_future_days if max_future_days else len(dates)]
    code_to_j = {c: j for j, c in enumerate(stock_ids.tolist())}
    arr = np.full((len(core_dates), len(stock_ids)), np.nan, dtype=np.float32)

    if label_root.is_file():
        df_all = pd.read_feather(label_root)
        need = {"date", "code", label_col}
        missing = need - set(df_all.columns)
        if missing:
            raise ValueError(f"{label_root} missing columns: {sorted(missing)}")
        df_all = df_all[["date", "code", label_col]].copy()
        df_all["date"] = df_all["date"].astype(str).str.replace("-", "", regex=False)
        day_set = {pd.Timestamp(dt).strftime("%Y%m%d") for dt in core_dates}
        df_all = df_all[df_all["date"].isin(day_set)]
        day_to_i = {pd.Timestamp(dt).strftime("%Y%m%d"): i for i, dt in enumerate(core_dates)}
        df_all["i"] = df_all["date"].map(day_to_i)
        df_all["j"] = df_all["code"].map(code_to_j)
        df_all = df_all.dropna(subset=["i", "j"])
        if not df_all.empty:
            ii = df_all["i"].astype(np.int64).to_numpy()
            jj = df_all["j"].astype(np.int64).to_numpy()
            arr[ii, jj] = df_all[label_col].to_numpy(dtype=np.float32)
        return torch.tensor(arr, dtype=torch.float, device=device)

    if not label_root.is_dir():
        raise FileNotFoundError(f"label path not found: {label_root}")

    for i, dt in enumerate(core_dates):
        day = pd.Timestamp(dt).strftime("%Y%m%d")
        fp = label_root / f"{day}.fea"
        if not fp.exists():
            continue
        df = pd.read_feather(fp, columns=["code", label_col])
        if label_col not in df.columns:
            raise ValueError(f"{fp} missing column {label_col}")
        idx = df["code"].map(code_to_j)
        valid = idx.notna()
        if not valid.any():
            continue
        arr[i, idx[valid].astype(np.int64).to_numpy()] = df.loc[valid, label_col].to_numpy(dtype=np.float32)

    return torch.tensor(arr, dtype=torch.float, device=device)
