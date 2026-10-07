"""特征 / label 加载与截面标准化。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
from tqdm import tqdm


def _day_str(x) -> str:
    return str(x).replace("-", "")[:8]


def k_made_normalize(y: pd.Series, k: float = 5.0) -> pd.Series:
    y_df = y.copy()
    md = y_df.median()
    mad = (y_df - md).abs().median()
    made = 1.483 * mad
    if made == 0 or np.isnan(made):
        return y_df
    lo, hi = md - k * made, md + k * made
    return y_df.clip(lower=lo, upper=hi)


def normalize_label_series(y: pd.Series, k: float = 5.0) -> pd.Series:
    """标签截面：MAD 截断后再 zscore（与特征同一套 k）。空方差 → 0。"""
    out = y.replace([np.inf, -np.inf], np.nan).astype(float)
    out = k_made_normalize(out, k=k)
    y_std = out.std()
    if y_std == 0 or np.isnan(y_std):
        return out * 0.0
    return (out - out.mean()) / y_std


def normalize_cross_section(fea: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """截面 MAD 截断 + zscore，inf/nan → 0。"""
    out = fea.replace([np.inf, -np.inf], np.nan).copy()
    out = out.apply(lambda s: k_made_normalize(s, k=k))
    mu = out.mean()
    std = out.std().replace(0, np.nan)
    out = (out - mu) / std
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


class FeatureStore:
    """
    Pure feature loading and per-day cross-sectional normalization.
    features: (date, code, F*); no label dependency.
    """

    def __init__(
        self,
        features_path: Path,
        cache_dir: Path,
        made_k: float = 5.0,
        rebuild_cache: bool = False,
    ):
        self.features_path = Path(features_path)
        self.cache_dir = Path(cache_dir)
        self.made_k = made_k
        self.rebuild_cache = rebuild_cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.f_ids: List[str] = []
        self._raw: Dict[str, pd.DataFrame] = {}
        self.dates: List[str] = []
        self.codes: List[str] = []

        self._load_features()

    @property
    def input_dim(self) -> int:
        return len(self.f_ids)

    def _load_features(self) -> None:
        print(f"[data] load features: {self.features_path}")
        with pa.memory_map(str(self.features_path), "r") as src:
            reader = pa.ipc.open_file(src)
            batches = []
            for i in range(reader.num_record_batches):
                batches.append(reader.get_batch(i))
        table = pa.Table.from_batches(batches)
        df = table.to_pandas()
        df["date"] = df["date"].map(_day_str)
        df["code"] = df["code"].astype(str)
        if df.duplicated(["date", "code"]).any():
            raise ValueError("duplicate feature (date, code) keys")

        self.f_ids = sorted(
            [c for c in df.columns if c not in ("date", "code") and str(c).startswith("F")],
            key=lambda x: int("".join(ch for ch in x if ch.isdigit()) or "0"),
        )
        if not self.f_ids:
            raise RuntimeError("no F* columns in features")

        self.dates = sorted(df["date"].unique().tolist())
        self.codes = sorted(df["code"].unique().tolist())

        for date, g in tqdm(df.groupby("date", sort=True), desc="index_features"):
            self._raw[date] = g.set_index("code")[self.f_ids].astype(np.float64)

        if not self.dates:
            raise ValueError("features contain no dates")
        print(f"[data] days={len(self.dates)} stocks={len(self.codes)} factors={self.input_dim}")

    def _cache_path(self, date: str) -> Path:
        return self.cache_dir / f"{date}.pkl"

    def get_normalized_fea(self, date: str, codes: Sequence[str]) -> pd.DataFrame:
        path = self._cache_path(date)
        if path.exists() and not self.rebuild_cache:
            fea = pd.read_pickle(path)
            return fea.reindex(codes).fillna(0.0)

        if date not in self._raw:
            raise KeyError(f"features missing date {date}")
        # 对全日截面标准化后缓存，再按 codes 对齐（避免重复 MAD/zscore）
        fea_full = normalize_cross_section(self._raw[date], k=self.made_k)
        fea_full.to_pickle(path)
        return fea_full.reindex(codes).fillna(0.0)

    def prefetch_normalized(self, dates: Sequence[str]) -> None:
        """批量预热标准化缓存。"""
        todo = [
            d
            for d in dates
            if d in self._raw and (self.rebuild_cache or not self._cache_path(d).exists())
        ]
        for d in tqdm(todo, desc="prefetch_norm"):
            fea_full = normalize_cross_section(self._raw[d], k=self.made_k)
            fea_full.to_pickle(self._cache_path(d))

    def feature_dates(self, dates: Sequence[str]) -> List[str]:
        return sorted(set(dates) & set(self.dates))

    def prediction_codes(self, date: str) -> List[str]:
        if date not in self._raw:
            return []
        return self._raw[date].index.astype(str).tolist()

    def get_x(self, date: str) -> Tuple[np.ndarray, List[str]]:
        """All codes present in today's feature table; no label or future-date access."""
        codes = self.prediction_codes(date)
        if not codes:
            raise KeyError(f"no features on {date}")
        # Score current inputs directly. Legacy training caches have no content
        # fingerprints yet (step 3); they must not affect feature-only scoring.
        fea = normalize_cross_section(self._raw[date], k=self.made_k).reindex(codes)
        return fea.values[np.newaxis, ...], codes

    def feature_coverage(self, date: str) -> dict:
        raw = self._raw[date].replace([np.inf, -np.inf], np.nan)
        return {"date": date, "n_features": len(raw),
                "n_all_features_missing": int(raw.isna().all(axis=1).sum())}


class FeatureLabelStore(FeatureStore):
    """Training store; inference can instead construct FeatureStore without labels."""

    def __init__(self, features_path: Path, label_path: Path, cache_dir: Path,
                 made_k: float = 5.0, rebuild_cache: bool = False):
        super().__init__(features_path, cache_dir, made_k, rebuild_cache)
        self.label_path = Path(label_path)
        print(f"[data] load label: {self.label_path}")
        from .fea_io import read_fea

        lab = read_fea(self.label_path)
        need = {"date", "code", "y"}
        if missing := (need - set(lab.columns)):
            raise ValueError(f"label missing columns: {sorted(missing)}")
        lab = lab.copy()
        lab["date"] = lab["date"].map(_day_str)
        lab["code"] = lab["code"].astype(str)
        self.label_panel = lab.pivot(index="date", columns="code", values="y").sort_index()
        self.label_panel.index = self.label_panel.index.map(_day_str)

    def valid_codes(self, date: str) -> List[str]:
        """当日有 label 的股票（深市 universe 已在 fea 中）。"""
        if date not in self.label_panel.index:
            return []
        row = self.label_panel.loc[date].replace([np.inf, -np.inf], np.nan).dropna()
        if date not in self._raw:
            return []
        row = row.reindex(self._raw[date].index).dropna()
        return row.index.astype(str).tolist()

    def get_xy(
        self, date: str
    ) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
        """
        Returns
        -------
        x : (1, N, F) 兼容原 squeeze 逻辑；训练 multi-day 用 get_xy_multi
        y_norm（MAD+zscore）, codes, y_raw（未截断，验证 IC 用）
        """
        codes = self.valid_codes(date)
        if not codes:
            raise KeyError(f"no valid samples on {date}")
        fea = self.get_normalized_fea(date, codes)
        y = self.label_panel.loc[date].reindex(codes).astype(float)
        y_norm = normalize_label_series(y, k=self.made_k)
        x = fea.values[np.newaxis, ...]  # (1, N, F)
        return x, y_norm.values, codes, y.values

    def get_xy_multi(
        self, dates: Sequence[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ys_n, ys = [], [], []
        for date in dates:
            codes = self.valid_codes(date)
            if not codes:
                continue
            fea = self.get_normalized_fea(date, codes)
            y = self.label_panel.loc[date].reindex(codes).astype(float)
            y_norm = normalize_label_series(y, k=self.made_k)
            xs.append(fea.values)
            ys_n.append(y_norm.values)
            ys.append(y.values)
        if not xs:
            raise RuntimeError(f"no samples in dates={list(dates)[:3]}...")
        return np.vstack(xs), np.concatenate(ys_n), np.concatenate(ys)

    def get_xy_multi_grouped(
        self,
        dates: Sequence[str],
        relevance_bins: int = 31,
    ) -> Tuple[np.ndarray, np.ndarray, List[int], np.ndarray]:
        """
        按日截面拼样本，供 XGB rank 使用。

        分档前与 MLP 相同：截面 MAD 截断再 zscore（`made_k`）。极端收益并列，
        最高/最低档不再按「谁更疯」排序。验证 IC 仍用返回的原始 y。

        Returns
        -------
        x : (N, F)
        y_rel : (N,) int32，y_norm 日内分档 relevance（0..bins-1，越高越好）
        groups : 每个交易日的样本数
        y_raw : (N,) 原始 label
        """
        if relevance_bins < 2:
            raise ValueError(f"relevance_bins must be >= 2, got {relevance_bins}")
        xs, ys_rel, groups, ys_raw = [], [], [], []
        for date in dates:
            codes = self.valid_codes(date)
            if not codes:
                continue
            fea = self.get_normalized_fea(date, codes)
            y = self.label_panel.loc[date].reindex(codes).astype(float)
            y_norm = normalize_label_series(y, k=self.made_k)
            pct = y_norm.rank(method="average", pct=True)
            rel = np.floor(pct * relevance_bins).astype(np.int32)
            rel = np.clip(rel, 0, relevance_bins - 1)
            xs.append(fea.values)
            ys_rel.append(rel.values)
            ys_raw.append(y.values)
            groups.append(len(codes))
        if not xs:
            raise RuntimeError(f"no samples in dates={list(dates)[:3]}...")
        return (
            np.vstack(xs),
            np.concatenate(ys_rel),
            groups,
            np.concatenate(ys_raw),
        )

    def intersect_dates(self, dates: Sequence[str]) -> List[str]:
        lab_idx = set(self.label_panel.index.astype(str))
        fea_idx = set(self.dates)
        out = [d for d in dates if d in lab_idx and d in fea_idx]
        return sorted(out)
