"""交易日历与季度切分。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence


def load_trade_days(calendar_path: Path, start: str = "20210101") -> List[str]:
    """返回 YYYYMMDD 交易日列表。"""
    with open(calendar_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    dates = [_day_str(x) for x in meta["dates"]]
    return [d for d in dates if d >= start]


def _day_str(x) -> str:
    return str(x).replace("-", "")[:8]


def get_season_dates(season_str: str, date_list: Sequence[str]) -> List[str]:
    """季度内交易日，如 2024Q1 → 1–3 月。"""
    year, q = season_str.split("Q")
    q = int(q)
    m0, m1 = q * 3 - 2, q * 3
    out = [
        d
        for d in date_list
        if d[:4] == year and m0 <= int(d[4:6]) <= m1
    ]
    if not out:
        raise ValueError(f"no trade days for season {season_str}")
    return out


def get_train_dates(
    test_season: str,
    season_list: Sequence[str],
    date_list: Sequence[str],
    lookback: int = 8,
) -> List[str]:
    """测试季前 lookback 个季度起，至测试季前一交易日。"""
    idx = list(season_list).index(test_season)
    if idx < lookback:
        raise ValueError(f"{test_season} needs {lookback} prior seasons in season_list")
    start = get_season_dates(season_list[idx - lookback], date_list)[0]
    test_start = get_season_dates(test_season, date_list)[0]
    end = [d for d in date_list if d < test_start][-1]
    return [d for d in date_list if start <= d <= end]


def get_valid_fold_seasons(
    test_season: str,
    season_list: Sequence[str],
    lookback: int = 8,
    n_folds: int = 4,
) -> List[List[str]]:
    """将测试季前 lookback 季均分为 n_folds 折，每折 2 季。"""
    idx = list(season_list).index(test_season)
    prior = list(season_list)[idx - lookback : idx]
    if len(prior) != lookback:
        raise ValueError(f"expected {lookback} prior seasons, got {prior}")
    fold_size = lookback // n_folds
    return [prior[i * fold_size : (i + 1) * fold_size] for i in range(n_folds)]
