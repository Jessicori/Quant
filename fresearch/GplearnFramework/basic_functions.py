"""Shared helpers for GplearnFramework (fea I/O, length, datasets)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, List, Optional, Type

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from gp_config import GpConfig


class TempData:
    """Global scratch (kept for original loop compatibility)."""

    factor_values_hist: dict = {}


def calc_formula_length(fac_exp: str) -> int:
    """Rough length: count operator/feature tokens (same spirit as original)."""
    tokens = [t for t in re.split(r"[(),\s]+", str(fac_exp)) if t]
    return len(tokens)


def load_feature_names(field_root: Path) -> List[str]:
    meta = field_root / "meta" / "feature_list.json"
    if not meta.exists():
        raise FileNotFoundError(f"missing {meta}")
    names = json.loads(meta.read_text(encoding="utf-8"))["feature_names"]
    if not names:
        raise ValueError(f"empty feature_names in {meta}")
    return list(names)


def get_factor_names(field_root: Optional[Path] = None) -> List[str]:
    root = Path(field_root) if field_root else Path(GpConfig.args.field_root)
    return load_feature_names(root)


class PopDataset(Dataset):
    """Evaluate a population; returns (index, (indicators, style_dummy))."""

    def __init__(self, pop, evaluate_fn) -> None:
        self.pop = pop
        self.evaluate_fn = evaluate_fn

    def __len__(self) -> int:
        return len(self.pop)

    def __getitem__(self, idx: int):
        fit = self.evaluate_fn(self.pop[idx])
        return idx, fit


def write_progress(path: Optional[str], payload: dict) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
