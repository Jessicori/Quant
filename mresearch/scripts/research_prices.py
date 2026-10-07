"""Adjusted-return prices and execution state for the research account."""
from __future__ import annotations

import pandas as pd

from .execution import ExecutionPriceStore


class ResearchPriceStore(ExecutionPriceStore):
    """Use strict shared snapshots; do not rewrite labels or use legacy caches."""

    def get_prices(self, date: str) -> pd.Series:
        return self.get_snapshot(date)["adjusted_price"]
