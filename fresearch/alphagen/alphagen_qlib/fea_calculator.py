from typing import Optional

import torch
from torch import Tensor

from alphagen.data.calculator import TensorAlphaCalculator
from alphagen.data.expression import Expression
from alphagen.utils.pytorch_utils import normalize_by_day
from alphagen_qlib.fea_data import FeaStockData


class FeaStockDataCalculator(TensorAlphaCalculator):
    def __init__(
        self,
        data: FeaStockData,
        target: Optional[Tensor] = None,
        target_expr: Optional[Expression] = None,
    ):
        if target is not None:
            tgt = normalize_by_day(target)
        elif target_expr is not None:
            tgt = normalize_by_day(target_expr.evaluate(data))  # type: ignore[arg-type]
        else:
            tgt = None
        super().__init__(tgt)
        self.data = data

    def evaluate_alpha(self, expr: Expression) -> Tensor:
        return normalize_by_day(expr.evaluate(self.data))  # type: ignore[arg-type]

    @property
    def n_days(self) -> int:
        return self.data.n_days
