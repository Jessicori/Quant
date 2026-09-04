import math

import torch

from alphagen.data.expression import _rolling_max_skip_nan, _rolling_min_skip_nan


def _apply(fn, window: list[float]) -> torch.Tensor:
    tensor = torch.tensor([[window]], dtype=torch.float32)
    return fn(tensor)[0, 0]


def test_full_window_max_min():
    values = [1.0, 4.0, 2.0, 5.0, 3.0]
    assert torch.isclose(_apply(_rolling_max_skip_nan, values), torch.tensor(5.0))
    assert torch.isclose(_apply(_rolling_min_skip_nan, values), torch.tensor(1.0))


def test_skips_nan_even_when_majority_missing():
    values = [float("nan"), float("nan"), 2.0, float("nan"), float("nan")]
    assert torch.isclose(_apply(_rolling_max_skip_nan, values), torch.tensor(2.0))
    assert torch.isclose(_apply(_rolling_min_skip_nan, values), torch.tensor(2.0))


def test_all_nan_is_nan():
    values = [float("nan")] * 5
    assert math.isnan(float(_apply(_rolling_max_skip_nan, values)))
    assert math.isnan(float(_apply(_rolling_min_skip_nan, values)))
