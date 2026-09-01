import math

import torch

from alphagen.data.expression import (
    _rolling_mean_skip_nan,
    _rolling_std_skip_nan,
    _rolling_sum_skip_nan,
    _rolling_var_skip_nan,
)


def _apply(fn, window: list[float]) -> torch.Tensor:
    tensor = torch.tensor([[window]], dtype=torch.float32)
    return fn(tensor)[0, 0]


def _mean(window: list[float]) -> torch.Tensor:
    return _apply(_rolling_mean_skip_nan, window)


def _sum(window: list[float]) -> torch.Tensor:
    return _apply(_rolling_sum_skip_nan, window)


def _std(window: list[float]) -> torch.Tensor:
    return _apply(_rolling_std_skip_nan, window)


def _var(window: list[float]) -> torch.Tensor:
    return _apply(_rolling_var_skip_nan, window)


def test_full_window_matches_ordinary_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert torch.isclose(_mean(values), torch.tensor(3.0))


def test_one_nan_in_15_divides_by_14():
    values = [float(i) for i in range(1, 16)]
    values[3] = float("nan")
    expected = (sum(range(1, 16)) - 4) / 14
    assert torch.isclose(_mean(values), torch.tensor(expected))


def test_allows_ceil_half_nans():
    result = _mean([1.0, float("nan"), float("nan"), 5.0, float("nan")])
    assert torch.isclose(result, torch.tensor(3.0))


def test_more_than_ceil_half_nans_is_nan():
    assert math.isnan(float(_mean([1.0, float("nan"), float("nan"), float("nan"), float("nan")])))


def test_even_window_half_nans_allowed():
    values = [1.0] * 5 + [float("nan")] * 5
    assert torch.isclose(_mean(values), torch.tensor(1.0))
    values = [1.0] * 4 + [float("nan")] * 6
    assert math.isnan(float(_mean(values)))


def test_all_nan_is_nan():
    assert math.isnan(float(_mean([float("nan")] * 5)))


def test_sum_skips_nan_and_does_not_fill_zero():
    values = [float(i) for i in range(1, 16)]
    values[3] = float("nan")
    assert torch.isclose(_sum(values), torch.tensor(float(sum(range(1, 16)) - 4)))


def test_sum_too_many_nans_is_nan():
    assert math.isnan(float(_sum([1.0, float("nan"), float("nan"), float("nan"), float("nan")])))


def test_std_matches_unbiased_std_of_finite_days():
    finite = torch.tensor([1.0, 2.0, 4.0, 5.0])
    result = _std([1.0, 2.0, float("nan"), 4.0, 5.0])
    assert torch.isclose(result, finite.std(unbiased=True), atol=1e-6)


def test_std_one_valid_day_is_nan():
    # n=3, ceil(3/2)=2 NaNs allowed, but k=1 cannot form sample std
    assert math.isnan(float(_std([1.0, float("nan"), float("nan")])))


def test_var_is_std_squared():
    window = [1.0, 2.0, float("nan"), 4.0, 5.0]
    assert torch.isclose(_var(window), _std(window) ** 2, atol=1e-6)


def test_full_window_matches_ordinary_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert torch.isclose(_mean(values), torch.tensor(3.0))


def test_one_nan_in_15_divides_by_14():
    values = [float(i) for i in range(1, 16)]
    values[3] = float("nan")
    expected = (sum(range(1, 16)) - 4) / 14
    assert torch.isclose(_mean(values), torch.tensor(expected))


def test_allows_ceil_half_nans():
    # n=5, ceil(5/2)=3; 3 NaNs still yield mean of the 2 valid days
    result = _mean([1.0, float("nan"), float("nan"), 5.0, float("nan")])
    assert torch.isclose(result, torch.tensor(3.0))


def test_more_than_ceil_half_nans_is_nan():
    # n=5, 4 NaNs > 3
    assert math.isnan(float(_mean([1.0, float("nan"), float("nan"), float("nan"), float("nan")])))


def test_even_window_half_nans_allowed():
    # n=10, ceil(10/2)=5
    values = [1.0] * 5 + [float("nan")] * 5
    assert torch.isclose(_mean(values), torch.tensor(1.0))
    values = [1.0] * 4 + [float("nan")] * 6
    assert math.isnan(float(_mean(values)))


def test_all_nan_is_nan():
    assert math.isnan(float(_mean([float("nan")] * 5)))
