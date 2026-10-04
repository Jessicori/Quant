"""Operators and registration checks for the temporary price-volume factors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alphagen.data.gp_operators import (
    CorrSkip,
    NanMean,
    ProdExUp,
    SumLowAmp,
    TsExpTurnWmean,
    Utd,
    _vol_flip,
    cgo_window,
    ivol_window,
    make_gp_parser,
    str_window,
    team_coin_window,
)
from alphagen_qlib.field_features import build_feature_enum
from factor_library.pv_fields import (
    announcement_returns,
    asof_float_shares,
    limit_halt_mask,
    limit_up_values,
    minute_turnover_std,
)
from factor_library.registry import expression_hash
from factor_library.validate_candidate import (
    _parse_formula,
    evaluate_factor_values,
    formula_lookback_days,
)

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "factor_library" / "tmp"

FORMULAS = {
    "001": "Ref(ProdExUp(ret_1d, up_limit, 240), 20)",
    "002": "TeamCoin(open, close, turn_x, 21)",
    "003": "Str(ret_1d, 21)",
    "004": "Max(ret_1d, 21)",
    "005": "Cgo(vwap, close, turn_x, 100)",
    "006": "Ivol(ret_1d, f_mkt_cap, f_bp, 21)",
    "007": "Utd(turnvol_5m, 21)",
    "008": "Std(turn_x, 126)",
    "009": "Sum((close-open)/open, 21)",
    "010": "Std(high/low-1, 126)",
}
LOOKBACK = {
    "001": 240,
    "002": 23,
    "003": 21,
    "004": 21,
    "005": 101,
    "006": 21,
    "007": 21,
    "008": 126,
    "009": 21,
    "010": 126,
}
DECLARED_BACKTRACK = {**LOOKBACK, "001": 260}
DIRECTION = {"001": 1, **{key: -1 for key in FORMULAS if key != "001"}}


def _apply(operator, *args):
    return operator._apply(operator.__new__(operator), *args)


def test_nan_mean_keeps_sparse_windows() -> None:
    operand = torch.tensor([[[1.0, float("nan"), float("nan"), float("nan")]]])
    out = _apply(NanMean, operand)
    assert float(out) == 1.0


def test_exp_turn_weighted_mean_is_an_average() -> None:
    ret = torch.full((1, 1, 21), 0.02)
    turn = torch.ones(1, 1, 21)
    out = _apply(TsExpTurnWmean, ret, turn)
    assert torch.isclose(out, torch.tensor([[0.02]])).all()


def test_exp_turn_weighted_mean_skips_missing_turnover() -> None:
    ret = torch.tensor([[[0.10, 0.00]]])
    turn = torch.tensor([[[1.0, float("nan")]]])
    out = _apply(TsExpTurnWmean, ret, turn)
    assert torch.isclose(out, torch.tensor([[0.10]])).all()


def test_corr_skip_drops_missing_pairs() -> None:
    left = torch.tensor([[[1.0, 2.0, 3.0, float("nan"), 5.0, 6.0]]])
    right = torch.tensor([[[1.0, 2.0, 3.0, 9.0, 5.0, 6.0]]])
    out = _apply(CorrSkip, left, right)
    assert torch.isclose(out, torch.tensor([[1.0]])).all()


def test_sum_low_amp_sums_lower_half_of_valid_days() -> None:
    # 101 finite days and one empty day. Lowest amplitude is the last finite
    # day, so the low half is not the first 50 positions.
    n = 102
    amp = torch.arange(n, dtype=torch.float32).flip(0).view(1, 1, n)
    ret = torch.arange(n, dtype=torch.float32).view(1, 1, n)
    ret[..., -1] = float("nan")
    amp[..., -1] = float("nan")
    out = _apply(SumLowAmp, ret, amp)
    # Finite pairs are positions 0..100. Amplitude there is 101..1, so the
    # lowest 50 amplitudes are positions 51..100 (returns 51..100).
    assert torch.isclose(out, torch.tensor([[float(sum(range(51, 101)))]])).all()


def test_sum_low_amp_requires_more_than_100_valid_days() -> None:
    n = 160
    ret = torch.ones(1, 1, n)
    amp = torch.arange(n, dtype=torch.float32).view(1, 1, n)
    exactly = ret.clone()
    exactly_amp = amp.clone()
    exactly[..., 100:] = float("nan")
    exactly_amp[..., 100:] = float("nan")
    assert torch.isnan(_apply(SumLowAmp, exactly, exactly_amp)).all()

    above = ret.clone()
    above_amp = amp.clone()
    above[..., 101:] = float("nan")
    above_amp[..., 101:] = float("nan")
    out = _apply(SumLowAmp, above, above_amp)
    assert torch.isclose(out, torch.tensor([[50.0]])).all()


def test_limit_mask_uses_board_and_unadjusted_move() -> None:
    day0, day1 = "20200821", "20200824"
    codes = ["sz.000001", "sz.300001", "sz.000002"]
    frames = {
        day0: pd.DataFrame(
            {
                "close": [10.0, 10.0, 10.0],
                "high": [10.4, 10.4, 10.4],
                "low": [9.6, 9.6, 9.6],
                "volume": [100.0, 100.0, 100.0],
            },
            index=codes,
        ),
        day1: pd.DataFrame(
            {
                "close": [11.0, 11.0, 10.5],
                "high": [11.0, 11.0, 10.5],
                "low": [10.1, 10.1, 10.1],
                "volume": [100.0, 100.0, 100.0],
            },
            index=codes,
        ),
    }
    # Main board +10% is a limit. ChiNext on 2020-08-24 needs +20%, so +10%
    # stays tradable. A +5% close at the high is not a limit.
    assert limit_halt_mask(frames, codes)[day1].tolist() == [True, False, False]
    assert limit_up_values(frames, codes)[day1].tolist() == [1.0, 0.0, 0.0]

    frames[day1].loc["sz.300001", ["close", "high"]] = 12.0
    assert limit_halt_mask(frames, codes)[day1].tolist() == [True, True, False]

    frames[day1].loc["sz.000001", ["close", "low"]] = 9.0
    assert bool(limit_halt_mask(frames, codes)[day1][0]) is True


def test_float_share_asof_and_announcement_return(tmp_path: Path) -> None:
    equity = tmp_path / "equity_structure"
    equity.mkdir()
    pd.DataFrame(
        {
            "ANN_DATE": ["20200101", "20200301"],
            "CHANGE_DATE": ["20200101", "20200201"],
            "FLOAT_A_SHARE": [1.5, 2.0],
        }
    ).to_parquet(equity / "000001.SZ.parquet")
    days = ["20191231", "20200101", "20200215", "20200301"]
    shares = asof_float_shares(equity, ["sz.000001"], days)
    assert np.isnan(shares[0, 0])
    assert shares[1, 0] == 15000
    assert shares[2, 0] == 15000
    assert shares[3, 0] == 20000

    income = tmp_path / "fea" / "income"
    income.mkdir(parents=True)
    pd.DataFrame(
        {
            "STATEMENT_TYPE": ["1", "2"],
            "ACTUAL_ANN_DATE": ["20200103", "20200103"],
        }
    ).to_parquet(income / "000001.SZ.parquet")
    price_days = ["20200102", "20200103", "20200106", "20200107"]
    close = np.array([[10.0], [10.0], [12.0], [12.0]])
    out = announcement_returns(tmp_path, ["sz.000001"], price_days, close)
    assert np.isnan(out[0, 0])
    assert np.isnan(out[1, 0])
    assert np.isclose(out[2, 0], 0.2)
    assert np.isclose(out[3, 0], 0.2)


def test_prod_ex_up_drops_limit_up_days() -> None:
    returns = torch.tensor([[[0.1, 0.1, float("nan"), 0.1]]], dtype=torch.float64)
    flags = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]], dtype=torch.float64)
    out = _apply(ProdExUp, returns, flags)
    assert torch.isclose(out, torch.tensor([[0.21]], dtype=torch.float64)).all()
    flags[..., 3] = 1.0
    assert torch.isnan(_apply(ProdExUp, returns, flags)).all()


def test_team_coin_on_identical_stocks_is_the_mean_of_three_pieces() -> None:
    close_path = [10.0]
    for _ in range(4):
        close_path.append(close_path[-1] * 1.1)
    close = torch.tensor(close_path, dtype=torch.float64).view(1, 1, 5).expand(1, 2, 5).clone()
    opened = torch.full_like(close, float("nan"))
    opened[..., 1:] = close[..., :-1]
    turn = torch.full_like(close, 0.01)
    out = team_coin_window(opened, close, turn)
    expected = torch.full((1, 2), (0.1 + 0.1 + 0.0) / 3, dtype=torch.float64)
    assert torch.allclose(out, expected)


def test_vol_flip_negates_the_quieter_stock() -> None:
    series = torch.tensor(
        [[[0.01, 0.01, 0.01], [0.2, -0.2, 0.2]]],
        dtype=torch.float64,
    )
    out = _vol_flip(series)
    assert torch.allclose(out[0, 0], torch.tensor(-0.01, dtype=torch.float64))
    assert torch.allclose(out[0, 1], torch.tensor(0.2 / 3, dtype=torch.float64))


def test_str_covariance_uses_shared_ranks_for_ties() -> None:
    returns = torch.tensor(
        [[[0.10, 0.00, 0.05], [0.00, 0.00, 0.00], [-0.10, 0.00, -0.05]]],
        dtype=torch.float64,
    )
    raw = [0.7**0, 0.7**2, 0.7**1]
    scale = sum(raw)
    weights = [item / scale for item in raw]
    values = [0.10, 0.00, 0.05]
    mean_w = sum(weights) / 3
    mean_r = sum(values) / 3
    expected = sum((w - mean_w) * (r - mean_r) for w, r in zip(weights, values)) / 2
    out = str_window(returns)
    assert torch.isclose(out[0, 0], torch.tensor(expected, dtype=torch.float64), atol=1e-12)
    tied = torch.zeros(1, 3, 5, dtype=torch.float64)
    assert torch.allclose(str_window(tied), torch.zeros(1, 3, dtype=torch.float64))


def test_cgo_reference_price_decays_with_turnover() -> None:
    vwap = torch.tensor([[[51.0, 52.0, 49.0, 48.0, 1.0]]], dtype=torch.float64)
    turn = torch.tensor([[[0.01, 0.005, 0.08, 0.02, 0.5]]], dtype=torch.float64)
    close = torch.tensor([[[1.0, 1.0, 1.0, 50.0, 99.0]]], dtype=torch.float64)
    out = cgo_window(vwap, close, turn)
    turnover = torch.tensor([0.01, 0.005, 0.08, 0.02], dtype=torch.float64)
    price = torch.tensor([51.0, 52.0, 49.0, 48.0], dtype=torch.float64)
    retained = 1.0 - turnover
    survival = torch.ones(4, dtype=torch.float64)
    for index in range(2, -1, -1):
        survival[index] = survival[index + 1] * retained[index + 1]
    weight = turnover * survival
    reference = (weight * price).sum() / weight.sum()
    expected = (50.0 - reference) / reference
    assert torch.isclose(out, expected.view(1, 1), atol=1e-12)
    assert 48.0 < float(reference) < 52.0
    sparse = turn.clone()
    sparse[..., :3] = float("nan")
    assert torch.isnan(cgo_window(vwap, close, sparse)).all()


def test_ivol_is_zero_when_returns_match_and_empty_below_15_days() -> None:
    days = 21
    stocks = 4
    returns = torch.full((1, stocks, days), 0.01, dtype=torch.float64)
    cap = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64).view(1, stocks, 1).expand(1, stocks, days).clone()
    flat = ivol_window(returns, cap, cap)
    assert torch.allclose(flat, torch.zeros_like(flat), atol=1e-8)
    short = returns.clone()
    short[0, 0, 14:] = float("nan")
    sparse = ivol_window(short, cap, cap)
    assert torch.isnan(sparse[0, 0])
    assert torch.isfinite(sparse[0, 1])

    torch.manual_seed(1)
    wide = 8
    noisy = 0.01 + 0.01 * torch.randn(1, wide, days, dtype=torch.float64)
    noisy[0, 0] = 0.01 + 0.08 * torch.randn(days)
    wide_cap = torch.arange(1, wide + 1, dtype=torch.float64).view(1, wide, 1).expand(1, wide, days).clone()
    wide_book = torch.arange(wide, 0, -1, dtype=torch.float64).view(1, wide, 1).expand(1, wide, days).clone()
    result = ivol_window(noisy, wide_cap, wide_book)
    assert float(result[0, 0]) > float(result[0, 1:].max())


def test_utd_divides_std_by_mean_and_rejects_nonpositive_mean() -> None:
    operand = torch.tensor([[[1.0, 3.0]]], dtype=torch.float64)
    out = _apply(Utd, operand)
    assert torch.isclose(out, torch.tensor([[(2.0**0.5) / 2.0]], dtype=torch.float64)).all()
    zeros = torch.zeros(1, 1, 4, dtype=torch.float64)
    assert torch.isnan(_apply(Utd, zeros)).all()


def test_minute_turnover_std_uses_float_shares(tmp_path: Path) -> None:
    day = "20210104"
    minute = tmp_path / "5m" / "fea"
    minute.mkdir(parents=True)
    pd.DataFrame(
        {
            "symbol": ["SZSE.000001", "SZSE.000001", "SZSE.000002"],
            "volume": [10.0, 30.0, 5.0],
        }
    ).to_feather(minute / f"sz_daily_{day}.fea")
    shares = np.array([[10000.0, 10000.0]])
    out = minute_turnover_std(tmp_path, "daily", [day], ["sz.000001", "sz.000002"], shares)
    assert np.isclose(out[0, 0], (200.0**0.5) / 10000.0)
    assert np.isnan(out[0, 1])


def test_registered_formulas_parse_and_match_hash() -> None:
    features = build_feature_enum(
        [
            "open",
            "high",
            "low",
            "close",
            "vwap",
            "ret_1d",
            "turn_x",
            "up_limit",
            "turnvol_5m",
            "f_mkt_cap",
            "f_bp",
        ]
    )
    parser = make_gp_parser(feature_enum=features, ignore_case=True)
    names = {
        "001": "mom_ex_up_12m",
        "002": "team_coin",
        "003": "str_1m",
        "004": "max_ret_1m",
        "005": "cgo_100d",
        "006": "ivol_1m",
        "007": "utd_1m",
        "008": "turn_std_6m",
        "009": "intraday_rev_1m",
        "010": "amp_std_6m",
    }
    for directory, formula in FORMULAS.items():
        metadata = json.loads((TMP / directory / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["name"] == names[directory]
        assert metadata["formula"] == formula
        assert metadata["expression_hash"] == expression_hash(formula)
        assert metadata["source_candidate_id"] == f"TMP-20261003-{directory}"
        assert metadata["availability"] == "daily"
        assert metadata["raw_data"] == "1d"
        assert metadata["label_definition"]["name"] == "label_3"
        assert metadata["extra"]["broker_direction"] == DIRECTION[directory]
        assert metadata["validation_config"]["max_backtrack_days"] == DECLARED_BACKTRACK[directory]
        expected_batch = "financial/daily_v1" if directory == "006" else None
        assert metadata["field_batch"] == expected_batch
        _parse_formula(parser, formula)
        assert formula_lookback_days(formula) == LOOKBACK[directory]


def _sample_root(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw_data" / "1d" / "fea"
    factor_dir = tmp_path / "data" / "raw_data" / "adj_factor" / "fea"
    raw_dir.mkdir(parents=True)
    factor_dir.mkdir(parents=True)
    codes = [f"sz.{i:06d}" for i in range(1, 5)]
    for day_i, date in enumerate(pd.date_range("2021-01-04", "2021-02-26", freq="B")):
        raw = pd.DataFrame(
            {
                "symbol": [code.replace("sz.", "SZSE.") for code in codes],
                "high": np.full(len(codes), 11.0),
                "low": np.full(len(codes), 9.0),
                "close": np.full(len(codes), 10.0 + day_i),
                "amount": np.full(len(codes), 100.0),
                "volume": np.full(len(codes), 50.0),
            }
        )
        raw.to_feather(raw_dir / f"sz_daily_{date:%Y%m%d}.fea")
        pd.DataFrame(
            {
                "symbol": [code.replace("sz.", "SZSE.") for code in codes],
                "adj_factor_bwd_acc": np.ones(len(codes)),
            }
        ).to_feather(factor_dir / f"sz_daily_{date:%Y%m%d}.fea")


def test_missing_equity_still_evaluates(tmp_path: Path) -> None:
    _sample_root(tmp_path)
    metadata = {
        "formula": "NanMean(turn_x, 21)",
        "raw_data": "1d",
        "field_batch": None,
        "availability": "daily",
        "validation_config": {
            "validation_start": "2021-02-01",
            "validation_end": "2021-02-26",
        },
    }
    values = evaluate_factor_values(metadata, quant_root=tmp_path)
    assert len(values) > 0
    assert values["value"].isna().all()


def test_long_ref_loads_enough_history(tmp_path: Path) -> None:
    _sample_root(tmp_path)
    metadata = {
        "formula": "close/Ref(close,80)-1",
        "raw_data": "1d",
        "field_batch": None,
        "availability": "daily",
        "validation_config": {
            "validation_start": "2021-02-01",
            "validation_end": "2021-02-26",
        },
    }
    values = evaluate_factor_values(metadata, quant_root=tmp_path)
    assert len(values) > 0
