"""CLI seed defaults to 42 and controls NN init plus checkpoint identity."""
import sys
from pathlib import Path

import pytest
import torch
import torch.utils.data as Data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mresearch"))
from scripts.config import build_config
from scripts.model import build_model
from scripts.pipeline import _model_ckpt_name
import run


def _weights(seed: int):
    generator = torch.Generator().manual_seed(seed)
    net = build_model(
        "resnet", 8, resnet_stem=4, resnet_dims=(4,), resnet_dropout=0.0, generator=generator,
    )
    return [p.detach().clone() for p in net.parameters()]


def test_cli_omitted_seed_is_42(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--arch", "resnet"])
    args = run.parse_args()
    cfg = build_config(arch=args.arch, seed=args.seed)
    assert args.seed == 42
    assert cfg.seed == 42


def test_cli_seed_overrides_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--seed", "7"])
    cfg = build_config(seed=run.parse_args().seed)
    assert cfg.seed == 7


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError, match="seed"):
        build_config(seed=-1)


def test_same_seed_rebuilds_the_same_initial_weights():
    first = _weights(42)
    second = _weights(42)
    other = _weights(7)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert any(not torch.equal(a, b) for a, b in zip(first, other))


def test_shuffle_order_follows_the_seed():
    dates = [f"d{i:02d}" for i in range(12)]

    def order(seed: int):
        generator = torch.Generator().manual_seed(seed)
        loader = Data.DataLoader(dates, batch_size=1, shuffle=True, generator=generator)
        return [batch if isinstance(batch, str) else batch[0] for batch in loader]

    assert order(42) == order(42)
    assert order(42) != order(7)


def test_checkpoint_name_records_seed_without_dropping_date_policy():
    assert _model_ckpt_name("20240102", "20240329", 0, seed=42) == (
        "mdl_para_20240102_20240329_0_seed42.pkl"
    )
    assert _model_ckpt_name(
        "20240102", "20240329", 1, policy="label2_drop_unmatured_tail_v1", seed=7,
    ) == "mdl_para_20240102_20240329_1_label2_drop_unmatured_tail_v1_seed7.pkl"
