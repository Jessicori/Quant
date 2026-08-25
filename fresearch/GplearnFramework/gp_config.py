"""GplearnFramework config — Quant fields path, no MinBase."""

from __future__ import annotations

import os
from argparse import ArgumentParser, Namespace
from pathlib import Path

QUANT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIELD_ROOT = QUANT_ROOT / "data" / "fields" / "bs5m_v2"
DEFAULT_LABEL_ROOT = QUANT_ROOT / "label" / "label_1.fea"
DEFAULT_FORMULA_ROOT = QUANT_ROOT / "factor_library" / "tmp"

# Mining window (aligned with project; override via CLI if needed)
MINING_START = "2021-01-01"
MINING_END = "2022-12-31"


def parse_args(argv=None) -> Namespace:
    parser = ArgumentParser(description="GplearnFramework factor mining on Quant fields")
    # sampling / train window
    parser.add_argument("--start_date", default="20210104")
    parser.add_argument("--end_date", default="20221231")
    # kept for CLI compat with original; unused on daily fea
    parser.add_argument("--start_time", default=93000, type=int)
    parser.add_argument("--end_time", default=100000, type=int)
    parser.add_argument("--large_sample_num", default=60, type=int)
    parser.add_argument("--small_sample_num", default=20, type=int)
    parser.add_argument("--stock_sample_num", default=None)
    parser.add_argument("--freq", default="60s")
    parser.add_argument("--factor_input_ratio", default=1.0, type=float)
    # CUDA tensors: keep 0 unless you know workers are safe
    parser.add_argument("--num_workers", default=0, type=int)

    # thresholds / score (original)
    parser.add_argument("--ic_thres", default=0.03, type=float)
    parser.add_argument("--rank_ic_thres", default=0.03, type=float)
    # Kept for CLI compatibility; GP screening and fitness no longer use hedgeret.
    parser.add_argument("--ls_thres", default=0.003, type=float)
    parser.add_argument("--ls_weight", default=10, type=float)
    parser.add_argument("--score_thres", default=0.05, type=float)
    parser.add_argument("--decorr", default=False)
    parser.add_argument("--corr_thres1", default=0.6, type=float)
    parser.add_argument("--corr_thres2", default=0.7, type=float)
    parser.add_argument("--nan_sum", default=5, type=int)
    parser.add_argument("--parsimony_coef", default=0.0001, type=float)

    # GP hyperparams (production defaults; smoke overrides via launcher)
    parser.add_argument("--gens", default=32, type=int)
    parser.add_argument("--populations", default=128, type=int)
    parser.add_argument("--delay_list", default=[1, 3, 5, 15])
    parser.add_argument("--quan_list", default=[0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95])
    parser.add_argument("--exp_list", default=[-3, -2, -1, -0.5, 0.5, 2, 3])
    parser.add_argument("--min_depth", default=2, type=int)
    parser.add_argument("--max_depth", default=16, type=int)
    parser.add_argument("--p_crossover", default=0.8, type=float)
    parser.add_argument("--tournament_size", default=20, type=int)
    parser.add_argument("--p_mutation", default=0.2, type=float)
    parser.add_argument("--max_factors", default=100, type=int)
    parser.add_argument("--init_method", default="half and half")
    parser.add_argument("--init_depth", default=[2, 4])

    parser.add_argument("--label", type=str, default="1d")
    parser.add_argument("--group_num", default=50, type=int)

    # Quant I/O
    parser.add_argument("--field_root", type=str, default=str(DEFAULT_FIELD_ROOT))
    parser.add_argument("--label_root", type=str, default=str(DEFAULT_LABEL_ROOT))
    parser.add_argument(
        "--formula_root",
        type=str,
        default=str(DEFAULT_FORMULA_ROOT),
        help="temporary factor-library output root (legacy option name)",
    )
    parser.add_argument("--max_backtrack_days", type=int, default=60)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--progress_file", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")

    return parser.parse_args(argv)


def get_file_name(args: Namespace) -> str:
    return "-".join(
        filter(
            None,
            [
                f"start{args.start_date}",
                f"end{args.end_date}",
                f"ic{args.ic_thres}",
                f"rankic{args.rank_ic_thres}",
                f"ls{args.ls_thres}",
                f"gens{args.gens}",
                f"pop{args.populations}",
                f"maxfac{args.max_factors}",
                f"decorr{args.decorr}",
                f"label{args.label}",
            ],
        )
    ).replace(" ", "")


class GpConfig:
    """Lazy-ish config holder; call ``GpConfig.setup(args)`` after parse."""

    args: Namespace = None  # type: ignore
    framework_root = Path(__file__).resolve().parent
    gp_result_path: Path = framework_root / "gp_result"
    summary_path: Path = gp_result_path

    @classmethod
    def setup(cls, args: Namespace | None = None) -> Namespace:
        cls.args = args if args is not None else parse_args([])
        if cls.args.smoke:
            cls.args.gens = min(cls.args.gens, 1)
            cls.args.populations = min(cls.args.populations, 8)
        cls.summary_path = cls.gp_result_path / f"LeaderBoard_{get_file_name(cls.args)}"
        os.makedirs(cls.summary_path, exist_ok=True)
        return cls.args
