#!/usr/bin/env python3
"""GplearnFramework entry — mine factors into factor_library/tmp candidates."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import torch

# Package roots
GP_ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = GP_ROOT.parent / "alphagen"
QUANT_ROOT = GP_ROOT.parents[1]

sys.path.insert(0, str(GP_ROOT))
sys.path.insert(0, str(ALPHAGEN_ROOT))
sys.path.insert(0, str(QUANT_ROOT))

from alphagen_qlib.fea_calculator import FeaStockDataCalculator  # noqa: E402
from alphagen_qlib.fea_data import FeaStockData, load_label_tensor  # noqa: E402
from alphagen_qlib.field_features import build_feature_enum, load_feature_names  # noqa: E402

from basic_functions import write_progress  # noqa: E402
from gp_config import GpConfig, parse_args  # noqa: E402
from gp_functions import func_map_dict, function_set  # noqa: E402
from program_second import GPLearn  # noqa: E402
from calc_method import fit_evaluation  # noqa: E402
from factor_library.gp_output import (  # noqa: E402
    infer_availability,
    infer_field_batch,
    write_gp_candidates,
)


def run_seed(args) -> Path:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    field_root = Path(args.field_root)
    label_root = Path(args.label_root)
    candidate_root = Path(args.formula_root)

    start = args.start_date
    end = args.end_date
    # normalize YYYYMMDD → YYYY-MM-DD for FeaStockData
    if len(start) == 8 and start.isdigit():
        start = f"{start[:4]}-{start[4:6]}-{start[6:]}"
    if len(end) == 8 and end.isdigit():
        end = f"{end[:4]}-{end[4:6]}-{end[6:]}"

    feature_names = load_feature_names(field_root / "meta" / "feature_list.json")
    feature_enum = build_feature_enum(feature_names)
    field_batch = infer_field_batch(field_root)
    availability = infer_availability(field_root)

    write_progress(
        args.progress_file,
        {
            "status": "loading",
            "seed": args.seed,
            "gen": 0,
            "total_gens": args.gens,
            "pool_size": 0,
            "best_ic": 0.0,
            "eval_cnt": 0,
        },
    )

    print(f"[GP] field_root={field_root}")
    print(f"[GP] label_root={label_root}")
    print(f"[GP] window={start} ~ {end}")
    print(f"[GP] features={len(feature_names)} device={device}")

    data = FeaStockData(
        field_root=field_root,
        start_time=start,
        end_time=end,
        feature_names=feature_names,
        max_backtrack_days=args.max_backtrack_days,
        max_future_days=0,
        device=device,
    )
    target = load_label_tensor(
        label_root=label_root,
        dates=data._dates,
        stock_ids=data.stock_ids,
        max_backtrack_days=data.max_backtrack_days,
        max_future_days=data.max_future_days,
        device=device,
    )
    calc = FeaStockDataCalculator(data, target=target)

    context = {
        "calc": calc,
        "feature_enum": feature_enum,
        "progress_file": args.progress_file,
    }

    write_progress(
        args.progress_file,
        {
            "status": "running",
            "seed": args.seed,
            "gen": 0,
            "total_gens": args.gens,
            "pool_size": 0,
            "best_ic": 0.0,
            "eval_cnt": 0,
            "output_dir": str(candidate_root),
        },
    )

    candidate_dirs: list[Path] = []
    seen_candidate_expressions: set[str] = set()
    candidate_write_errors: list[dict[str, str]] = []

    def on_pass(record: Dict[str, Any]) -> None:
        expression_key = str(record["expr"]).replace(" ", "")
        if expression_key in seen_candidate_expressions:
            return
        seen_candidate_expressions.add(expression_key)
        try:
            candidate_dirs.extend(
                write_gp_candidates(
                    [record],
                    output_root=candidate_root,
                    field_root=field_root,
                    label_root=label_root,
                    project_root=QUANT_ROOT,
                    availability=availability,
                    field_batch=field_batch,
                )
            )
        except Exception as exc:
            error = {
                "expression": str(record["expr"]),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            candidate_write_errors.append(error)
            print(
                f"[candidate-write-error] {error['error_type']}: {error['error']}; "
                f"skipping expr={error['expression']}",
                file=sys.stderr,
            )

    deap_gp = GPLearn(
        args,
        function_set=function_set,
        func_map_dict=func_map_dict,
        random_state=args.seed,
        feature_names=feature_names,
        on_pass=on_pass,
    )
    deap_gp.fit(fit_evaluation, context)

    print(f"[GP] wrote {len(candidate_dirs)} candidates under {candidate_root}")

    write_progress(
        args.progress_file,
        {
            "status": "done",
            "seed": args.seed,
            "gen": args.gens,
            "total_gens": args.gens,
            "pool_size": len(candidate_dirs),
            "n_candidates": len(candidate_dirs),
            "best_ic": float(deap_gp.best_ic) if deap_gp.best_ic is not None else 0.0,
            "eval_cnt": int(args.populations) * (int(args.gens) + 1),
            "output_dir": str(candidate_root),
            "candidate_dirs": [str(path) for path in candidate_dirs],
            "candidate_write_errors": candidate_write_errors,
            "n_candidate_write_errors": len(candidate_write_errors),
        },
    )
    return candidate_root


def main(argv=None) -> int:
    args = parse_args(argv)
    GpConfig.setup(args)
    # Enforce project mining window unless user overrode explicitly to other values;
    # defaults in parse_args already 20210104–20221231.
    try:
        run_seed(args)
    except Exception as e:
        write_progress(
            args.progress_file,
            {"status": "error", "seed": args.seed, "error": str(e)},
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
