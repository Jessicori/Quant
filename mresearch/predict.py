"""Score explicit checkpoints without loading labels or invoking training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.calendar_utils import load_trade_days
from scripts.config import Config
from scripts.data import FeatureStore
from scripts.fea_io import read_fea
from scripts.inference import evaluate_predictions, predict_dates


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="new directory, refusing overwrite")
    p.add_argument("--start", required=True, help="YYYYMMDD")
    p.add_argument("--end", required=True, help="YYYYMMDD")
    p.add_argument("--calendar", type=Path, default=Config().calendar_path)
    p.add_argument("--arch", choices=["mlp", "resnet", "xgb"], required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mlp-hidden", default="256,128,64")
    p.add_argument("--resnet-stem", type=int, default=256)
    p.add_argument("--resnet-dims", default="128,64")
    p.add_argument("--made-k", type=float, default=5.0)
    p.add_argument("--evaluation-label", type=Path, help="optional post-score evaluation only")
    args = p.parse_args()
    if args.out_dir.exists():
        p.error("out-dir exists; choose an isolated new directory")
    if args.start > args.end:
        p.error("start must not exceed end")
    cfg = Config(arch=args.arch, cuda_device=args.device, made_k=args.made_k,
                 mlp_hidden=[int(x) for x in args.mlp_hidden.split(",")],
                 resnet_stem=args.resnet_stem,
                 resnet_dims=[int(x) for x in args.resnet_dims.split(",")])
    dates = [d for d in load_trade_days(args.calendar) if args.start <= d <= args.end]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    store = FeatureStore(args.features, args.out_dir / "cache", made_k=cfg.made_k)
    scores, coverage = predict_dates(store, cfg, dates, args.checkpoints)
    if scores.empty:
        raise ValueError("no feature dates in the requested calendar interval")
    scores.to_pickle(args.out_dir / "scores.pkl")
    coverage.to_csv(args.out_dir / "coverage.csv", index=False)
    (args.out_dir / "inference.json").write_text(json.dumps({
        **scores.attrs, "features": str(args.features.resolve()), "calendar": str(args.calendar.resolve()),
        "start": args.start, "end": args.end, "arch": cfg.arch, "made_k": cfg.made_k,
        "mlp_hidden": cfg.mlp_hidden, "resnet_stem": cfg.resnet_stem, "resnet_dims": cfg.resnet_dims,
    }, indent=2))
    if args.evaluation_label:
        evaluate_predictions(scores, read_fea(args.evaluation_label)).to_csv(
            args.out_dir / "evaluation.csv", index=False)
    print(f"saved {len(scores)} prediction dates to {args.out_dir}")


if __name__ == "__main__":
    main()
