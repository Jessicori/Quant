"""Evaluate exported factor formulas: IC / ICIR / RankIC / RankICIR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import fire
import torch

from alphagen.data.expression import Feature, FeatureType, Ref
from alphagen.export.formulas import load_formulas
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.stock_data import StockData, initialize_qlib


def main(
    formulas_path: str,
    instruments: str = "csi300",
    start: str = "2019-01-02",
    end: str = "2020-06-30",
    device: str = "cuda:0",
    qlib_data: str = "~/.qlib/qlib_data/cn_data",
):
    initialize_qlib(qlib_data)
    exprs, weights, raw = load_formulas(formulas_path)
    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -20) / close - 1
    data = StockData(
        instrument=instruments,
        start_time=start,
        end_time=end,
        device=torch.device(device),
    )
    calc = QLibStockDataCalculator(data, target)

    rows = []
    for i, expr in enumerate(exprs):
        fid = raw["factors"][i]["id"] if "factors" in raw else f"ag{i+1:03d}"
        value = calc.evaluate_alpha(expr)
        ics = calc._calc_IC(value, calc.target)  # mean IC over days? check
        # Use daily series for ICIR
        from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr

        ic_series = batch_pearsonr(value, calc.target)
        ric_series = batch_spearmanr(value, calc.target)
        ic = float(ic_series.mean())
        ric = float(ric_series.mean())
        icir = float(ic / ic_series.std()) if float(ic_series.std()) > 1e-12 else float("nan")
        ricir = float(ric / ric_series.std()) if float(ric_series.std()) > 1e-12 else float("nan")
        rows.append(
            {
                "id": fid,
                "expr": str(expr),
                "weight": float(weights[i]),
                "IC": ic,
                "ICIR": icir,
                "RankIC": ric,
                "RankICIR": ricir,
            }
        )
        print(
            f"{fid}: IC={ic:.4f} ICIR={icir:.4f} RankIC={ric:.4f} RankICIR={ricir:.4f} | {expr}"
        )

    pool_ic, pool_icir, pool_ric, pool_ricir = calc.calc_pool_all_ret_with_ir(exprs, weights)
    print(
        f"\nENSEMBLE(linear weights): IC={pool_ic:.4f} ICIR={pool_icir:.4f} "
        f"RankIC={pool_ric:.4f} RankICIR={pool_ricir:.4f}"
    )

    out = Path(formulas_path).with_name(
        Path(formulas_path).stem + f"_metrics_{start}_{end}.json"
    )
    payload = {
        "formulas_path": str(formulas_path),
        "eval_range": [start, end],
        "instruments": instruments,
        "factors": rows,
        "ensemble": {
            "IC": pool_ic,
            "ICIR": pool_icir,
            "RankIC": pool_ric,
            "RankICIR": pool_ricir,
        },
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nWrote {out}")
    return payload


if __name__ == "__main__":
    fire.Fire(main)
