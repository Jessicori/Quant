"""Export AlphaGen pool as factor combination formulas (no downstream model)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union  # Sequence used by save_gp_formulas

from alphagen.data.expression import Expression
from alphagen.data.parser import ExpressionParser
from alphagen.models.alpha_pool import AlphaPoolBase
from alphagen.models.linear_alpha_pool import LinearAlphaPool


def _factor_id(i: int) -> str:
    return f"ag{i + 1:03d}"


def combination_formula_str(
    exprs: Sequence[str],
    weights: Sequence[float],
    *,
    use_ids: bool = True,
) -> str:
    """Build a readable linear combination string (mining-time weights only)."""
    terms = []
    for i, (expr, w) in enumerate(zip(exprs, weights)):
        w = float(w)
        if abs(w) < 1e-12:
            continue
        name = _factor_id(i) if use_ids else f"({expr})"
        sign = "+" if w >= 0 else "-"
        terms.append(f"{sign} ({abs(w):.6f})*{name}")
    if not terms:
        return "0"
    s = " ".join(terms)
    return s[2:] if s.startswith("+ ") else s


def pool_to_formulas_dict(
    pool: AlphaPoolBase,
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize a pool into factor formulas + combination formula."""
    if not isinstance(pool, LinearAlphaPool):
        raise TypeError(f"Expected LinearAlphaPool, got {type(pool)}")

    state = pool.state
    exprs = [str(e) for e in state["exprs"]]
    weights = [float(w) for w in state["weights"]]
    ics = [float(x) for x in state["ics_ret"]]

    factors = []
    for i, (expr, w, ic) in enumerate(zip(exprs, weights, ics)):
        factors.append(
            {
                "id": _factor_id(i),
                "expr": expr,
                "weight": w,
                "ic": ic,
            }
        )

    payload: Dict[str, Any] = {
        "version": 1,
        "type": "factor_formula_pool",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_factors": len(factors),
        "pool_ic": float(state["best_ic_ret"]),
        "factors": factors,
        "combination_formula": combination_formula_str(exprs, weights, use_ids=True),
        "combination_formula_expanded": combination_formula_str(
            exprs, weights, use_ids=False
        ),
        # backward-compatible keys for legacy loaders
        "exprs": exprs,
        "weights": weights,
        "note": (
            "weights/combination_formula are for AlphaGen pool-IC mining only; "
            "downstream scoring should use exprs (ag*) via NN, not this linear combo."
        ),
    }
    if meta:
        payload["meta"] = meta
    return payload


def save_formulas(
    pool: AlphaPoolBase,
    path: Union[str, Path],
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = pool_to_formulas_dict(pool, meta=meta)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_formulas(
    path: Union[str, Path],
    parser: Optional[ExpressionParser] = None,
) -> Tuple[List[Expression], List[float], Dict[str, Any]]:
    """Load formulas file; returns (exprs, weights, raw_dict)."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if "factors" in raw:
        expr_strs = [x["expr"] for x in raw["factors"]]
        weights = [float(x.get("weight", 0.0)) for x in raw["factors"]]
    else:
        expr_strs = list(raw["exprs"])
        weights = [float(w) for w in raw["weights"]]

    if parser is None:
        from alphagen.data.expression import Operators

        parser = ExpressionParser(Operators)

    exprs = [parser.parse(e) for e in expr_strs]
    return exprs, weights, raw


def _gp_factor_id(i: int) -> str:
    return f"gp{i + 1:03d}"


def save_gp_formulas(
    factors: Sequence[Dict[str, Any]],
    path: Union[str, Path],
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Write AlphaGen-compatible JSON for GP (no linear pool).

    Each item in *factors* needs at least ``expr``; optional ``ic``.
    ``weight`` defaults to 0; ``pool_ic`` is 0.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    out_factors = []
    exprs: List[str] = []
    weights: List[float] = []
    for i, fac in enumerate(factors):
        expr = str(fac["expr"])
        ic = float(fac.get("ic", 0.0) or 0.0)
        fid = fac.get("id") or _gp_factor_id(i)
        out_factors.append(
            {
                "id": fid,
                "expr": expr,
                "weight": float(fac.get("weight", 0.0) or 0.0),
                "ic": ic,
            }
        )
        exprs.append(expr)
        weights.append(0.0)

    payload: Dict[str, Any] = {
        "version": 1,
        "type": "factor_formula_pool",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_factors": len(out_factors),
        "pool_ic": 0.0,
        "factors": out_factors,
        "combination_formula": "0",
        "combination_formula_expanded": "0",
        "exprs": exprs,
        "weights": weights,
        "note": (
            "GP export: no linear pool; weights/pool_ic/combination_formula are placeholders. "
            "Use exprs (gp*) for downstream scoring."
        ),
    }
    if meta:
        payload["meta"] = meta

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path
