"""Convert DEAP PrimitiveTree → AlphaGen Expression (with GP ts_*/cs_* ops)."""

from __future__ import annotations

from enum import IntEnum
from typing import Any, List, Type, Union

from alphagen.data.expression import (
    Constant,
    DeltaTime,
    Expression,
    Feature,
    Operator,
    PairRollingOperator,
    RollingOperator,
)
from alphagen.data.gp_operators import DEAP_TO_EXPR, QuantileRollingOperator


class _ConstToken:
    """Intermediate numeric leaf before parent decides Constant vs DeltaTime."""

    __slots__ = ("value", "ret")

    def __init__(self, value: float, ret: Any = None) -> None:
        self.value = value
        self.ret = ret


def _as_number(token: str) -> float:
    return float(token)


def _coerce_arg(
    arg: Union[Expression, _ConstToken, float],
    *,
    as_delta: bool = False,
) -> Union[Expression, DeltaTime, float]:
    if isinstance(arg, _ConstToken):
        if as_delta:
            return DeltaTime(int(arg.value))
        return Constant(float(arg.value))
    if isinstance(arg, (int, float)):
        if as_delta:
            return DeltaTime(int(arg))
        return Constant(float(arg))
    return arg


def _build_op(cls: Type[Operator], args: List[Any]) -> Expression:
    if issubclass(cls, QuantileRollingOperator):
        return cls(
            _coerce_arg(args[0]),
            _coerce_arg(args[1], as_delta=False),
            _coerce_arg(args[2], as_delta=True),
        )
    if issubclass(cls, PairRollingOperator):
        return cls(
            _coerce_arg(args[0]),
            _coerce_arg(args[1]),
            _coerce_arg(args[2], as_delta=True),
        )
    if issubclass(cls, RollingOperator):
        return cls(_coerce_arg(args[0]), _coerce_arg(args[1], as_delta=True))
    coerced = [_coerce_arg(a, as_delta=False) for a in args]
    return cls(*coerced)  # type: ignore[arg-type]


def _leaf_to_token(node: Any, feat_map: dict) -> Union[Feature, _ConstToken]:
    name = node.format() if hasattr(node, "format") else str(node.name)
    key = str(name).lower()
    if key in feat_map:
        return Feature(feat_map[key])
    return _ConstToken(_as_number(str(name)), ret=getattr(node, "ret", None))


def tree_to_expression(individual: Any, feature_enum: Type[IntEnum]) -> Expression:
    """
    Walk a DEAP PrimitiveTree (prefix / depth-first) into an Expression AST.

    Same reduction order as ``PrimitiveTree.__str__``.
    """
    feat_map = {f.name.lower(): f for f in feature_enum}
    # stack items: (node, collected_args)
    stack: List[Any] = []

    for node in individual:
        stack.append((node, []))
        while stack and len(stack[-1][1]) == stack[-1][0].arity:
            prim, args = stack.pop()
            if prim.arity == 0:
                built: Any = _leaf_to_token(prim, feat_map)
            else:
                cls = DEAP_TO_EXPR.get(prim.name)
                if cls is None:
                    raise KeyError(f"unknown DEAP operator: {prim.name}")
                built = _build_op(cls, args)
            if not stack:
                if not isinstance(built, Expression):
                    raise TypeError(f"root is not Expression: {type(built)}")
                return built
            stack[-1][1].append(built)

    raise ValueError("incomplete DEAP tree")


def expr_to_export_str(expr: Expression) -> str:
    """Canonical AlphaGen-style string (with $features and Nd deltas)."""
    return str(expr)
