"""DEAP primitive registry (arity / type tags only; evaluation via Expression AST)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

# Stub callables — DEAP only needs name + arity; real eval is Expression.evaluate
def _stub(*_args: Any) -> None:
    raise RuntimeError("DEAP stubs are not executable; use expr_bridge.tree_to_expression")


def _make_stub(name: str) -> Callable:
    def fn(*args: Any) -> None:
        raise RuntimeError(f"stub {name} is not executable")
    fn.__name__ = name
    return fn


# name -> (stub, [arg_type_tags...])  — tags match original typed GP
_OP_SPEC: List[Tuple[str, List[str]]] = [
    ("add", ["basic", "basic"]),
    ("sub", ["basic", "basic"]),
    ("mul", ["basic", "basic"]),
    ("div", ["basic", "basic"]),
    ("Max", ["basic", "basic"]),
    ("Min", ["basic", "basic"]),
    ("Abs", ["basic"]),
    ("neg", ["basic"]),
    ("sqrt", ["basic"]),
    ("log", ["basic"]),
    ("pow", ["basic", "const_exp"]),
    ("inv", ["basic"]),
    ("sigmoid", ["basic"]),
    ("sign", ["basic"]),
    ("ts_diff_abs_sum", ["basic", "const_delay"]),
    ("ts_delay", ["basic", "const_delay"]),
    ("ts_delta", ["basic", "const_delay"]),
    ("ts_corr", ["basic", "basic", "const_delay"]),
    ("ts_rankcorr", ["basic", "basic", "const_delay"]),
    ("ts_cov", ["basic", "basic", "const_delay"]),
    ("ts_decay_linear", ["basic", "const_delay"]),
    ("ts_rank", ["basic", "const_delay"]),
    ("ts_min", ["basic", "const_delay"]),
    ("ts_max", ["basic", "const_delay"]),
    ("ts_argmin", ["basic", "const_delay"]),
    ("ts_argmax", ["basic", "const_delay"]),
    ("ts_sum", ["basic", "const_delay"]),
    ("ts_mean", ["basic", "const_delay"]),
    ("ts_quantile", ["basic", "const_quan", "const_delay"]),
    ("ts_qua", ["basic", "const_quan", "const_delay"]),
    ("ts_return", ["basic", "const_delay"]),
    ("ts_mean_return", ["basic", "const_delay"]),
    ("ts_product", ["basic", "const_delay"]),
    ("ts_stddev", ["basic", "const_delay"]),
    ("ts_demean", ["basic", "const_delay"]),
    ("ts_zscore", ["basic", "const_delay"]),
    ("ts_skew", ["basic", "const_delay"]),
    ("ts_kurt", ["basic", "const_delay"]),
    ("ts_regbeta", ["basic", "basic", "const_delay"]),
    ("ts_regres", ["basic", "basic", "const_delay"]),
    ("ts_rankregbeta", ["basic", "basic", "const_delay"]),
    ("ts_rankregres", ["basic", "basic", "const_delay"]),
    ("ts_wma", ["basic", "const_delay"]),
    ("cs_rank", ["basic"]),
]

func_map_dict: Dict[str, Tuple[Callable, List[str]]] = {
    name: (_make_stub(name), arg_types) for name, arg_types in _OP_SPEC
}
function_set = set(func_map_dict.keys())
