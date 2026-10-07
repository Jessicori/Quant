"""Validate temporary factor candidates and produce review artifacts.

The validator intentionally stops at daily-granularity data.  Raw 5m/tick
files need an aggregation contract before they can be evaluated as one value
per stock per day.

Examples:
    python3 -m factor_library.validate_candidate
    python3 -m factor_library.validate_candidate \
        --metadata /home/wzw/Quant/factor_library/tmp/001/metadata.json
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import torch


QUANT_ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = QUANT_ROOT / "fresearch" / "alphagen"
if str(ALPHAGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.gp_operators import make_gp_parser  # noqa: E402
from alphagen_qlib.fea_data import FeaStockData  # noqa: E402
from alphagen_qlib.field_features import build_feature_enum  # noqa: E402
from .registry import expression_hash, iter_field_batches  # noqa: E402


RAW_DATA_TYPES = frozenset({"1d", "5m", "tick"})
AVAILABILITIES = frozenset({"daily", "morning"})
DEFAULT_MAX_BACKTRACK_DAYS = 60
TOP_PCT = 0.10
TOP_N = 10
RAW_ADJUSTED_COLUMNS = ("open", "high", "low", "close")
TMP_CANDIDATE_DIR_RE = re.compile(r"^\d+$")
DEFAULT_TMP_ROOT = QUANT_ROOT / "factor_library" / "tmp"
REQUIRED_VALIDATION_METRICS = (
    "monthly_mean_ic",
    "monthly_mean_icir",
    "factor_missing_probability",
)
_RAW_FRAME_CACHE: dict[
    tuple[str, str, str, str, str, int], dict[str, pd.DataFrame]
] = {}
_MERGED_DATA_CACHE: dict[
    tuple[str, str, str | None, str | None, str, str, str, int],
    tuple[list[str], list[str], list[str], np.ndarray, np.ndarray, int],
] = {}


class CandidateValidationError(RuntimeError):
    """Raised when a candidate cannot be evaluated safely."""


def discover_tmp_candidates(tmp_root: str | Path) -> list[Path]:
    """List temporary candidates from 001 onward in numeric order."""
    root = Path(tmp_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"temporary candidate directory not found: {root}")
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir()
        and TMP_CANDIDATE_DIR_RE.fullmatch(path.name)
        and int(path.name) >= 1
        and (path / "metadata.json").is_file()
    ]
    return sorted(candidates, key=lambda path: int(path.name))


def has_complete_validation(
    candidate_dir: str | Path,
    artifacts_dir: str | Path | None = None,
) -> bool:
    """Return True when a candidate already has reusable validation artifacts."""
    candidate = Path(candidate_dir)
    directory = Path(artifacts_dir) if artifacts_dir else candidate
    report_path = directory / "validation_report.json"
    values_path = directory / "validation_values.fea"
    metadata_path = candidate / "metadata.json"
    if not (report_path.is_file() and values_path.is_file() and metadata_path.is_file()):
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if report.get("source_candidate_id") != metadata.get("source_candidate_id"):
        return False
    expected_hash = expression_hash(str(metadata.get("formula", "")))
    metadata_hash = str(metadata.get("expression_hash") or "")
    report_hash = str(report.get("expression_hash") or "")
    if metadata_hash and metadata_hash != expected_hash:
        return False
    if not report_hash or report_hash != expected_hash:
        return False
    for key in REQUIRED_VALIDATION_METRICS:
        value = report.get(key)
        try:
            if value is None or not math.isfinite(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _infix_to_functional(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        literal = repr(node.value)
        if "e" in literal.lower():
            literal = format(float(node.value), ".12f").rstrip("0").rstrip(".")
        return literal
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _infix_to_functional(node.operand)
        return operand if isinstance(node.op, ast.UAdd) else f"Sub(0,{operand})"
    if isinstance(node, ast.BinOp):
        operators = {
            ast.Add: "Add",
            ast.Sub: "Sub",
            ast.Mult: "Mul",
            ast.Div: "Div",
            ast.Pow: "Pow",
        }
        name = next((value for key, value in operators.items() if isinstance(node.op, key)), None)
        if name is None:
            raise CandidateValidationError(f"unsupported formula operator: {ast.dump(node.op)}")
        return f"{name}({_infix_to_functional(node.left)},{_infix_to_functional(node.right)})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args = ",".join(_infix_to_functional(arg) for arg in node.args)
        if node.keywords:
            raise CandidateValidationError("keyword arguments are not supported in formulas")
        return f"{node.func.id}({args})"
    raise CandidateValidationError(
        f"unsupported formula syntax; use functional syntax or simple arithmetic: {ast.dump(node)}"
    )


def _normalise_formula_for_parser(formula: str) -> str:
    """Map catalog formulas to the AlphaGen parser's functional vocabulary."""
    normalized = str(formula).strip().replace("Rank_cs", "CSRank")
    # Only rewrite the numeric constant `eps`, not field names such as f_eps_sq.
    normalized = re.sub(
        r"(?<![A-Za-z0-9_])eps(?![A-Za-z0-9_])",
        "0.000000000001",
        normalized,
    )
    normalized = normalized.replace("Mean(ret_1d>0,5)", "Mean(GT(ret_1d,0),5)")

    # The catalog uses Max/Min for both elementwise and rolling operations.
    # Make the intended operation explicit before parsing.
    for source, target in (
        (r"(?<![A-Za-z])Max\(Ref\(high,1\),20\)", "TsMax(Ref(high,1),20)"),
        (r"(?<![A-Za-z])Min\(Ref\(low,1\),20\)", "TsMin(Ref(low,1),20)"),
        (r"(?<![A-Za-z])Max\(close,20\)", "TsMax(close,20)"),
        (r"(?<![A-Za-z])Min\(close,20\)", "TsMin(close,20)"),
        (r"(?<![A-Za-z])Max\(high,\s*(\d+)\)", r"TsMax(high,\1)"),
        (r"(?<![A-Za-z])Min\(low,\s*(\d+)\)", r"TsMin(low,\1)"),
        (r"(?<![A-Za-z])Min\(low,Ref\(close,1\)\)", "Least(low,Ref(close,1))"),
        (r"(?<![A-Za-z])Max\(high,Ref\(close,1\)\)", "Greatest(high,Ref(close,1))"),
    ):
        normalized = re.sub(source, target, normalized)

    if normalized.startswith(
        "Sum(close==Ref(close,1)?0:close-(close>Ref(close,1)?"
    ):
        normalized = (
            "Sum(If(EQ(close,Ref(close,1)),0,"
            "If(GT(close,Ref(close,1)),"
            "Least(low,Ref(close,1)),"
            "Greatest(high,Ref(close,1)))),6)"
        )

    if normalized.startswith("If(Mean(close,8)+Std(close,8)<Mean(close,2),"):
        normalized = (
            "If(LT(Add(Mean(close,8),Std(close,8)),Mean(close,2)),-1,"
            "If(GT(Add(Mean(close,8),Std(close,8)),Mean(close,2)),1,"
            "If(GE(Div(volume,Mean(volume,20)),1),1,-1)))"
        )
    return normalized


def _parse_formula(parser: Any, formula: str) -> Any:
    formula = _normalise_formula_for_parser(formula)
    try:
        return parser.parse(formula)
    except Exception as original:
        try:
            tree = ast.parse(formula, mode="eval")
            functional = _infix_to_functional(tree.body)
            return parser.parse(functional)
        except Exception as converted:
            raise CandidateValidationError(
                f"cannot parse formula {formula!r}; functional form attempted"
            ) from converted


_LOOKBACK_FEATURES = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "vwap",
    "ret_1d",
    "turn",
    "turn_x",
    "ret_1d_td",
    "amp_td",
    "report_ret_2d",
    "up_limit",
    "one_word",
    "turnvol_5m",
    "pv_corr_5m",
    "aog",
    "f_mkt_cap",
    "f_bp",
    "amt_entropy_5m",
    "absret_lag_adj_amt_corr_5m",
    "ambiguity_amt_ratio_5m",
)

_LOWFREQ_TOKENS = frozenset({
    "tsmeanmin", "fipmom", "coskew", "residualmom",
    "amt_entropy_5m", "absret_lag_adj_amt_corr_5m",
    "ambiguity_amt_ratio_5m",
})


def _uses_lowfreq_inputs(metadata: Mapping[str, Any]) -> bool:
    from .pv_fields import formula_tokens
    return bool(formula_tokens(str(metadata.get("formula") or "")) & _LOWFREQ_TOKENS)


def _load_trading_calendar(quant_root: Path) -> list[str]:
    path = quant_root / "label" / "meta" / "trade_calendar.json"
    if not path.exists():
        raise CandidateValidationError(f"low-frequency factors require the trading calendar: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    dates = payload.get("dates", []) if isinstance(payload, dict) else payload
    calendar = sorted({_date_text(day) for day in dates})
    if not calendar:
        raise CandidateValidationError(f"empty trading calendar: {path}")
    return calendar


def _expression_lookback(expr: Any) -> int:
    history = getattr(expr, "_history_days", None)
    if isinstance(history, int):
        return history + max(
            (_expression_lookback(a) for a in getattr(expr, "operands", ()) or ()),
            default=0,
        )
    best = 0
    delta = getattr(expr, "_delta_time", None)
    if isinstance(delta, int):
        best = delta
    for operand in getattr(expr, "operands", ()) or ():
        best = max(best, _expression_lookback(operand))
    return best


def formula_lookback_days(formula: str) -> int:
    """Trading days of history a formula needs before its first output day.

    ``report_ret_2d`` and ``aog`` have no rolling window, but the last
    announcement may sit months before the validation start, so each still
    asks for two years of prices.
    """
    from .pv_fields import formula_tokens

    tokens = formula_tokens(formula)
    features = build_feature_enum(_LOOKBACK_FEATURES)
    parser = make_gp_parser(
        feature_enum=features,
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )
    try:
        expression = _parse_formula(parser, formula)
    except CandidateValidationError:
        detected = 0
    else:
        detected = _expression_lookback(expression)
    if "report_ret_2d" in tokens or "aog" in tokens:
        detected = max(detected, 504)
    if "absret_lag_adj_amt_corr_5m" in tokens:
        detected += 20
    return detected


def _date_text(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")


def _date_iso(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _resolve_path(value: str | Path, *, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path)


def _normalise_code_column(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "code" not in out.columns:
        if "symbol" in out.columns:
            out = out.rename(columns={"symbol": "code"})
        else:
            raise CandidateValidationError("data file must contain code or symbol")
    codes = out["code"].astype(str).str.strip().str.lower()
    codes = codes.str.replace(r"^szse\.", "sz.", regex=True)
    codes = codes.str.replace(r"^shse\.", "sh.", regex=True)
    out["code"] = codes
    return out


def _read_daily_file(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_feather(path)
    except Exception as exc:
        raise CandidateValidationError(f"cannot read daily data: {path}") from exc
    frame = _normalise_code_column(frame)
    if frame["code"].duplicated().any():
        raise CandidateValidationError(f"duplicate code rows in {path}")
    frame = frame.set_index("code")
    numeric = frame.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric:
        raise CandidateValidationError(f"no numeric factor fields in {path}")
    return frame[numeric].apply(pd.to_numeric, errors="coerce")


def _load_raw_adjustment_frames(
    raw_root: Path,
    *,
    raw_frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Load cumulative backward factors for every raw daily source panel."""
    directory = raw_root / "adj_factor" / "fea"
    adjustment_files = {
        _date_from_file(Path(path.stem.removeprefix("sz_daily_"))): path
        for path in sorted(directory.glob("sz_daily_*.fea"))
        if _date_from_file(Path(path.stem.removeprefix("sz_daily_"))) is not None
    }
    missing_days = sorted(set(raw_frames) - set(adjustment_files))
    if missing_days:
        raise CandidateValidationError(
            "missing cumulative backward-adjustment panels for raw_data=1d: "
            f"count={len(missing_days)} sample={missing_days[:5]}; "
            f"expected under {directory}"
        )

    result: dict[str, pd.DataFrame] = {}
    for day in raw_frames:
        factor = _read_daily_file(adjustment_files[day])
        if "adj_factor_bwd_acc" not in factor.columns:
            raise CandidateValidationError(
                f"adjustment panel lacks adj_factor_bwd_acc: {adjustment_files[day]}"
            )
        values = factor["adj_factor_bwd_acc"]
        if not np.isfinite(values).all() or (values <= 0).any():
            raise CandidateValidationError(
                f"adjustment panel has non-finite/non-positive cumulative factors: "
                f"{adjustment_files[day]}"
            )
        result[day] = values.to_frame()
    return result


def _apply_raw_adjustment(
    raw_frames: Mapping[str, pd.DataFrame],
    adjustment_frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Backward-adjust raw OHLC. Volume and amount stay in traded units."""
    adjusted: dict[str, pd.DataFrame] = {}
    for day, frame in raw_frames.items():
        factors = adjustment_frames[day]["adj_factor_bwd_acc"]
        missing_codes = frame.index.difference(factors.index)
        if len(missing_codes):
            raise CandidateValidationError(
                f"adjustment panel missing raw symbols for {day}: "
                f"count={len(missing_codes)} sample={missing_codes[:5].tolist()}"
            )
        out = frame.copy()
        multiplier = factors.reindex(out.index)
        columns = [column for column in RAW_ADJUSTED_COLUMNS if column in out.columns]
        if columns:
            out.loc[:, columns] = out[columns].mul(multiplier, axis=0)
        # VWAP is a price: amount/volume in traded units, then the same
        # backward factor as OHLC. Amount and volume themselves stay raw.
        if {"amount", "volume"}.issubset(out.columns):
            volume = out["volume"].replace(0, np.nan)
            out["vwap"] = (out["amount"] / volume).mul(multiplier)
        adjusted[day] = out
    return adjusted


def _add_raw_derived_fields(
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Add reusable daily intermediates while retaining raw OHLCV columns."""
    if not frames:
        return {}
    rows = []
    for day, frame in frames.items():
        part = frame.copy()
        part["_validation_day"] = day
        part["_validation_code"] = part.index.astype(str)
        rows.append(part.reset_index(drop=True))
    combined = pd.concat(rows, ignore_index=True)
    combined = combined.sort_values(
        ["_validation_code", "_validation_day"]
    ).reset_index(drop=True)
    grouped = combined.groupby("_validation_code", sort=False)

    if {"close"}.issubset(combined.columns):
        previous_close = grouped["close"].shift(1)
        combined["ret_1d"] = combined["close"] / previous_close.replace(0, np.nan) - 1.0
        for window in (3, 5, 10, 20):
            previous = grouped["close"].shift(window)
            combined[f"ret_{window}d"] = (
                combined["close"] / previous.replace(0, np.nan) - 1.0
            )
        for window in (5, 10, 20):
            combined[f"vol_{window}d"] = combined.groupby(
                "_validation_code", sort=False
            )["ret_1d"].transform(
                lambda values, width=window: values.rolling(
                    width, min_periods=width
                ).std()
            )
    if (
        "vwap" not in combined.columns
        and {"amount", "volume"}.issubset(combined.columns)
    ):
        combined["vwap"] = combined["amount"] / combined["volume"].replace(0, np.nan)
    if {"close", "vwap"}.issubset(combined.columns):
        combined["vwap_dev"] = combined["close"] / combined["vwap"].replace(0, np.nan) - 1.0
    if {"ret_1d", "amount"}.issubset(combined.columns):
        combined["amihud_1d"] = (
            combined["ret_1d"].abs() / combined["amount"].replace(0, np.nan)
        )

    result: dict[str, pd.DataFrame] = {}
    for day, frame in frames.items():
        extra = combined[combined["_validation_day"] == day].set_index(
            "_validation_code"
        )
        extra = extra.reindex(frame.index.astype(str))
        extra.index = frame.index
        derived_columns = [
            column
            for column in extra.columns
            if column not in frame.columns
            and not column.startswith("_validation_")
        ]
        result[day] = pd.concat([frame, extra[derived_columns]], axis=1)
    return result


def _cached_raw_frames(
    raw_root: Path,
    *,
    raw_data: str,
    availability: str,
    start: str,
    end: str,
    history_days: int,
) -> dict[str, pd.DataFrame]:
    key = (
        str(raw_root.resolve()),
        raw_data,
        availability,
        start,
        end,
        history_days,
    )
    cached = _RAW_FRAME_CACHE.get(key)
    if cached is None:
        file_map = _daily_file_map(
            raw_root,
            availability=availability,
            raw_data=raw_data,
        )
        selected_files = _trim_to_window(
            file_map,
            start=start,
            end=end,
            history_days=history_days,
        )
        raw_frames = {
            day: _read_daily_file(path) for day, path in selected_files.items()
        }
        if raw_data == "1d":
            raw_frames = _apply_raw_adjustment(
                raw_frames,
                _load_raw_adjustment_frames(raw_root, raw_frames=raw_frames),
            )
        cached = _add_raw_derived_fields(
            raw_frames
        )
        _RAW_FRAME_CACHE[key] = cached
    return cached


def _date_from_file(path: Path) -> str | None:
    try:
        return _date_text(path.stem)
    except (TypeError, ValueError):
        return None


def _daily_file_map(
    root: Path,
    *,
    availability: str,
    raw_data: str | None = None,
) -> dict[str, Path]:
    if raw_data is not None:
        if raw_data != "1d":
            raise CandidateValidationError(
                f"raw_data={raw_data!r} requires a daily aggregation adapter; "
                "5m/tick validation is deferred"
            )
        directory = root / "1d" / "fea"
        prefix = f"sz_{availability}_"
        paths = sorted(directory.glob(f"{prefix}*.fea"))
    else:
        directory = root
        paths = sorted(directory.glob("*.fea"))

    result: dict[str, Path] = {}
    for path in paths:
        day = _date_from_file(path) if raw_data is None else _date_from_file(
            Path(path.stem.removeprefix(f"sz_{availability}_"))
        )
        if day is not None:
            result[day] = path
    return result


def _field_file_map(root: Path, *, availability: str) -> dict[str, Path]:
    directory = root / availability
    if not directory.is_dir():
        if availability == "morning" and (root / "daily").is_dir():
            raise CandidateValidationError(
                f"field batch has no morning daily fields: {root}; "
                "provide an aggregated morning field batch"
            )
        raise CandidateValidationError(f"field batch daily directory not found: {directory}")
    result: dict[str, Path] = {}
    for path in sorted(directory.glob("*.fea")):
        day = _date_from_file(path)
        if day is not None:
            result[day] = path
    return result


def _trim_to_window(
    files: Mapping[str, Path],
    *,
    start: str,
    end: str,
    history_days: int,
) -> dict[str, Path]:
    keys = sorted(files)
    in_window = [day for day in keys if start <= day <= end]
    if not in_window:
        return {}
    first = keys.index(in_window[0])
    selected = keys[max(0, first - history_days) : keys.index(in_window[-1]) + 1]
    return {day: files[day] for day in selected}


def _source_frames(
    metadata: Mapping[str, Any],
    *,
    quant_root: Path,
    raw_root: Path,
    field_root: Path,
    start: str,
    end: str,
    history_days: int,
) -> dict[str, dict[str, pd.DataFrame]]:
    availability = str(metadata["availability"])
    sources: dict[str, dict[str, pd.DataFrame]] = {}

    raw_data = metadata.get("raw_data")
    if raw_data:
        if _uses_lowfreq_inputs(metadata) and raw_data == "1d":
            # Only the requested daily inputs are needed. Avoid constructing
            # every unrelated daily derivative over 37 months of history.
            from .pv_fields import formula_tokens
            tokens = formula_tokens(str(metadata["formula"])) | {"close", "volume"}
            files = _trim_to_window(
                _daily_file_map(raw_root, availability=availability, raw_data="1d"),
                start=start, end=end, history_days=history_days,
            )
            raw_frames = {}
            for day, path in files.items():
                frame = _read_daily_file(path)
                raw_frames[day] = frame[[c for c in frame.columns if c in tokens]]
            sources["raw_data"] = _apply_raw_adjustment(
                raw_frames, _load_raw_adjustment_frames(raw_root, raw_frames=raw_frames)
            )
        else:
            sources["raw_data"] = _cached_raw_frames(
                raw_root,
                raw_data=str(raw_data),
                availability=availability,
                start=start,
                end=end,
                history_days=history_days,
            )

    try:
        field_batches = iter_field_batches(metadata.get("field_batch"))
    except ValueError as exc:
        raise CandidateValidationError(str(exc)) from exc
    for index, field_batch in enumerate(field_batches):
        batch_root = field_root / field_batch
        field_map = _field_file_map(batch_root, availability=availability)
        field_map = _trim_to_window(
            field_map, start=start, end=end, history_days=history_days
        )
        # Each batch is its own source so a shared column name fails the merge.
        if _uses_lowfreq_inputs(metadata):
            from .pv_fields import formula_tokens
            tokens = formula_tokens(str(metadata["formula"]))
            frames = {}
            for day, path in field_map.items():
                frame = _read_daily_file(path)
                frames[day] = frame[[c for c in frame.columns if c in tokens]]
            sources[f"field_batch[{index}]"] = frames
        else:
            sources[f"field_batch[{index}]"] = {
                day: _read_daily_file(path) for day, path in field_map.items()
            }

    if not sources:
        raise CandidateValidationError("metadata must define raw_data or field_batch")
    if not any(sources.values()):
        raise CandidateValidationError("no daily source files found")
    return sources


def _merge_source_frames(
    sources: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    start: str,
    end: str,
    max_backtrack_days: int,
    trading_calendar: list[str] | None = None,
) -> tuple[list[str], list[str], list[str], np.ndarray, np.ndarray, int]:
    source_days = [set(frames) for frames in sources.values()]
    if trading_calendar is None:
        available_days = sorted(set.intersection(*source_days))
    else:
        present = set.union(*source_days)
        available_days = [d for d in trading_calendar if min(present) <= d <= end]
    if not available_days:
        raise CandidateValidationError("no overlapping dates across factor sources")

    validation_days = [d for d in available_days if start <= d <= end]
    if not validation_days:
        raise CandidateValidationError(f"no factor data in validation window {start}~{end}")
    first_idx = available_days.index(validation_days[0])
    history_days = available_days[max(0, first_idx - max_backtrack_days) : first_idx]
    all_days = history_days + validation_days

    merged: dict[str, pd.DataFrame] = {}
    for day in all_days:
        pieces = [sources[name].get(day, pd.DataFrame()) for name in sources]
        columns: set[str] = set()
        for piece in pieces:
            overlap = columns.intersection(piece.columns)
            if overlap:
                names = ", ".join(sorted(overlap))
                raise CandidateValidationError(
                    f"duplicate factor fields across sources on {day}: {names}"
                )
            columns.update(piece.columns)
        merged[day] = pd.concat(pieces, axis=1, join="outer")

    feature_names = sorted(set().union(*(frame.columns for frame in merged.values())))
    codes = sorted(set().union(*(set(frame.index) for frame in merged.values())))
    arr = np.full((len(all_days), len(feature_names), len(codes)), np.nan, dtype=np.float32)
    source_available = np.zeros((len(all_days), len(codes)), dtype=bool)
    code_to_i = {code: i for i, code in enumerate(codes)}
    feature_to_i = {name: i for i, name in enumerate(feature_names)}
    for day_i, day in enumerate(all_days):
        frame = merged[day]
        available = np.ones(len(codes), dtype=bool)
        for source in sources.values():
            piece = source.get(day)
            present_codes = set(piece.index) if piece is not None else set()
            available &= np.asarray(
                [code in present_codes for code in codes], dtype=bool
            )
        source_available[day_i] = available
        for name in frame.columns:
            j = feature_to_i[name]
            indices = [code_to_i[code] for code in frame.index]
            arr[day_i, j, indices] = frame[name].to_numpy(dtype=np.float32)
    if trading_calendar is not None and "close" in feature_to_i:
        close = arr[:, feature_to_i["close"]].astype(np.float64)
        ret = np.full_like(close, np.nan)
        valid = np.isfinite(close[1:]) & (close[1:] > 0)
        valid &= np.isfinite(close[:-1]) & (close[:-1] > 0)
        if "volume" in feature_to_i:
            volume = arr[1:, feature_to_i["volume"]]
            valid &= np.isfinite(volume) & (volume > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret[1:] = np.where(valid, close[1:] / close[:-1] - 1, np.nan)
        if "ret_1d" in feature_to_i:
            arr[:, feature_to_i["ret_1d"]] = ret
        else:
            feature_names.append("ret_1d")
            arr = np.concatenate([arr, ret[:, None, :].astype(arr.dtype)], axis=1)
    return all_days, feature_names, codes, arr, source_available, len(history_days)


def evaluate_factor_values(
    metadata: Mapping[str, Any],
    *,
    quant_root: Path = QUANT_ROOT,
    raw_root: Path | None = None,
    field_root: Path | None = None,
    max_backtrack_days: int = DEFAULT_MAX_BACKTRACK_DAYS,
    window_start: str | None = None,
    window_end: str | None = None,
    daily_execution_date: str | None = None,
) -> pd.DataFrame:
    """Evaluate one formula and return execution-date long factor values.

    ``daily_execution_date`` lets a daily updater evaluate its known T-1
    source date without loading T's raw daily panel.  It must only be used
    with a single-source-day window; the result is assigned to the supplied
    execution date instead of the next source-file date.
    """
    config = metadata.get("validation_config") or {}
    start = _date_text(window_start or config["validation_start"])
    end = _date_text(window_end or config["validation_end"])
    declared_backtrack = config.get("max_backtrack_days")
    try:
        declared_backtrack_days = int(declared_backtrack) if declared_backtrack is not None else 0
    except (TypeError, ValueError):
        declared_backtrack_days = 0
    max_backtrack_days = max(
        int(max_backtrack_days),
        formula_lookback_days(str(metadata.get("formula") or "")),
        declared_backtrack_days,
    )
    availability = str(metadata.get("availability", ""))
    if availability not in AVAILABILITIES:
        raise CandidateValidationError(f"unsupported availability={availability!r}")
    explicit_daily_execution_date = (
        _date_text(daily_execution_date) if daily_execution_date is not None else None
    )
    if explicit_daily_execution_date is not None:
        if availability != "daily":
            raise CandidateValidationError(
                "daily_execution_date is only supported for daily factors"
            )
        if start != end:
            raise CandidateValidationError(
                "daily_execution_date requires a single-source-day window"
            )
        if explicit_daily_execution_date <= end:
            raise CandidateValidationError(
                "daily_execution_date must be after its T-1 source date"
            )

    # A daily factor is executed on D but may only use the complete data of
    # D-1.  Load one additional source day so its rolling calculation has the
    # normal requested lookback when that prior-day result is evaluated.
    source_history_days = max_backtrack_days + (availability == "daily")
    trading_calendar = _load_trading_calendar(quant_root) if _uses_lowfreq_inputs(metadata) else None
    if trading_calendar is not None and (start < trading_calendar[0] or end > trading_calendar[-1]):
        raise CandidateValidationError("validation window is outside the trading calendar")
    sources = _source_frames(
        metadata,
        quant_root=quant_root,
        raw_root=raw_root or quant_root / "data" / "raw_data",
        field_root=field_root or quant_root / "data" / "fields",
        start=start,
        end=end,
        history_days=source_history_days,
    )
    cache_key = (
        str((raw_root or quant_root / "data" / "raw_data").resolve()),
        str((field_root or quant_root / "data" / "fields").resolve()),
        str(metadata.get("raw_data")) if metadata.get("raw_data") else None,
        tuple(iter_field_batches(metadata.get("field_batch"))),
        availability,
        start,
        end,
        source_history_days,
        tuple(trading_calendar) if trading_calendar is not None else None,
        str(metadata["formula"]) if trading_calendar is not None else None,
    )
    merged = _MERGED_DATA_CACHE.get(cache_key)
    if merged is None:
        merged = _merge_source_frames(
            sources,
            start=start,
            end=end,
            max_backtrack_days=source_history_days,
            trading_calendar=trading_calendar,
        )
        _MERGED_DATA_CACHE[cache_key] = merged
    days, feature_names, codes, values, source_available, history_len = merged
    # The field batch starts at the validation window in the current project,
    # so there may be no real pre-window rows for rolling operators. Keep the
    # requested warm-up width by padding missing history with NaNs. Rolling
    # expressions then produce NaNs only during their unavailable warm-up
    # period instead of raising OutOfDataRangeError.
    actual_source_history_days = history_len
    warmup_padding = max(0, source_history_days - history_len)
    if warmup_padding:
        first_day = pd.Timestamp(days[0])
        padded_days = [
            (first_day - pd.Timedelta(days=offset)).strftime("%Y%m%d")
            for offset in range(warmup_padding, 0, -1)
        ]
        padded_values = np.full(
            (warmup_padding, len(feature_names), len(codes)),
            np.nan,
            dtype=values.dtype,
        )
        padded_available = np.zeros(
            (warmup_padding, len(codes)),
            dtype=source_available.dtype,
        )
        values = np.concatenate([padded_values, values], axis=0)
        source_available = np.concatenate(
            [padded_available, source_available],
            axis=0,
        )
        days = padded_days + days
        history_len = source_history_days
    from .pv_fields import extra_pv_features

    try:
        extras = extra_pv_features(
            str(metadata.get("formula") or ""),
            days=days,
            codes=codes,
            values=values,
            feature_names=list(feature_names),
            raw_root=raw_root or quant_root / "data" / "raw_data",
            availability=availability,
            warmup_padding=warmup_padding,
        )
    except Exception as exc:
        raise CandidateValidationError(
            f"price-volume inputs failed for {metadata.get('formula')!r}"
        ) from exc
    if extras:
        extra_names = list(extras)
        extra_values = np.stack([extras[name] for name in extra_names], axis=1)
        values = np.concatenate([values, extra_values.astype(values.dtype, copy=False)], axis=1)
        feature_names = list(feature_names) + extra_names
    feature_enum = build_feature_enum(feature_names)
    parser = make_gp_parser(
        feature_enum=feature_enum,
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
    )
    try:
        expression = _parse_formula(parser, str(metadata["formula"]))
        # `date` in factor values is always the execution day.  Validation
        # daily values begin one source day earlier and map to the next
        # available day below.  A daily updater instead supplies one known
        # T-1 source day and its explicit execution date, so it must start at
        # that source day rather than include the final history row as a
        # second value for the same target date.
        evaluation_start = (
            history_len
            if explicit_daily_execution_date is not None
            else history_len - 1
            if availability == "daily"
            else history_len
        )
        data = FeaStockData(
            field_root=quant_root,
            start_time=_date_iso(days[evaluation_start]),
            end_time=_date_iso(days[-1]),
            max_backtrack_days=evaluation_start,
            max_future_days=0,
            device=torch.device("cpu"),
            preloaded_data=(
                torch.tensor(values, dtype=torch.float32),
                pd.Index(pd.to_datetime(days)),
                pd.Index(codes),
                feature_names,
            ),
        )
        if trading_calendar is not None:
            data.trading_calendar = pd.to_datetime(trading_calendar)
        result = expression.evaluate(data).detach().cpu().numpy()
    except Exception as exc:
        raise CandidateValidationError(
            f"formula evaluation failed for {metadata['formula']!r}"
        ) from exc

    codes = data.stock_ids.astype(str).tolist()
    source_days = days[evaluation_start:]
    if result.shape != (len(source_days), len(codes)):
        raise CandidateValidationError(
            f"formula result shape {result.shape} does not match "
            f"{(len(source_days), len(codes))}"
        )
    records = []
    for i, source_day in enumerate(source_days):
        source_i = evaluation_start + i
        if explicit_daily_execution_date is not None:
            execution_day = explicit_daily_execution_date
        else:
            execution_i = source_i + 1 if availability == "daily" else source_i
            if execution_i >= len(days):
                continue
            execution_day = days[execution_i]
        if (
            explicit_daily_execution_date is None
            and not start <= execution_day <= end
        ):
            continue
        for j, code in enumerate(codes):
            records.append(
                {
                    "date": execution_day,
                    "code": code,
                    "value": float(result[i, j]) if np.isfinite(result[i, j]) else np.nan,
                    "source_available": bool(source_available[source_i, j]),
                }
            )
    result_frame = pd.DataFrame.from_records(records)
    result_frame.attrs["source_history_days"] = actual_source_history_days
    result_frame.attrs["warmup_padding_days"] = warmup_padding
    return result_frame


def _resolve_label_path(
    metadata: Mapping[str, Any],
    *,
    quant_root: Path,
    override: str | Path | None,
) -> Path:
    value = override or metadata.get("label_definition", {}).get("path")
    if not value:
        raise CandidateValidationError("label_definition.path is required")
    path = _resolve_path(value, base=quant_root)
    if not path.exists():
        raise FileNotFoundError(f"label path not found: {path}")
    return path


def load_labels(path: Path, *, start: str, end: str) -> pd.DataFrame:
    """Load a single long-table label file or a directory of daily files."""
    if path.is_file():
        frame = pd.read_feather(path)
        if "date" not in frame.columns:
            raise CandidateValidationError(f"label file missing date: {path}")
    elif path.is_dir():
        rows = []
        for file in sorted(path.glob("*.fea")):
            day = _date_from_file(file)
            if day is None:
                continue
            part = pd.read_feather(file)
            part["date"] = day
            rows.append(part)
        if not rows:
            raise CandidateValidationError(f"no daily label files under {path}")
        frame = pd.concat(rows, ignore_index=True)
    else:
        raise FileNotFoundError(path)
    required = {"date", "code", "y"}
    missing = required - set(frame.columns)
    if missing:
        raise CandidateValidationError(f"label missing columns: {sorted(missing)}")
    # A long label panel repeats the same date for every stock. Convert
    # distinct dates once, then normalize only rows inside the window.
    date_map = {day: _date_text(day) for day in frame["date"].drop_duplicates()}
    dates = frame["date"].map(date_map)
    keep = (dates >= start) & (dates <= end)
    frame = frame.loc[keep, ["date", "code", "y"]].copy()
    frame["date"] = dates[keep]
    frame = _normalise_code_column(frame)
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    return frame.reset_index(drop=True)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 2:
        return float("nan")
    xv, yv = x[valid], y[valid]
    if np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def _daily_rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=float)


def _select_return(factor: pd.Series, label: pd.Series, count: int, *, largest: bool) -> float:
    frame = pd.concat([factor.rename("factor"), label.rename("y")], axis=1).dropna()
    if frame.empty:
        return float("nan")
    frame = frame.sort_values("factor", ascending=not largest).head(min(count, len(frame)))
    return float(frame["y"].mean())


def compute_daily_metrics(values: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    if "source_available" in values.columns:
        values = values[values["source_available"]].drop(columns=["source_available"])
    merged = values.merge(labels, on=["date", "code"], how="inner")
    rows: list[dict[str, Any]] = []
    for date, group in merged.groupby("date", sort=True):
        factor = pd.to_numeric(group["value"], errors="coerce").to_numpy(float)
        label = pd.to_numeric(group["y"], errors="coerce").to_numpy(float)
        valid = np.isfinite(factor) & np.isfinite(label)
        ic = _safe_corr(factor, label)
        rank_ic = _safe_corr(_daily_rank(factor[valid]), _daily_rank(label[valid])) if valid.sum() >= 2 else float("nan")
        factor_s = pd.Series(factor, index=group["code"].astype(str))
        label_s = pd.Series(label, index=group["code"].astype(str))
        n_valid = int(valid.sum())
        decile_n = max(1, int(math.floor(n_valid * TOP_PCT)))
        top10_return = _select_return(factor_s, label_s, decile_n, largest=True)
        bottom10_return = _select_return(factor_s, label_s, decile_n, largest=False)
        top_n_return = _select_return(factor_s, label_s, TOP_N, largest=True)
        bottom_n_return = _select_return(factor_s, label_s, TOP_N, largest=False)
        rows.append(
            {
                "date": date,
                "ic": ic,
                "rank_ic": rank_ic,
                "top10pct_return": top10_return,
                "bottom10pct_return": bottom10_return,
                "top10_return": top_n_return,
                "bottom10_return": bottom_n_return,
                "n_valid": n_valid,
            }
        )
    if not rows:
        raise CandidateValidationError("no overlapping factor values and labels")
    return pd.DataFrame(rows)


def _mean_ir(values: Iterable[object]) -> tuple[float, float, int]:
    array = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return float("nan"), float("nan"), 0
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else float("nan")
    ir = mean / std if np.isfinite(std) and std > 1e-12 else float("nan")
    return mean, ir, int(len(array))


def compute_monthly_metrics(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily.copy()
    frame["month"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m")
    rows = []
    for month, group in frame.groupby("month", sort=True):
        ic, icir, n_ic = _mean_ir(group["ic"])
        rank_ic, rank_icir, n_rank_ic = _mean_ir(group["rank_ic"])
        rows.append(
            {
                "month": month,
                "ic": ic,
                "icir": icir,
                "rank_ic": rank_ic,
                "rank_icir": rank_icir,
                "n_ic_days": n_ic,
                "n_rank_ic_days": n_rank_ic,
                "top10pct_return": float(group["top10pct_return"].mean()),
                "bottom10pct_return": float(group["bottom10pct_return"].mean()),
                "top10_return": float(group["top10_return"].mean()),
                "bottom10_return": float(group["bottom10_return"].mean()),
            }
        )
    return pd.DataFrame(rows)


def apply_direction_adjustment(daily: pd.DataFrame) -> tuple[pd.DataFrame, int, float]:
    """Orient portfolio plots toward the factor's validation-window IC sign."""
    mean_ic, _, _ = _mean_ir(daily["ic"])
    sign = -1 if np.isfinite(mean_ic) and mean_ic < 0 else 1
    adjusted = daily.copy()
    if sign < 0:
        adjusted["top10pct_return_adjusted"] = adjusted["bottom10pct_return"]
        adjusted["bottom10pct_return_adjusted"] = adjusted["top10pct_return"]
        adjusted["top10_return_adjusted"] = adjusted["bottom10_return"]
    else:
        adjusted["top10pct_return_adjusted"] = adjusted["top10pct_return"]
        adjusted["bottom10pct_return_adjusted"] = adjusted["bottom10pct_return"]
        adjusted["top10_return_adjusted"] = adjusted["top10_return"]
    adjusted["factor_direction_sign"] = sign
    return adjusted, sign, mean_ic


def _write_plots(daily: pd.DataFrame, monthly: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    daily_dates = pd.to_datetime(daily["date"])
    monthly_dates = pd.to_datetime(monthly["month"])

    def format_date_axis(axis: Any) -> None:
        locator = mdates.AutoDateLocator(minticks=6, maxticks=10)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        axis.set_xlabel("date")

    fig, ax = plt.subplots(figsize=(12, 5))
    left_line = ax.plot(
        monthly_dates,
        monthly["ic"],
        marker="o",
        linewidth=1.5,
        label="IC",
        color="tab:blue",
    )[0]
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("IC", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_title("Monthly IC and ICIR")
    ax.grid(alpha=0.25)
    right = ax.twinx()
    right_line = right.plot(
        monthly_dates,
        monthly["icir"],
        marker="o",
        linewidth=1.5,
        label="ICIR",
        color="tab:orange",
    )[0]
    right.axhline(0, color="tab:orange", linewidth=0.8, alpha=0.35)
    right.set_ylabel("ICIR", color="tab:orange")
    right.tick_params(axis="y", labelcolor="tab:orange")
    format_date_axis(ax)
    ax.legend([left_line, right_line], ["IC", "ICIR"], loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_ic_icir.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    top_decile_nav = (1.0 + daily["top10pct_return_adjusted"].fillna(0.0)).cumprod()
    bottom_decile_nav = (1.0 + daily["bottom10pct_return_adjusted"].fillna(0.0)).cumprod()
    ax.plot(daily_dates, top_decile_nav, label="Top 10% (compound)")
    ax.plot(daily_dates, bottom_decile_nav, label="Bottom 10% (compound)")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="1.0")
    ax.set_title("Top/Bottom 10% Portfolio NAV")
    ax.set_ylabel("NAV / capital")
    ax.grid(alpha=0.25)
    format_date_axis(ax)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "decile_returns.png", dpi=160)
    plt.close(fig)

    top10 = daily["top10_return_adjusted"].fillna(0.0)
    nav_cumsum = 1.0 + top10.cumsum()
    nav_compound = (1.0 + top10).cumprod()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily_dates, nav_cumsum, label="Nav (cumsum)")
    ax.plot(daily_dates, nav_compound, label="Nav (compound)")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="1.0")
    ax.set_title("Top 10 Stocks | validation window")
    ax.set_ylabel("NAV / capital")
    ax.grid(alpha=0.25)
    format_date_axis(ax)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "top10_backtest.png", dpi=160)
    plt.close(fig)


@dataclass(frozen=True)
class ValidationResult:
    output_dir: Path
    values: pd.DataFrame
    daily_metrics: pd.DataFrame
    monthly_metrics: pd.DataFrame
    report: dict[str, Any]


def run_validation(
    metadata_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    label_path: str | Path | None = None,
    quant_root: Path = QUANT_ROOT,
    raw_root: Path | None = None,
    field_root: Path | None = None,
    max_backtrack_days: int = DEFAULT_MAX_BACKTRACK_DAYS,
    plots: bool = True,
) -> ValidationResult:
    metadata_file = Path(metadata_path).expanduser().resolve()
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    declared_hash = str(metadata.get("expression_hash") or "").strip()
    if declared_hash and declared_hash != expression_hash(str(metadata.get("formula", ""))):
        raise CandidateValidationError("metadata expression_hash does not match formula")
    config = metadata.get("validation_config") or {}
    if not config.get("validation_start") or not config.get("validation_end"):
        raise CandidateValidationError("validation_config requires validation_start and validation_end")
    start = _date_text(config["validation_start"])
    end = _date_text(config["validation_end"])
    if start > end:
        raise CandidateValidationError("validation_start must not be after validation_end")

    target_dir = Path(output_dir).expanduser() if output_dir else metadata_file.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    values = evaluate_factor_values(
        metadata,
        quant_root=quant_root,
        raw_root=raw_root,
        field_root=field_root,
        max_backtrack_days=max_backtrack_days,
    )
    label_file = _resolve_label_path(metadata, quant_root=quant_root, override=label_path)
    labels = load_labels(label_file, start=start, end=end)
    raw_daily = compute_daily_metrics(values, labels)
    daily, direction_sign, mean_ic = apply_direction_adjustment(raw_daily)
    monthly = compute_monthly_metrics(raw_daily)

    source_available = values["source_available"].astype(bool)
    factor_unavailable_rows = int((~source_available).sum())
    factor_total_rows = int(source_available.sum())
    factor_missing_rows = int((source_available & values["value"].isna()).sum())
    factor_missing_probability = (
        factor_missing_rows / factor_total_rows if factor_total_rows else float("nan")
    )

    # The validation window is reused during formal ingestion. Persist only
    # rows whose source data satisfied the factor's availability contract, so
    # that reused values have the same eligibility as validation metrics.
    (
        values.loc[source_available, ["date", "code", "value"]]
        .reset_index(drop=True)
        .to_feather(target_dir / "validation_values.fea")
    )
    daily.to_csv(target_dir / "daily_metrics.csv", index=False)
    monthly.to_csv(target_dir / "monthly_metrics.csv", index=False)
    if plots:
        _write_plots(daily, monthly, target_dir)

    report: dict[str, Any] = {
        "source_candidate_id": metadata.get("source_candidate_id"),
        "name": metadata.get("name"),
        "formula": metadata.get("formula"),
        "expression_hash": metadata.get("expression_hash"),
        "availability": metadata.get("availability"),
        "raw_data": metadata.get("raw_data"),
        "field_batch": metadata.get("field_batch"),
        "validation_window": {
            "start": _date_iso(start),
            "end": _date_iso(end),
        },
        "label_path": str(label_file),
        "n_value_rows": int(len(values)),
        "n_value_days": int(values["date"].nunique()),
        "n_label_rows": int(len(labels)),
        "n_metric_days": int(len(daily)),
        "source_history_days": int(values.attrs.get("source_history_days", 0)),
        "warmup_padding_days": int(values.attrs.get("warmup_padding_days", 0)),
        "factor_total_rows": factor_total_rows,
        "factor_missing_rows": factor_missing_rows,
        "factor_missing_probability": factor_missing_probability,
        "factor_unavailable_rows": factor_unavailable_rows,
        "factor_direction_sign": direction_sign,
        "factor_mean_daily_ic": mean_ic,
        "direction_adjustment": (
            "top/bottom portfolios swapped because mean daily IC < 0"
            if direction_sign < 0
            else "none because mean daily IC >= 0"
        ),
        "monthly_mean_ic": float(monthly["ic"].mean()) if len(monthly) else float("nan"),
        "monthly_mean_icir": float(monthly["icir"].mean()) if len(monthly) else float("nan"),
        "monthly_mean_rank_ic": float(monthly["rank_ic"].mean()) if len(monthly) else float("nan"),
        "monthly_mean_rank_icir": float(monthly["rank_icir"].mean()) if len(monthly) else float("nan"),
        "output_files": {
            "values": str(target_dir / "validation_values.fea"),
            "daily_metrics": str(target_dir / "daily_metrics.csv"),
            "monthly_metrics": str(target_dir / "monthly_metrics.csv"),
        },
        "metric_definition": {
            "icir": "monthly mean daily IC / monthly sample standard deviation",
            "decile_return": "equal-weight mean label return of daily top/bottom 10%",
            "top10_backtest": "equal-weight mean label return of daily highest 10 stocks, compounded",
        },
    }
    if plots:
        report["output_files"].update(
            {
                "monthly_ic_icir_plot": str(target_dir / "monthly_ic_icir.png"),
                "decile_returns_plot": str(target_dir / "decile_returns.png"),
                "top10_backtest_plot": str(target_dir / "top10_backtest.png"),
            }
        )
    (target_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return ValidationResult(target_dir, values, daily, monthly, report)


def _update_validation_job(metadata_path: str | Path, status: str, **extra: Any) -> None:
    job_path = Path(metadata_path).expanduser().resolve().parent / "validation_job.json"
    if not job_path.is_file():
        return
    try:
        payload = json.loads(job_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    payload.update({"status": status, **extra})
    job_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_validation_error(metadata_path: str | Path, exc: BaseException) -> None:
    error_path = Path(metadata_path).expanduser().resolve().parent / "validation_error.json"
    error_path.write_text(
        json.dumps(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _update_validation_job(
        metadata_path,
        "error",
        error_type=type(exc).__name__,
        error=str(exc),
    )


def _clear_validation_error(metadata_path: str | Path, report_path: Path) -> None:
    _update_validation_job(metadata_path, "metrics_ready", report=str(report_path))
    error_path = Path(metadata_path).expanduser().resolve().parent / "validation_error.json"
    try:
        error_path.unlink(missing_ok=True)
    except OSError:
        pass


def _print_validation_metrics(result: ValidationResult) -> None:
    print(f"[done] validation outputs -> {result.output_dir}")
    print(
        f"[metrics] days={len(result.daily_metrics)} months={len(result.monthly_metrics)}"
    )
    print(f"[metrics] mean_monthly_IC={result.report['monthly_mean_ic']:.6f}")
    print(f"[metrics] mean_monthly_ICIR={result.report['monthly_mean_icir']:.6f}")
    print(f"[metrics] mean_monthly_RankIC={result.report['monthly_mean_rank_ic']:.6f}")


def _candidate_artifacts_dir(candidate_dir: Path, output_subdir: str | None) -> Path:
    if output_subdir:
        return candidate_dir / output_subdir
    return candidate_dir


def validate_tmp_candidates(
    *,
    tmp_root: str | Path = DEFAULT_TMP_ROOT,
    label_path: str | Path | None = None,
    quant_root: Path = QUANT_ROOT,
    raw_root: Path | None = None,
    field_root: Path | None = None,
    max_backtrack_days: int = DEFAULT_MAX_BACKTRACK_DAYS,
    plots: bool = True,
    summary_path: str | Path | None = None,
    force: bool = False,
    output_subdir: str | None = None,
) -> dict[str, Any]:
    """Validate every tmp/001+ candidate, skipping those already validated.

    Per-candidate failures are recorded and do not prevent later candidates
    from being processed. ``output_subdir`` writes reports under each candidate
    (e.g. ``001/h21``) so one-day label_2 artifacts stay in the candidate root.
    """
    tmp_root = Path(tmp_root).expanduser().resolve()
    candidates = discover_tmp_candidates(tmp_root)
    if not candidates:
        raise CandidateValidationError(f"no tmp/001+ candidates found under {tmp_root}")

    results: list[dict[str, Any]] = []
    for candidate_dir in candidates:
        started = time.perf_counter()
        metadata_path = candidate_dir / "metadata.json"
        artifacts_dir = _candidate_artifacts_dir(candidate_dir, output_subdir)
        try:
            if not force and has_complete_validation(
                candidate_dir, artifacts_dir=artifacts_dir
            ):
                result = {
                    "candidate": candidate_dir.name,
                    "status": "skipped",
                    "error": "validation report already exists",
                }
                print(
                    f"[skipped] candidate={candidate_dir.name}: validation report already exists",
                    flush=True,
                )
            else:
                validated = run_validation(
                    metadata_path,
                    output_dir=artifacts_dir,
                    label_path=label_path,
                    quant_root=quant_root,
                    raw_root=raw_root,
                    field_root=field_root,
                    max_backtrack_days=max_backtrack_days,
                    plots=plots,
                )
                _clear_validation_error(
                    metadata_path, validated.output_dir / "validation_report.json"
                )
                result = {
                    "candidate": candidate_dir.name,
                    "status": "ok",
                    "report": str(validated.output_dir / "validation_report.json"),
                    "monthly_mean_ic": validated.report["monthly_mean_ic"],
                    "monthly_mean_icir": validated.report["monthly_mean_icir"],
                    "monthly_mean_rank_ic": validated.report["monthly_mean_rank_ic"],
                }
                print(
                    f"[done] candidate={candidate_dir.name} "
                    f"IC={validated.report['monthly_mean_ic']:.6f} "
                    f"RankIC={validated.report['monthly_mean_rank_ic']:.6f} "
                    f"ICIR={validated.report['monthly_mean_icir']:.6f}",
                    flush=True,
                )
        except Exception as exc:
            _write_validation_error(metadata_path, exc)
            result = {
                "candidate": candidate_dir.name,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(
                f"[error] candidate={candidate_dir.name}: {result['error']}",
                flush=True,
            )
        result["seconds"] = round(time.perf_counter() - started, 1)
        results.append(result)

    summary = {
        "tmp_root": str(tmp_root),
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "results": results,
        "counts": {
            status: sum(item["status"] == status for item in results)
            for status in ("ok", "skipped", "error")
        },
    }
    output = Path(summary_path) if summary_path else tmp_root / "validate_batch_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] {output}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate one temporary factor, or every tmp/001+ candidate"
    )
    parser.add_argument(
        "--metadata",
        default=None,
        help="single candidate metadata.json; omit to validate all tmp/001+ candidates",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--label-path", default=None)
    parser.add_argument("--raw-root", default=None)
    parser.add_argument("--field-root", default=None)
    parser.add_argument("--max-backtrack-days", type=int, default=DEFAULT_MAX_BACKTRACK_DAYS)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--tmp-root",
        default=str(DEFAULT_TMP_ROOT),
        help="temporary candidate root used when --metadata is omitted",
    )
    parser.add_argument(
        "--summary-path",
        default=None,
        help="batch summary JSON path (default: <tmp-root>/validate_batch_summary.json)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run even when a complete validation report already exists",
    )
    parser.add_argument(
        "--output-subdir",
        default=None,
        help="write reports under <candidate>/<subdir> (e.g. h21) so root artifacts stay",
    )
    args = parser.parse_args()
    if args.output_dir and not args.metadata:
        parser.error("--output-dir requires --metadata")
    if args.output_dir and args.output_subdir:
        parser.error("use either --output-dir or --output-subdir, not both")
    if args.summary_path and args.metadata:
        parser.error("--summary-path cannot be used with --metadata")

    raw_root = Path(args.raw_root) if args.raw_root else None
    field_root = Path(args.field_root) if args.field_root else None
    if args.metadata:
        output_dir = args.output_dir
        if args.output_subdir:
            output_dir = str(Path(args.metadata).expanduser().resolve().parent / args.output_subdir)
        try:
            result = run_validation(
                args.metadata,
                output_dir=output_dir,
                label_path=args.label_path,
                raw_root=raw_root,
                field_root=field_root,
                max_backtrack_days=args.max_backtrack_days,
                plots=not args.no_plots,
            )
        except Exception as exc:
            _write_validation_error(args.metadata, exc)
            print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        _clear_validation_error(args.metadata, result.output_dir / "validation_report.json")
        _print_validation_metrics(result)
        return 0

    try:
        summary = validate_tmp_candidates(
            tmp_root=args.tmp_root,
            label_path=args.label_path,
            raw_root=raw_root,
            field_root=field_root,
            max_backtrack_days=args.max_backtrack_days,
            plots=not args.no_plots,
            summary_path=args.summary_path,
            force=args.force,
            output_subdir=args.output_subdir,
        )
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    counts = summary["counts"]
    print(
        f"[batch] ok={counts['ok']} skipped={counts['skipped']} error={counts['error']}"
    )
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
