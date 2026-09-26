#!/usr/bin/env python3
"""对导出的因子宽表做截面中性化。

当前只做市值中性。行业中性留在本脚本后续接入，本轮不计算。

宽表 ``date`` 是执行日。``daily`` 因子在入库时已把源日 T 移到下一交易日，
所以执行日 D 的市值暴露取财务字段源日 D 的上一交易日：

    CSNeutralize(F*, Log(f_mkt_cap_{D-1}))

``CSNeutralize`` 是每个交易日 ``y = a + b·x`` 的 OLS 残差。``y`` 或 ``x``
非有限、当日有效股票 < 2、或 ``x`` 没有截面波动时，残差为 NaN。

输入 ``sz_22_20220101_20251231.fea`` → 输出 ``sz_M22_20220101_20251231.fea``。
列名不改。

Usage:
  python3 /home/wzw/Quant/factors/neutralize_features.py \\
    --src sz_22_20220101_20251231
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather
import torch

QUANT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = Path(__file__).resolve().parent / "features"
ALPHAGEN_ROOT = QUANT_ROOT / "fresearch" / "alphagen"
FIELDS_DIR = QUANT_ROOT / "data" / "fields" / "financial" / "daily_v1" / "daily"
CALENDAR_PATH = QUANT_ROOT / "label" / "meta" / "trade_calendar.json"
if str(ALPHAGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.gp_operators import CSNeutralize  # noqa: E402

_DATE_RE = re.compile(r"^\d{8}$")
_SRC_NAME_RE = re.compile(r"^sz_(\d+)(_.+)\.fea$")
_NEUTRALIZE = CSNeutralize.__new__(CSNeutralize)


def normalize_date(value: object) -> str:
    text = str(value).strip().replace("-", "").replace("/", "")
    if not _DATE_RE.fullmatch(text):
        raise ValueError(f"invalid date: {value!r}; expected YYYYMMDD or YYYY-MM-DD")
    return text


def to_feature_code(value: object) -> str:
    """Map financial field codes ``szse.000001`` onto feature codes ``sz.000001``."""
    text = str(value).strip().lower()
    if text.startswith("szse."):
        digits = text.split(".", 1)[1]
    elif text.startswith("sz."):
        digits = text.split(".", 1)[1]
    else:
        digits = "".join(ch for ch in text if ch.isdigit())[-6:]
    return f"sz.{digits.zfill(6)}"


def size_neutral_filename(filename: str) -> str:
    match = _SRC_NAME_RE.fullmatch(Path(filename).name)
    if match is None:
        raise ValueError(
            f"cannot derive sz_M* name from {filename!r}; "
            "expected sz_{n}_{dates}.fea"
        )
    return f"sz_M{match.group(1)}{match.group(2)}.fea"


def load_trade_dates(path: str | Path) -> list[str]:
    calendar_path = Path(path)
    if not calendar_path.is_file():
        raise FileNotFoundError(f"trade calendar not found: {calendar_path}")
    payload = json.loads(calendar_path.read_text(encoding="utf-8"))
    dates = sorted({normalize_date(value) for value in payload["dates"]})
    if not dates:
        raise ValueError(f"trade calendar has no dates: {calendar_path}")
    return dates


def source_day_by_execution(execution_dates: list[str], trade_dates: list[str]) -> dict[str, str]:
    position = {day: i for i, day in enumerate(trade_dates)}
    mapping: dict[str, str] = {}
    missing: list[str] = []
    for day in execution_dates:
        index = position.get(day)
        if index is None:
            missing.append(day)
            continue
        if index == 0:
            raise ValueError(f"execution date {day} has no previous trading day")
        mapping[day] = trade_dates[index - 1]
    if missing:
        shown = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f" ... (+{len(missing) - 10})"
        raise ValueError(f"execution dates not in trade calendar: {shown}{suffix}")
    return mapping


def load_log_market_cap(
    execution_dates: list[str],
    trade_dates: list[str],
    fields_dir: str | Path,
) -> pd.DataFrame:
    """Log market cap on each execution date, taken from the previous source day."""
    source_of = source_day_by_execution(execution_dates, trade_dates)
    fields_root = Path(fields_dir)
    frames: list[pd.DataFrame] = []
    missing_files: list[str] = []
    for source_day in sorted(set(source_of.values())):
        path = fields_root / f"{source_day}.fea"
        if not path.is_file():
            missing_files.append(source_day)
            continue
        cap = feather.read_table(path, columns=["code", "f_mkt_cap"]).to_pandas()
        cap["code"] = cap["code"].map(to_feature_code)
        cap["f_mkt_cap"] = pd.to_numeric(cap["f_mkt_cap"], errors="coerce")
        cap = cap.dropna(subset=["code"]).drop_duplicates("code", keep="last")
        values = cap["f_mkt_cap"].to_numpy(dtype=np.float64)
        log_mkt = np.full(values.shape, np.nan, dtype=np.float64)
        positive = np.isfinite(values) & (values > 0)
        log_mkt[positive] = np.log(values[positive])
        cap = pd.DataFrame({"code": cap["code"].to_numpy(), "log_mkt": log_mkt})
        exec_days = [day for day, source in source_of.items() if source == source_day]
        for execution_day in exec_days:
            part = cap.copy()
            part.insert(0, "date", execution_day)
            frames.append(part)
    if missing_files:
        shown = ", ".join(missing_files[:10])
        suffix = "" if len(missing_files) <= 10 else f" ... (+{len(missing_files) - 10})"
        raise FileNotFoundError(
            f"missing f_mkt_cap field files for source days: {shown}{suffix}"
        )
    if not frames:
        return pd.DataFrame(columns=["date", "code", "log_mkt"])
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(["date", "code"], keep="last")


def apply_cs_neutralize(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cross-sectional residual via the library ``CSNeutralize`` operator."""
    resid = _NEUTRALIZE._apply(
        torch.as_tensor(y, dtype=torch.float64),
        torch.as_tensor(x, dtype=torch.float64),
    )
    return resid.detach().cpu().numpy()


def neutralize_size(frame: pd.DataFrame, log_mkt: pd.DataFrame) -> pd.DataFrame:
    """Replace every ``F*`` column with its size residual. Other columns stay."""
    if not {"date", "code"}.issubset(frame.columns):
        raise ValueError("feature frame requires date and code")
    factor_columns = [column for column in frame.columns if str(column).startswith("F")]
    if not factor_columns:
        raise ValueError("feature frame has no F* columns")
    out = frame.copy()
    out["date"] = out["date"].map(normalize_date)
    out["code"] = out["code"].map(to_feature_code)
    duplicated = out.duplicated(["date", "code"])
    if duplicated.any():
        raise ValueError("feature frame has duplicate (date, code) rows")

    dates = pd.Index(out["date"].drop_duplicates().sort_values())
    codes = pd.Index(out["code"].drop_duplicates().sort_values())
    date_pos = pd.Series(np.arange(len(dates)), index=dates)
    code_pos = pd.Series(np.arange(len(codes)), index=codes)
    rows = date_pos.loc[out["date"]].to_numpy()
    cols = code_pos.loc[out["code"]].to_numpy()

    exposure = log_mkt.copy()
    exposure["date"] = exposure["date"].map(normalize_date)
    exposure["code"] = exposure["code"].map(to_feature_code)
    aligned = out[["date", "code"]].merge(
        exposure[["date", "code", "log_mkt"]],
        on=["date", "code"],
        how="left",
    )
    if len(aligned) != len(out):
        raise RuntimeError("market-cap join duplicated feature rows")
    x = np.full((len(dates), len(codes)), np.nan, dtype=np.float64)
    x[rows, cols] = aligned["log_mkt"].to_numpy(dtype=np.float64)
    missing = int(np.isnan(x[rows, cols]).sum())
    print(
        f"[size] days={len(dates)} codes={len(codes)} "
        f"rows={len(out)} missing_log_mkt={missing}"
    )

    for column in factor_columns:
        y = np.full((len(dates), len(codes)), np.nan, dtype=np.float64)
        y[rows, cols] = pd.to_numeric(out[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        residual = apply_cs_neutralize(y, x)
        out[column] = residual[rows, cols].astype(np.float32)
        print(f"[size] {column}")
    return out


def resolve_feature_path(value: str) -> Path:
    path = Path(value)
    if path.suffix == "":
        path = path.with_suffix(".fea")
    if path.is_file():
        return path
    candidate = FEATURES_DIR / path.name
    if candidate.is_file():
        return candidate
    return path if path.is_absolute() else candidate


def read_feature(path: Path) -> pd.DataFrame:
    frame = feather.read_table(path).to_pandas()
    frame["date"] = frame["date"].map(normalize_date)
    frame["code"] = frame["code"].astype(str)
    return frame


def write_feature(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_feather(temporary)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Size-neutralize an exported factor feather with CSNeutralize"
    )
    parser.add_argument(
        "--src",
        required=True,
        help="input factors/features/sz_{n}_{dates}.fea (stem or path)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output path; default factors/features/sz_M{n}_{dates}.fea",
    )
    parser.add_argument(
        "--fields-dir",
        default=str(FIELDS_DIR),
        help="financial daily_v1 source-day directory containing f_mkt_cap",
    )
    parser.add_argument(
        "--calendar",
        default=str(CALENDAR_PATH),
        help="trade calendar json; execution date D uses source day D-1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = resolve_feature_path(args.src)
    if not source.is_file():
        raise SystemExit(f"missing source {source}")
    output = (
        Path(args.out)
        if args.out
        else FEATURES_DIR / size_neutral_filename(source.name)
    )
    if args.out and not output.is_absolute():
        output = FEATURES_DIR / output

    print(f"[load] {source}")
    frame = read_feature(source)
    execution_dates = sorted(frame["date"].unique())
    trade_dates = load_trade_dates(args.calendar)
    log_mkt = load_log_market_cap(execution_dates, trade_dates, args.fields_dir)
    neutralized = neutralize_size(frame, log_mkt)
    write_feature(neutralized, output)
    print(
        f"[done] {output} rows={len(neutralized)} "
        f"days={neutralized['date'].nunique()} "
        f"codes={neutralized['code'].nunique()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
