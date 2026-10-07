"""
独立回测入口。

用法:
  /home/wzw/Quant/fresearch/alphagen/.venv/bin/python \\
    /home/wzw/Quant/mresearch/backtest.py --model MLP_bs5m_v2

输入:
  mresearch/model/{model_name}/{model_name}.pkl   # 预测打分 (date × code)

输出:
  mresearch/results/{model_name}/
    summary.csv
    nav_10w.png / nav_20w.png / nav_100w.png
    nav_all.png
    heatmap_score_label.png → heatmap.png
    daily_10w.pkl / daily_20w.pkl / daily_100w.pkl
    quarterly.csv
    {model_name}_score.csv   # pkl 长表（聚宽 date,code,score）

资金档:
  10万  → 等权买入打分前 5
  20万  → 等权买入打分前 10
  100万 → 等权买入打分前 50

约束:
  label/tradable_mask.fea  （v4 金额表，由 compute_tradable_mask.py 维护）
    列: date, code, can_buy, can_sell
    can_buy / can_sell = 早盘末卖一/买一挂单金额（元）；不可买/卖为 0
  零滑点、零手续费；v4午前金额选候选，执行时点盘口和实际限价决定可买/卖。
  label_2 使用价格账户，不能退出的持仓占资金和名额；标签仅事后评价。
  只读 v4 金额表；旧布尔表及 --rebuild-mask 均拒绝。
  重复运行更新本模型的回测文件；可用 --out-dir 指定其他目录。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from scripts.fea_io import read_fea, write_fea  # noqa: E402
from scripts.research_prices import ResearchPriceStore  # noqa: E402
from scripts.execution import PROTOCOL as EXECUTION_PROTOCOL, execution_reason  # noqa: E402

QUANT_ROOT = Path("/home/wzw/Quant")
MRESEARCH = QUANT_ROOT / "mresearch"
MODEL_ROOT = MRESEARCH / "model"
RESULT_ROOT = MRESEARCH / "results"
DEFAULT_LABEL_PATH = QUANT_ROOT / "label" / "label_2.fea"
LABEL_PATH = DEFAULT_LABEL_PATH
MASK_PATH = QUANT_ROOT / "label" / "tradable_mask.fea"
MASK_META_PATH = MASK_PATH.parent / "tradable_mask_meta.json"
RAW_5M_DIR = QUANT_ROOT / "data" / "raw_data" / "5m" / "fea"
RAW_1D_DIR = QUANT_ROOT / "data" / "raw_data" / "1d" / "fea"
RAW_TICK_DIR = QUANT_ROOT / "data" / "raw_data" / "tick" / "fea"

TEST_START = "20240101"
TEST_END = "20251231"
# 资金档 → (初始资金, 持股数)
CAPITAL_SPECS = {
    "10w": {"capital": 100_000, "top_n": 5},
    "20w": {"capital": 200_000, "top_n": 10},
    "100w": {"capital": 1_000_000, "top_n": 50},
}
MAX_WEIGHT = 0.10  # 文档备用；持股数已由 CAPITAL_SPECS 固定
LIMIT_RATIO_MAIN = 0.10
LIMIT_RATIO_CHINEXT = 0.20
ENTRY_HHMM = "13:05"
MORNING_LAST = "11:30:00"
ASK_PX_COLS = tuple(f"a{i}" for i in range(1, 6))
ASK_VOL_COLS = tuple(f"a{i}_v" for i in range(1, 6))
MASK_RULE_VERSION = 3  # 旧布尔 builder；现行长表为金额 v4
MASK_BOOK_VERSION = 4
RESEARCH_PROTOCOL = "research_selection_v2"
HEATMAP_NBINS = 20
HEATMAP_MIN_STOCKS = 100


def _day_str(x) -> str:
    return str(x).replace("-", "")[:8]


def to_sz_code(symbol: object) -> str:
    text = str(symbol).strip()
    upper = text.upper()
    if upper.startswith("SZSE."):
        return "sz." + text.split(".", 1)[1]
    if text.lower().startswith("sz."):
        return "sz." + text.split(".", 1)[1]
    digits = "".join(ch for ch in text if ch.isdigit())[-6:]
    return f"sz.{digits}"


def to_jq_code(symbol: object) -> str:
    """sz.000001 → 000001.XSHE；sh.600000 → 600000.XSHG。"""
    s = str(symbol).strip()
    if s.startswith(("sz.", "SZ.")):
        return s.split(".")[-1] + ".XSHE"
    if s.startswith(("sh.", "SH.")):
        return s.split(".")[-1] + ".XSHG"
    return s


def scores_panel_to_long(panel: pd.DataFrame) -> pd.DataFrame:
    """宽表 date×code → 长表 date,code,score（与 MLP_74.pkl → MLP_74_score.csv 相同）。"""
    df = panel.copy()
    df.index = df.index.map(lambda x: str(x).replace("-", "").replace("/", "")[:8])
    df.columns = [str(c) for c in df.columns]
    try:
        stacked = df.stack(future_stack=True)
    except TypeError:
        stacked = df.stack(dropna=True)
    else:
        stacked = stacked.dropna()
    if isinstance(stacked, pd.DataFrame):
        stacked = stacked.iloc[:, 0]
    long = stacked.rename("score").reset_index()
    long.columns = ["date", "code", "score"]
    long["code"] = long["code"].map(to_jq_code)
    long["score"] = pd.to_numeric(long["score"], errors="coerce")
    long = long.loc[np.isfinite(long["score"])]
    return long.sort_values(["date", "code"]).reset_index(drop=True)


def export_score_csv(model_name: str, out_dir: Path, scores: Optional[pd.DataFrame] = None) -> Path:
    """Export the requested score window, or the original file for legacy callers."""
    df = scores if scores is not None else pd.read_pickle(resolve_pred_path(model_name))
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expect DataFrame scores, got {type(df)}")
    long = scores_panel_to_long(df)
    out_path = out_dir / f"{model_name}_score.csv"
    long.to_csv(out_path, index=False, float_format="%.7g")
    print(f"[save] score csv → {out_path} rows={len(long)}")
    return out_path


def limit_up_ratio(code: str) -> float:
    """主板 10%，创业板 300/301 为 20%。ST 5% 暂无面板。"""
    c = str(code).lower()
    if c.startswith("sz.300") or c.startswith("sz.301"):
        return LIMIT_RATIO_CHINEXT
    return LIMIT_RATIO_MAIN


def round_to_fen(value: float) -> float:
    """交易所价格最小变动 0.01 元，四舍五入到分。"""
    if value is None or not np.isfinite(value):
        return float("nan")
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def limit_up_price(pre_close: float, ratio: float) -> float:
    """涨停价 = 前收 × (1+幅度)，四舍五入到分。低价股实际涨幅可低于 10%/20%。"""
    if pre_close is None or not np.isfinite(pre_close) or pre_close <= 0:
        return float("nan")
    if ratio is None or not np.isfinite(ratio) or ratio <= 0:
        return float("nan")
    raw = Decimal(str(pre_close)) * (Decimal("1") + Decimal(str(ratio)))
    return float(raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def is_limit_up_price(px: float, pre_close: float, ratio: float) -> bool:
    cap = limit_up_price(pre_close, ratio)
    if not np.isfinite(px) or not np.isfinite(cap):
        return False
    return round_to_fen(px) + 1e-12 >= cap


def is_empty_sell_book(ask_px: Sequence[object], ask_vol: Sequence[object]) -> bool:
    """早盘末快照五档卖价、卖量均为 0。全缺失视为未知，返回 False。"""
    px = [float(x) if x is not None and pd.notna(x) else float("nan") for x in ask_px]
    vol = [float(x) if x is not None and pd.notna(x) else float("nan") for x in ask_vol]
    known = [v for v in px + vol if np.isfinite(v)]
    if not known:
        return False
    return all(v <= 0.0 for v in known)


def resolve_pred_path(model_name: str) -> Path:
    d = MODEL_ROOT / model_name
    candidates = [
        d / f"{model_name}.pkl",
        d / "predicted_ret.pkl",
        d / "predictions.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p
    pkls = sorted(d.glob("*.pkl"))
    # 排除权重 ckpt
    pkls = [p for p in pkls if not p.name.startswith("mdl_para_")]
    if len(pkls) == 1:
        return pkls[0]
    raise FileNotFoundError(
        f"prediction pkl not found under {d}; tried {[c.name for c in candidates]}"
    )


def load_scores(model_name: str) -> pd.DataFrame:
    path = resolve_pred_path(model_name)
    print(f"[load] scores={path}")
    df = pd.read_pickle(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expect DataFrame scores, got {type(df)}")
    df = df.copy()
    df.index = df.index.map(_day_str)
    df = df.sort_index()
    df = df.loc[(df.index >= TEST_START) & (df.index <= TEST_END)]
    return df


def _resolve_label_path(label: Optional[str] = None) -> Path:
    if not label:
        return DEFAULT_LABEL_PATH
    p = Path(label)
    if not p.is_absolute():
        p = QUANT_ROOT / "label" / p
    if p.suffix != ".fea":
        p = p.with_suffix(".fea")
    return p


def load_label_panel(
    start: str = TEST_START,
    end: str = TEST_END,
    label_path: Optional[Path] = None,
) -> pd.DataFrame:
    path = Path(label_path) if label_path is not None else DEFAULT_LABEL_PATH
    print(f"[load] label={path}")
    lab = read_fea(path)
    lab["date"] = lab["date"].map(_day_str)
    lab["code"] = lab["code"].astype(str)
    lab = lab[(lab["date"] >= start) & (lab["date"] <= end)]
    panel = lab.pivot(index="date", columns="code", values="y").sort_index()
    return panel


def _read_mask_meta() -> dict:
    if not MASK_META_PATH.exists():
        return {}
    try:
        return json.loads(MASK_META_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _mask_meta_version() -> int:
    try:
        return int(_read_mask_meta().get("version", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _is_book_amount_mask(mask: pd.DataFrame) -> bool:
    """v4：can_buy 为挂单金额，无旧布尔列。"""
    return "can_buy" in mask.columns and "not_limit_up" not in mask.columns


def can_buy_eligible(s: pd.Series) -> pd.Series:
    """can_buy=0 / False / NA → 不可买；金额>0 或 True → 可买。"""
    if pd.api.types.is_bool_dtype(s) or str(getattr(s.dtype, "name", "")) == "boolean":
        return s.fillna(False).astype(bool)
    num = pd.to_numeric(s, errors="coerce")
    if int(num.notna().sum()) > 0:
        return (num.fillna(0.0) > 0).astype(bool)
    return s.fillna(False).astype(bool)


def _load_mask_long() -> pd.DataFrame:
    print(f"[load] tradable_mask={MASK_PATH}")
    mask = read_fea(MASK_PATH)
    mask["date"] = mask["date"].map(_day_str)
    mask["code"] = mask["code"].astype(str)
    if _is_book_amount_mask(mask):
        buy = pd.to_numeric(mask["can_buy"], errors="coerce")
        print(
            f"[load] can_buy=ask1 amount (yuan); "
            f"buy>0={float((buy.fillna(0.0) > 0).mean()):.2%} "
            f"(skip can_buy=0; no notional cap / fee / slippage)"
        )
    return mask


def load_research_mask() -> pd.DataFrame:
    """Read current book amounts without a label-derived universe or rebuild."""
    if not MASK_PATH.is_file():
        raise FileNotFoundError(
            f"missing tradable mask: {MASK_PATH}; prepare v4 with "
            "label/compute_tradable_mask.py (research backtest never rebuilds it)"
        )
    mask = read_fea(MASK_PATH).copy()
    required = {"date", "code", "can_buy", "can_sell"}
    legacy = {"has_label", "not_limit_up", "not_st"}
    version = _mask_meta_version()
    if (not required.issubset(mask.columns) or legacy.intersection(mask.columns)
            or (version and version != MASK_BOOK_VERSION)):
        raise ValueError("research backtest requires a v4 amount mask; legacy label-derived masks are refused")
    if mask[["date", "code"]].isna().any().any():
        raise ValueError("tradable mask has missing date/code keys")
    mask["date"] = mask["date"].map(_day_str)
    mask["code"] = mask["code"].astype(str)
    if not mask["date"].str.fullmatch(r"\d{8}").all() or mask["code"].str.strip().eq("").any():
        raise ValueError("tradable mask has invalid date/code keys")
    if mask.duplicated(["date", "code"]).any():
        raise ValueError("duplicate tradable mask date/code keys")
    for column in ("can_buy", "can_sell"):
        if pd.api.types.is_bool_dtype(mask[column]):
            raise ValueError("research backtest requires numeric v4 amounts, not boolean flags")
        amount = pd.to_numeric(mask[column], errors="coerce")
        if not np.isfinite(amount.to_numpy(dtype=float)).all() or (amount < 0).any():
            raise ValueError(f"tradable mask {column} must contain finite nonnegative amounts")
        mask[column] = amount
    print(f"[load] research v4 mask={MASK_PATH} rows={len(mask)} (read only)")
    return mask


def _refuse_rebuild_amount_mask() -> None:
    raise RuntimeError(
        "label/tradable_mask.fea 已是金额 v4，禁止 --rebuild-mask "
        "（旧布尔 builder 会覆盖长表）。请用 label/compute_tradable_mask.py 重算。"
    )


def _read_1d_close(path: Path) -> pd.Series:
    df = pd.read_feather(path)
    out = df[["symbol", "close"]].copy()
    out["code"] = out["symbol"].map(to_sz_code)
    return (
        pd.to_numeric(out["close"], errors="coerce")
        .groupby(out["code"])
        .last()
        .rename("pre_close")
    )


def _read_entry_open(path: Path) -> pd.Series:
    df = pd.read_feather(path)
    out = df[["symbol", "open", "created_at"]].copy()
    out["code"] = out["symbol"].map(to_sz_code)
    ts = pd.to_datetime(out["created_at"], utc=True).dt.tz_convert("Asia/Shanghai")
    out["clock"] = ts.dt.strftime("%H:%M")
    part = out.loc[out["clock"] == ENTRY_HHMM].drop_duplicates("code", keep="last")
    return pd.to_numeric(part.set_index("code")["open"], errors="coerce").rename("p_entry")


def _tick_path(date: str) -> Optional[Path]:
    daily = RAW_TICK_DIR / f"sz_daily_{date}.fea"
    if daily.exists():
        return daily
    morning = RAW_TICK_DIR / f"sz_morning_{date}.fea"
    if morning.exists():
        return morning
    return None


def _read_empty_ask(path: Path) -> pd.Series:
    """Last tick with local clock ≤ 11:30:00 (includes lunch-start snapshot)."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    cols = ["symbol", "created_at", *ASK_PX_COLS, *ASK_VOL_COLS]
    with pa.memory_map(str(path), "r") as src:
        table = ipc.open_file(src).read_all().select(cols)
    us = table["created_at"].cast(pa.int64()).to_numpy()
    sec_local = ((us // 1_000_000) + 8 * 3600) % 86400
    morning = sec_local <= 11 * 3600 + 30 * 60
    table = table.filter(pa.array(morning))
    if table.num_rows == 0:
        return pd.Series(dtype=bool)
    sym = table["symbol"].combine_chunks().to_numpy(zero_copy_only=False)
    last_idx = np.flatnonzero(np.append(sym[1:] != sym[:-1], True))
    last = table.take(pa.array(last_idx))
    px = np.column_stack(
        [last[c].to_numpy(zero_copy_only=False) for c in ASK_PX_COLS]
    )
    vol = np.column_stack(
        [last[c].to_numpy(zero_copy_only=False) for c in ASK_VOL_COLS]
    )
    known_any = np.isfinite(px).any(axis=1) | np.isfinite(vol).any(axis=1)
    all_nonpos = (
        np.all(np.nan_to_num(px, nan=0.0) <= 0, axis=1)
        & np.all(np.nan_to_num(vol, nan=0.0) <= 0, axis=1)
    )
    empty = known_any & all_nonpos
    codes = np.array([to_sz_code(x) for x in last["symbol"].to_numpy(zero_copy_only=False)])
    return pd.Series(empty, index=codes, dtype=bool, name="empty_ask")


def _limit_up_flags(pre_close: pd.Series, p_entry: pd.Series, codes: pd.Index) -> pd.Series:
    pre = pre_close.reindex(codes)
    px = p_entry.reindex(codes)
    flags = []
    for code in codes:
        flags.append(
            is_limit_up_price(
                float(px[code]) if pd.notna(px[code]) else float("nan"),
                float(pre[code]) if pd.notna(pre[code]) else float("nan"),
                limit_up_ratio(str(code)),
            )
        )
    return pd.Series(flags, index=codes, dtype=bool)


def build_tradable_mask(
    label_panel: pd.DataFrame,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """
    加载 label/tradable_mask.fea。
    现行 v4：can_buy 为卖一金额（元），0=不可买；由 compute_tradable_mask.py 维护。
    仅当文件不存在时才走旧布尔 v3 builder；force 对金额表直接拒绝。
    """
    if MASK_PATH.exists() and not force:
        return _load_mask_long()
    if force and MASK_PATH.exists():
        if _mask_meta_version() >= MASK_BOOK_VERSION:
            _refuse_rebuild_amount_mask()
        existing = read_fea(MASK_PATH)
        if _is_book_amount_mask(existing):
            _refuse_rebuild_amount_mask()

    print(f"[build] tradable_mask → {MASK_PATH}")
    dates = label_panel.index.astype(str).tolist()
    days_1d = sorted(
        p.stem.replace("sz_daily_", "") for p in RAW_1D_DIR.glob("sz_daily_*.fea")
    )
    prev_day = {days_1d[i]: days_1d[i - 1] for i in range(1, len(days_1d))}
    close_cache: Dict[str, pd.Series] = {}
    missing_tick_days = 0

    records = []
    for date in tqdm(dates, desc="build_mask"):
        y = label_panel.loc[date]
        codes = y.index.astype(str)
        has_label = y.notna()

        pd1 = prev_day.get(date)
        if pd1 is None:
            pre_close = pd.Series(dtype=float)
        else:
            if pd1 not in close_cache:
                close_path = RAW_1D_DIR / f"sz_daily_{pd1}.fea"
                close_cache[pd1] = (
                    _read_1d_close(close_path) if close_path.exists() else pd.Series(dtype=float)
                )
            pre_close = close_cache[pd1]

        entry_path = RAW_5M_DIR / f"sz_daily_{date}.fea"
        p_entry = _read_entry_open(entry_path) if entry_path.exists() else pd.Series(dtype=float)
        price_limit = _limit_up_flags(pre_close, p_entry, codes)

        tick_path = _tick_path(date)
        if tick_path is None:
            missing_tick_days += 1
            empty_ask = pd.Series(False, index=codes)
        else:
            raw_ask = _read_empty_ask(tick_path)
            empty_ask = pd.Series(False, index=codes)
            hit = raw_ask.index.intersection(codes)
            if len(hit):
                empty_ask.loc[hit] = raw_ask.loc[hit].astype(bool).to_numpy()

        limit_up = price_limit | empty_ask
        not_limit_up = ~limit_up
        not_st = pd.Series(True, index=codes)
        can_buy = has_label & not_limit_up & not_st
        part = pd.DataFrame(
            {
                "date": date,
                "code": codes,
                "can_buy": can_buy.to_numpy(),
                "has_label": has_label.to_numpy(),
                "not_limit_up": not_limit_up.to_numpy(),
                "not_st": not_st.to_numpy(),
                "empty_ask": empty_ask.to_numpy(),
            }
        )
        records.append(part)

    mask = pd.concat(records, ignore_index=True)
    MASK_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_fea(mask, MASK_PATH)
    meta = {
        "version": MASK_RULE_VERSION,
        "path": str(MASK_PATH),
        "rules": {
            "has_label": (
                "finite(y) of the label panel used at build; "
                "run() overlays has_label from the current --label"
            ),
            "not_limit_up": (
                "union of (1) 13:05 unadjusted open >= 10%/20% limit price "
                "and (2) last morning tick <=11:30:00 has all ask px/vol = 0; "
                "missing tick is not limit-up"
            ),
            "not_st": "placeholder True; ST 5% seal is covered by empty ask",
        },
        "n_rows": len(mask),
        "can_buy_rate": float(mask["can_buy"].mean()),
        "limit_up_rate": float((~mask["not_limit_up"]).mean()),
        "empty_ask_rate": float(mask["empty_ask"].mean()),
        "missing_tick_days": missing_tick_days,
    }
    MASK_META_PATH.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[save] {MASK_PATH} rows={len(mask)} can_buy_rate={meta['can_buy_rate']:.2%} "
        f"limit_up_rate={meta['limit_up_rate']:.2%} empty_ask_rate={meta['empty_ask_rate']:.2%} "
        f"missing_tick_days={missing_tick_days}"
    )
    return mask


def overlay_has_label(mask: pd.DataFrame, label_panel: pd.DataFrame) -> pd.DataFrame:
    """旧布尔表：按当前 y 重算 has_label/can_buy。金额 v4 原样返回。"""
    if _is_book_amount_mask(mask):
        return mask
    y = (
        label_panel.stack(future_stack=True)
        .rename("y")
        .rename_axis(index=["date", "code"])
        .reset_index()
    )
    y["date"] = y["date"].map(_day_str)
    y["code"] = y["code"].astype(str)
    y["has_label"] = np.isfinite(pd.to_numeric(y["y"], errors="coerce"))
    keep = [c for c in mask.columns if c not in ("has_label", "can_buy")]
    out = mask[keep].merge(y[["date", "code", "has_label"]], on=["date", "code"], how="left")
    out["has_label"] = out["has_label"].fillna(False).astype(bool)
    out["can_buy"] = out["has_label"] & out["not_limit_up"] & out["not_st"]
    return out


def mask_to_panel(mask: pd.DataFrame) -> pd.DataFrame:
    tmp = mask[["date", "code"]].copy()
    tmp["can_buy"] = can_buy_eligible(mask["can_buy"])
    return tmp.pivot(index="date", columns="code", values="can_buy").sort_index().astype(bool)


def top_n_for_capital(capital: float, max_weight: float = MAX_WEIGHT) -> int:
    """兼容旧接口；优先查 CAPITAL_SPECS。"""
    for spec in CAPITAL_SPECS.values():
        if spec["capital"] == capital:
            return int(spec["top_n"])
    return max(1, int(math.ceil(1.0 / max_weight)))


def _normalize_panel(panel: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"{name} must be a DataFrame")
    out = panel.copy()
    out.index = out.index.map(_day_str)
    out.columns = out.columns.astype(str)
    if out.index.has_duplicates or out.columns.has_duplicates:
        raise ValueError(f"duplicate {name} date/code keys")
    return out.sort_index()


def _finite_numbers(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    return numeric.where(np.isfinite(numeric))


def _select_for_day(
    scores: pd.Series, can_buy: pd.Series, top_n: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Selection has no access to evaluation labels."""
    scores = _finite_numbers(scores).dropna().sort_index()
    amount = _finite_numbers(can_buy.reindex(scores.index))
    known = amount.notna() & amount.ge(0)
    candidates = pd.DataFrame({"score": scores, "can_buy": amount})
    candidates = candidates.loc[known & amount.gt(0)]
    # Stable score sorting with code order as the deterministic tie breaker.
    pick = candidates.sort_values("score", ascending=False, kind="mergesort").head(top_n).copy()
    pick["rank"] = np.arange(1, len(pick) + 1)
    pick["weight"] = 1.0 / len(pick) if len(pick) else np.nan
    return candidates, pick, len(scores), int((~known).sum())


def _return_status(label: pd.DataFrame, date: str, code: str, value: float) -> str:
    if date not in label.index:
        return "missing_label_date"
    if code not in label.columns:
        return "missing_label_code"
    if pd.isna(label.at[date, code]):
        return "missing_label_value"
    return "available" if np.isfinite(value) else "nonfinite_label"


def backtest_one(
    scores: pd.DataFrame,
    label: pd.DataFrame,
    can_buy: pd.DataFrame,
    capital: float,
    top_n: Optional[int] = None,
    *,
    holdings_out: Optional[List[dict]] = None,
) -> Tuple[pd.DataFrame, dict]:
    n_hold = top_n if top_n is not None else top_n_for_capital(capital)
    if n_hold < 1 or int(n_hold) != n_hold or not np.isfinite(capital) or capital <= 0:
        raise ValueError("capital and top_n must be positive (top_n an integer)")
    scores = _normalize_panel(scores, "scores")
    label = _normalize_panel(label, "label")
    can_buy = _normalize_panel(can_buy, "can_buy")
    dates = scores.index.tolist()
    missing_mask_dates = scores.index.difference(can_buy.index)
    if len(missing_mask_dates):
        raise ValueError(f"missing whole-day can_buy data: {missing_mask_dates.tolist()}")

    rows = []
    for date in dates:
        candidates, pick, n_predicted, n_missing_mask = _select_for_day(
            scores.loc[date], can_buy.loc[date], int(n_hold),
        )
        if n_predicted and n_missing_mask == n_predicted:
            raise ValueError(f"missing whole-day can_buy data for scored codes: {date}")
        # No current book record means no purchase of that code. It cannot
        # invalidate a portfolio selected from the known, positive-amount pool.
        decision_complete = n_predicted > 0
        # Label alignment occurs only after holdings and initial weights are fixed.
        y = _finite_numbers(label.reindex(index=[date], columns=scores.columns).iloc[0])
        candidate_y = y.reindex(candidates.index)
        ic_valid = candidate_y.notna()
        n_ic = int(ic_valid.sum())
        ic_scores, ic_y = candidates.loc[ic_valid, "score"], candidate_y.loc[ic_valid]
        ic = (float(ic_scores.corr(ic_y))
              if n_ic >= 3 and ic_scores.nunique() > 1 and ic_y.nunique() > 1 else np.nan)
        pick["ret"] = y.reindex(pick.index)
        available = pick["ret"].notna()
        n_available = int(available.sum())
        missing_weight = float(pick.loc[~available, "weight"].sum())
        complete = bool(decision_complete and available.all())
        if not n_predicted:
            status = "no_signal"
        elif pick.empty:
            status = "cash"
        else:
            status = "complete" if complete else "incomplete_return"
        day_ret = (float((pick["ret"] * pick["weight"]).sum()) if complete else np.nan)
        if holdings_out is not None:
            for code, holding in pick.iterrows():
                value = float(holding["ret"])
                holdings_out.append({
                    "date": date, "code": code, "rank": int(holding["rank"]),
                    "score": float(holding["score"]), "can_buy": float(holding["can_buy"]),
                    "weight": float(holding["weight"]), "ret": value,
                    "return_available": bool(np.isfinite(value)),
                    "return_status": _return_status(label, date, code, value),
                })
        n_prediction_evaluable = int(y.reindex(_finite_numbers(scores.loc[date]).dropna().index).notna().sum())
        rows.append({
            "date": date, "daily_return": day_ret, "stk_num": len(pick),
            "ic": ic, "pnl": capital * day_ret, "n_predicted": n_predicted,
            "n_eligible": len(candidates), "mask_missing_count": n_missing_mask,
            "decision_complete": decision_complete,
            "n_prediction_evaluable": n_prediction_evaluable,
            "label_coverage": n_prediction_evaluable / n_predicted if n_predicted else np.nan,
            "n_ic_evaluable": n_ic, "ic_coverage": n_ic / len(candidates) if len(candidates) else np.nan,
            "n_return_available": n_available, "missing_weight": missing_weight,
            "return_coverage": n_available / len(pick) if len(pick) else (1.0 if complete else np.nan),
            "return_complete": complete, "evaluation_status": status,
        })

    columns = ["date", "daily_return", "stk_num", "ic", "pnl", "n_predicted", "n_eligible",
               "mask_missing_count", "decision_complete", "n_prediction_evaluable", "label_coverage",
               "n_ic_evaluable", "ic_coverage", "n_return_available", "missing_weight",
               "return_coverage", "return_complete", "evaluation_status"]
    daily = pd.DataFrame(rows, columns=columns).set_index("date")
    daily.attrs["research_protocol"] = RESEARCH_PROTOCOL
    return _summarize_daily(daily, capital, int(n_hold))


def _summarize_daily(daily: pd.DataFrame, capital: float, n_hold: int) -> Tuple[pd.DataFrame, dict]:
    # An unknown period cannot be skipped or bridged by a later finite return.
    daily["Nav"] = capital * (1.0 + daily["daily_return"].cumsum(skipna=False))
    daily["Nav_compound"] = capital * (1.0 + daily["daily_return"]).cumprod(skipna=False)
    daily["Max_Nav"] = daily["Nav"].cummax(skipna=False)
    daily["drawdown"] = daily["Max_Nav"] - daily["Nav"]
    all_complete = bool(len(daily) and daily["return_complete"].all())
    ann_ret = float(daily["daily_return"].mean() * 250) if all_complete else np.nan
    ann_vol = float(daily["daily_return"].std(ddof=0) * math.sqrt(250)) if all_complete else np.nan
    sharpe = (ann_ret - 0.04) / ann_vol if ann_vol > 0 else np.nan
    incomplete = daily.index[~daily["return_complete"].astype(bool)].tolist()
    dates = daily.index.tolist()
    prefix_days = dates.index(incomplete[0]) if incomplete else len(dates)
    metrics = {
        "capital": capital, "top_n": int(n_hold), "n_days": len(daily),
        "n_complete_days": int(daily["return_complete"].sum()), "n_incomplete_days": len(incomplete),
        "evaluation_complete": all_complete,
        "evaluation_status": "complete" if all_complete else ("incomplete" if len(daily) else "no_predictions"),
        "first_incomplete_date": incomplete[0] if incomplete else None,
        "complete_prefix_days": prefix_days,
        "complete_prefix_end": dates[prefix_days - 1] if prefix_days else None,
        "ann_ret": ann_ret, "ann_vol": ann_vol,
        "max_drawdown": float(daily["drawdown"].max()) if all_complete else np.nan,
        "sharpe_rf4pct": sharpe, "mean_ic": float(daily["ic"].mean()),
        "mean_stk_num": float(daily["stk_num"].mean()),
        "total_pnl_cumsum": float(daily["pnl"].sum()) if all_complete else np.nan,
        "final_nav_cumsum": float(daily["Nav"].iloc[-1]) if all_complete else np.nan,
        "final_nav_compound": float(daily["Nav_compound"].iloc[-1]) if all_complete else np.nan,
        "research_protocol": RESEARCH_PROTOCOL,
    }
    return daily, metrics


def backtest_deferred(
    scores: pd.DataFrame, label: pd.DataFrame, can_buy: pd.DataFrame,
    capital: float, top_n: int, calendar: Sequence[str], get_prices,
    *, get_snapshot=None, positions_out: Optional[List[dict]] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Zero-cost adjusted-return account with execution-time exit restrictions.

    Quotes mark wealth even when an order cannot execute. Unknown individual
    prices carry the last mark provisionally. Labels are diagnostic only.
    """
    scores = _normalize_panel(scores, "scores")
    label = _normalize_panel(label, "label")
    can_buy = _normalize_panel(can_buy, "can_buy")
    if scores.empty:
        return backtest_one(scores, label, can_buy, capital, top_n)
    if get_snapshot is None:
        raise ValueError("execution snapshots are required; prices alone cannot authorize orders")
    if top_n < 1 or int(top_n) != top_n or not np.isfinite(capital) or capital <= 0:
        raise ValueError("capital and top_n must be positive")
    cal = sorted(set(_day_str(d) for d in calendar))
    if len(scores.index.difference(cal)):
        raise ValueError("score dates outside trading calendar")
    timeline = [d for d in cal if scores.index[0] <= d <= scores.index[-1]]
    last_index = cal.index(timeline[-1])
    if last_index + 1 == len(cal):
        raise ValueError("calendar has no next valuation day after requested window")
    terminal = cal[last_index + 1]
    cash = float(capital)
    positions = {}
    rows, delayed_exits = [], []
    skipped_buys, blocked_days = Counter(), Counter()
    for date in timeline + [terminal]:
        state = get_snapshot(date)
        if state.index.has_duplicates:
            raise ValueError(f"duplicate execution codes: {date}")
        quote = _finite_numbers(get_prices(date))
        raw = _finite_numbers(state["price"])
        if not raw.gt(0).any():
            raise ValueError(f"whole-day price data unavailable: {date}; not inferred to be suspension")
        if not quote.gt(0).any():
            raise ValueError(f"whole-day adjusted price data unavailable: {date}; check adjustment data")
        missing_marks = 0
        for code, pos in positions.items():
            current = quote.get(code, np.nan)
            pos["mark_estimated"] = not (np.isfinite(current) and current > 0)
            if not pos["mark_estimated"]:
                pos["mark"] = float(current)
            else:
                missing_marks += 1
                pos["gap_days"] += 1
        nav_before = cash + sum(pos["units"] * pos["mark"] for pos in positions.values())
        if rows:
            previous = rows[-1]
            previous["daily_return"] = nav_before / previous["nav_after"] - 1.0
            previous["pnl"] = capital * previous["daily_return"]
            previous["return_estimated"] = bool(missing_marks or previous["n_unpriced"])
            previous["next_valuation_date"] = date
            previous["account_nav"] = nav_before
            previous["evaluation_status"] = "estimated_valuation" if previous["return_estimated"] else "complete"
        rejected = Counter()
        for code in list(positions):
            pos = positions[code]
            info = state.loc[code] if code in state.index else {}
            reason = execution_reason(info, "sell", date=date, entry_date=pos["entry_date"])
            if reason == "ok" and pos["mark_estimated"]:
                reason = "missing_adjustment"
            if reason != "ok":
                pos["blocked_days"] += 1
                pos["reasons"][reason] += 1
                pos["last_reason"] = reason
                rejected[reason] += 1
                blocked_days[reason] += 1
                continue
            cash += pos["units"] * float(quote.loc[code])
            if pos["blocked_days"]:
                delayed_exits.append({"code": code, "entry_date": pos["entry_date"],
                                      "actual_exit_date": date, "gap_trading_days": pos["gap_days"],
                                      "deferred_trading_days": pos["blocked_days"],
                                      "blocked_reasons": dict(pos["reasons"])})
            del positions[code]
        if date == terminal:
            break
        sc = scores.loc[date] if date in scores.index else pd.Series(dtype=float)
        finite_score = _finite_numbers(sc).dropna()
        if len(finite_score) and date not in can_buy.index:
            raise ValueError(f"missing whole-day can_buy data: {date}")
        book = can_buy.loc[date] if date in can_buy.index else pd.Series(dtype=float)
        mask_numeric = _finite_numbers(book.reindex(finite_score.index))
        if len(finite_score) and mask_numeric.isna().all():
            raise ValueError(f"missing whole-day can_buy data for scored codes: {date}")
        missing_book = int(mask_numeric.isna().sum())
        potential = finite_score.loc[mask_numeric.gt(0) & ~finite_score.index.isin(positions)]
        if "buy_reason" in state:
            reasons = state["buy_reason"].reindex(potential.index).fillna("missing_price")
        else:
            reasons = pd.Series({code: execution_reason(state.loc[code] if code in state.index else {}, "buy")
                                 for code in potential.index}, dtype=object)
        priced = quote.reindex(potential.index).gt(0)
        reasons.loc[(reasons == "ok") & ~priced] = "missing_adjustment"
        skipped_buys.update(reasons.loc[reasons != "ok"].tolist())
        eligible_score = potential.loc[reasons == "ok"]
        slots = top_n - len(positions)
        candidates, picked, _, _ = _select_for_day(eligible_score, book, max(slots, 1))
        if slots == 0:
            picked = picked.iloc[:0]
        budget = cash / len(picked) if len(picked) else 0.0
        for code in picked.index:
            current = float(quote.loc[code])
            positions[code] = {"units": budget / current, "mark": current,
                               "entry_date": date, "gap_days": 0, "blocked_days": 0,
                               "reasons": Counter(), "last_reason": None, "mark_estimated": False}
            cash -= budget
        if abs(cash) < 1e-8 * capital:
            cash = 0.0
        if cash < 0 or len(positions) > top_n:
            raise ValueError("cash or position limit violated in deferred-exit account")
        if positions_out is not None:
            positions_out.extend({"date": date, "code": code, "entry_date": pos["entry_date"],
                                  "units": pos["units"], "marked_value": pos["units"] * pos["mark"],
                                  "pending": pos["blocked_days"] > 0, "cash": cash,
                                  "mark_estimated": pos["mark_estimated"], "blocked_reason": pos["last_reason"]}
                                 for code, pos in positions.items())
        y = _finite_numbers(label.reindex(index=[date], columns=sc.index).iloc[0])
        ic_y = y.reindex(candidates.index)
        paired = ic_y.notna()
        n_ic = int(paired.sum())
        ic_sc = candidates.loc[paired, "score"]
        ic_y = ic_y.loc[paired]
        ic = float(ic_sc.corr(ic_y)) if n_ic >= 3 and ic_sc.nunique() > 1 and ic_y.nunique() > 1 else np.nan
        n_label = int(y.reindex(finite_score.index).notna().sum())
        rows.append({"date": date, "daily_return": np.nan, "pnl": np.nan,
                     "stk_num": len(positions), "ic": ic, "n_predicted": len(finite_score),
                     "n_eligible": len(candidates), "mask_missing_count": missing_book,
                     "n_execution_rejected_buys": int((reasons != "ok").sum()),
                     "decision_complete": True, "n_prediction_evaluable": n_label,
                     "label_coverage": n_label / len(finite_score) if len(finite_score) else np.nan,
                     "n_ic_evaluable": n_ic, "ic_coverage": n_ic / len(candidates) if len(candidates) else np.nan,
                     "n_return_available": sum(not pos["mark_estimated"] for pos in positions.values()),
                     "return_coverage": 1.0, "missing_weight": 0.0, "return_complete": True,
                     "cash": cash, "nav_before": nav_before, "nav_after": nav_before,
                     "n_pending": sum(pos["blocked_days"] > 0 for pos in positions.values()),
                     "n_unpriced": sum(pos["mark_estimated"] for pos in positions.values()),
                     "n_blocked_exits": sum(rejected.values()), "blocked_exit_reasons": dict(rejected),
                     "n_new_buys": len(picked), "return_estimated": False})
    daily = pd.DataFrame(rows).set_index("date")
    daily.attrs["research_protocol"] = RESEARCH_PROTOCOL
    daily, metrics = _summarize_daily(daily, capital, top_n)
    if not np.allclose(daily["Nav_compound"], daily["account_nav"], rtol=1e-10, atol=1e-8 * capital):
        raise ValueError("deferred-exit account and return series do not reconcile")
    estimates = int(daily["return_estimated"].sum())
    pending = [{"code": code, "entry_date": pos["entry_date"], "last_mark": pos["mark"],
                "marked_value": pos["units"] * pos["mark"], "missing_quote_days": pos["gap_days"],
                "deferred_trading_days": pos["blocked_days"], "blocked_reasons": dict(pos["reasons"]),
                "last_blocked_reason": pos["last_reason"], "mark_estimated": pos["mark_estimated"]}
               for code, pos in positions.items()]
    events = delayed_exits + pending
    event_counts = Counter(reason for event in events for reason in event["blocked_reasons"])
    metrics.update({"return_protocol": "execution_deferred_exit_v1", "execution_protocol": EXECUTION_PROTOCOL,
                    "n_estimated_days": estimates, "valuation_verified": estimates == 0,
                    "n_delayed_exits": len(delayed_exits), "n_final_pending": len(pending),
                    "n_deferred_positions": len(events), "n_deferred_codes": len({event["code"] for event in events}),
                    "n_limit_down_positions": event_counts["limit_down"],
                    "n_empty_bid_positions": event_counts["empty_bid"],
                    "n_missing_price_positions": event_counts["missing_price"],
                    "valuation_end": terminal, "account_liquidated": not pending,
                    "evaluation_complete": estimates == 0,
                    "evaluation_status": "estimated_valuation" if estimates else "complete"})
    daily.attrs["delayed_exits"] = delayed_exits
    daily.attrs["pending_positions"] = pending
    daily.attrs["blocked_exit_days"] = dict(blocked_days)
    daily.attrs["rejected_buy_candidates"] = dict(skipped_buys)
    return daily, metrics


def quarterly_stats(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(daily.index)
    g = daily.copy()
    g["quarter"] = [f"{d.year}Q{d.quarter}" for d in idx]
    rows = []
    for quarter, group in g.groupby("quarter", sort=True):
        complete = bool(group["return_complete"].all())
        estimates = int(group["return_estimated"].sum()) if "return_estimated" in group else 0
        rows.append({
            "quarter": quarter, "n_days": len(group),
            "n_complete_days": int(group["return_complete"].sum()),
            "evaluation_complete": complete and estimates == 0,
            "n_estimated_days": estimates,
            "mean_ret": float(group["daily_return"].mean()) if complete else np.nan,
            "sum_ret": float(group["daily_return"].sum()) if complete else np.nan,
            "mean_ic": float(group["ic"].mean()), "mean_stk": float(group["stk_num"].mean()),
        })
    return pd.DataFrame(rows)


def save_nav_png(
    daily: pd.DataFrame,
    path: Path,
    *,
    title: str,
    capital: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if daily.empty or "Nav" not in daily.columns or capital <= 0:
        return
    x = pd.to_datetime(daily.index)
    nav_ratio = daily["Nav"] / capital
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=120)
    ax.plot(x, nav_ratio, label="Nav (cumsum)", color="#1f4e79", lw=1.6)
    if "Nav_compound" in daily.columns:
        ax.plot(
            x,
            daily["Nav_compound"] / capital,
            label="Nav (compound)",
            color="#c45911",
            lw=1.2,
            alpha=0.85,
        )
    ax.axhline(1.0, color="#888888", ls="--", lw=0.8, label="1.0")
    ax.set_title(title)
    ax.set_xlabel("date")
    ax.set_ylabel("NAV / capital")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, format="png")
    plt.close(fig)


def save_nav_all_png(
    navs: Dict[str, pd.DataFrame],
    path: Path,
    *,
    model_name: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if not navs:
        return
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=120)
    colors = {"10w": "#1f4e79", "20w": "#2e7d32", "100w": "#c45911"}
    for tag, daily in navs.items():
        if daily.empty:
            continue
        # 归一化到 1，便于同图比较
        nav = daily["Nav"] / float(CAPITAL_SPECS[tag]["capital"])
        ax.plot(
            pd.to_datetime(daily.index),
            nav,
            label=f"{tag} (top{CAPITAL_SPECS[tag]['top_n']})",
            color=colors.get(tag, None),
            lw=1.5,
        )
    ax.axhline(1.0, color="#888888", ls="--", lw=0.8)
    ax.set_title(f"{model_name} normalized NAV")
    ax.set_xlabel("date")
    ax.set_ylabel("NAV / capital")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, format="png")
    plt.close(fig)


def _rank_scale(x: np.ndarray) -> np.ndarray:
    """截面排名并线性缩放到 [-1, 1]，NaN 保留。"""
    out = np.full_like(x, np.nan, dtype=float)
    mask = ~np.isnan(x)
    n = int(mask.sum())
    if n < 2:
        return out
    order = np.argsort(np.argsort(x[mask]))
    out[mask] = order / (n - 1) * 2.0 - 1.0
    return out


def save_score_label_heatmap(
    scores: pd.DataFrame,
    label: pd.DataFrame,
    out_dir: Path,
    *,
    model_name: str,
    nbins: int = HEATMAP_NBINS,
    min_stocks: int = HEATMAP_MIN_STOCKS,
    evaluation_out: Optional[dict] = None,
) -> Path:
    """
    score vs label 截面 rank-rank 密度 lift 热力图。
    输出 results/{model}/heatmap.png
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    common_dates = scores.index.intersection(label.index)
    common_stocks = scores.columns.intersection(label.columns)
    score = scores.loc[common_dates, common_stocks]
    lab = label.loc[common_dates, common_stocks]

    edges = np.linspace(-1, 1, nbins + 1)
    acc = np.zeros((nbins, nbins), dtype=float)
    n_days = 0
    for d in common_dates:
        s = score.loc[d].to_numpy(dtype=float)
        y = lab.loc[d].to_numpy(dtype=float)
        m = np.isfinite(s) & np.isfinite(y)
        if int(m.sum()) < min_stocks:
            continue
        sr = _rank_scale(s[m])
        yr = _rank_scale(y[m])
        H, _, _ = np.histogram2d(sr, yr, bins=[edges, edges])
        tot = H.sum()
        if tot <= 0:
            continue
        acc += H / tot
        n_days += 1

    print(f"[heatmap] used {n_days} days, bins={nbins}")
    uniform = 1.0 / (nbins * nbins)
    lift = acc / n_days / uniform - 1.0 if n_days else np.full_like(acc, np.nan)
    lift_plot = lift.T
    vmax = float(np.nanpercentile(np.abs(lift_plot), 99)) if n_days else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=120)
    im = ax.imshow(
        lift_plot,
        origin="lower",
        extent=[-1, 1, -1, 1],
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    step = 2.0 / nbins
    for i in range(nbins):
        for j in range(nbins):
            v = lift[i, j]
            if np.isnan(v):
                continue
            xc = -1 + (i + 0.5) * step
            yc = -1 + (j + 0.5) * step
            col = "white" if abs(v) > vmax * 0.55 else "black"
            ax.text(
                xc,
                yc,
                f"{v * 100:.0f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color=col,
            )
    ax.set_xlabel("score rank  (low -> high)")
    ax.set_ylabel("label rank  (low -> high)")
    ax.set_title(f"{model_name}: binned density lift vs random  (%)" if n_days else
                 f"{model_name}: heatmap unavailable (0 evaluable days)")
    if not n_days:
        ax.text(0.5, 0.5, "No evaluable days", transform=ax.transAxes, ha="center", va="center")
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.axvline(0, color="k", lw=0.6, ls="--")
    ax.text(0.75, -0.9, "bottom-right\n(high score, low ret)", color="k", fontsize=7, ha="center")
    ax.text(0.75, 0.85, "top-right\n(high score, high ret)", color="k", fontsize=7, ha="center")
    fig.colorbar(im, ax=ax, label="density lift vs random  (dens/uniform - 1)")
    fig.tight_layout()
    out = out_dir / "heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    if evaluation_out is not None:
        evaluation_out.update({
            "n_evaluable_days": n_days, "minimum_stocks": min_stocks, "bins": nbins,
            "status": "available" if n_days else "no_evaluable_days",
        })

    # 清理旧文件名
    for legacy in (
        "heatmap_score_label.png",
        "heatmap_score_label_conditional.png",
    ):
        p = out_dir / legacy
        if p.exists():
            p.unlink()

    print(f"[heatmap] saved {out.name}")
    return out


def run(
    model_name: str,
    *,
    rebuild_mask: bool = False,
    label_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    if rebuild_mask:
        raise RuntimeError("研究回测只读v4金额表，禁止 --rebuild-mask；请使用 label/compute_tradable_mask.py")
    out_dir = Path(out_dir) if out_dir is not None else RESULT_ROOT / model_name
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {out_dir}")
    label_path = Path(label_path) if label_path is not None else DEFAULT_LABEL_PATH

    scores = load_scores(model_name)
    label = load_label_panel(label_path=label_path) if label_path.exists() else pd.DataFrame(dtype=float)
    # The current mask supplies eligibility, never the future label panel.
    mask_long = load_research_mask()
    mask_long = mask_long[
        (mask_long["date"] >= TEST_START) & (mask_long["date"] <= TEST_END)
    ]
    can_buy = mask_long.pivot(index="date", columns="code", values="can_buy").sort_index()

    # Validate all capital configurations before creating any result directory.
    prepared = {}
    price_store = ResearchPriceStore() if label_path.stem == "label_2" else None
    if price_store is not None and len(scores) and hasattr(price_store, "prefetch"):
        dates = [date for date in price_store.calendar if scores.index[0] <= date <= scores.index[-1]]
        last = price_store.calendar.index(dates[-1])
        if last + 1 == len(price_store.calendar):
            raise ValueError("calendar has no next valuation day after requested window")
        price_store.prefetch(dates + [price_store.calendar[last + 1]], workers=4)
    for tag, spec in CAPITAL_SPECS.items():
        if price_store is not None:
            daily, metrics = backtest_deferred(
                scores, label, can_buy, spec["capital"], spec["top_n"],
                price_store.calendar, price_store.get_prices, get_snapshot=price_store.get_snapshot,
            )
        else:
            daily, metrics = backtest_one(
                scores, label, can_buy, spec["capital"], top_n=spec["top_n"],
            )
        prepared[tag] = daily, metrics
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    q_frames = []
    navs: Dict[str, pd.DataFrame] = {}
    for tag, spec in CAPITAL_SPECS.items():
        capital = spec["capital"]
        top_n = spec["top_n"]
        daily, metrics = prepared[tag]
        daily.to_pickle(out_dir / f"daily_{tag}.pkl")
        for diagnostic in (f"holdings_{tag}.csv", f"coverage_{tag}.csv"):
            diagnostic_path = out_dir / diagnostic
            if diagnostic_path.is_file():
                diagnostic_path.unlink()
        png_path = out_dir / f"nav_{tag}.png"
        completeness_note = (" | last-quote estimates during delayed exits" if metrics.get("n_estimated_days", 0)
                             else ("" if metrics["evaluation_complete"] else " | incomplete: NAV prefix only"))
        save_nav_png(
            daily,
            png_path,
            title=f"{model_name} | {tag} capital={capital:,} top_n={top_n}{completeness_note}",
            capital=capital,
        )
        navs[tag] = daily
        metrics["model"] = model_name
        metrics["tag"] = tag
        summary_rows.append(metrics)
        q = quarterly_stats(daily)
        if not q.empty:
            q.insert(0, "capital_tag", tag)
            q_frames.append(q)
        print(
            f"[{tag}] capital={capital:,} top_n={metrics['top_n']} "
            f"days={metrics['n_days']} ann_ret={metrics['ann_ret']:.4f} "
            f"maxDD={metrics['max_drawdown']:.4f} sharpe={metrics['sharpe_rf4pct']:.4f} "
            f"IC={metrics['mean_ic']:.4f} → {png_path.name}"
        )

    all_complete = all(metrics["evaluation_complete"] for _, metrics in prepared.values())
    estimated = any(metrics.get("n_estimated_days", 0) for _, metrics in prepared.values())
    title_note = " (last-quote estimated valuations)" if estimated else ("" if all_complete else " (incomplete: NAV prefixes only)")
    save_nav_all_png(navs, out_dir / "nav_all.png", model_name=model_name + title_note)
    heatmap_evaluation = {}
    save_score_label_heatmap(scores, label, out_dir, model_name=model_name, evaluation_out=heatmap_evaluation)
    old_heatmap_status = out_dir / "heatmap_evaluation.json"
    if old_heatmap_status.is_file():
        old_heatmap_status.unlink()

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    quarterly = (pd.concat(q_frames, ignore_index=True) if q_frames else
                 pd.DataFrame(columns=["capital_tag", "quarter", "n_days", "n_complete_days",
                                       "evaluation_complete", "mean_ret", "sum_ret", "mean_ic", "mean_stk"]))
    quarterly.to_csv(out_dir / "quarterly.csv", index=False)
    export_score_csv(model_name, out_dir, scores=scores)

    meta = {
        "model": model_name,
        "research_protocol": RESEARCH_PROTOCOL,
        "prediction_protocol": scores.attrs.get("prediction_protocol", "legacy_or_unknown"),
        "training_timing_verified": bool(scores.attrs.get("training_timing_verified", False)),
        "legacy_predictions_used": scores.attrs.get("prediction_protocol") != "feature_only_v1",
        "pred": str(resolve_pred_path(model_name)),
        "label": str(label_path),
        "tradable_mask": str(MASK_PATH),
        "test_start": TEST_START,
        "test_end": TEST_END,
        "capital_specs": CAPITAL_SPECS,
        "evaluation_complete": all_complete,
        "missing_return_policy": ("blocked execution defers exit and locks capital/slot; only missing prices use provisional last marks"
                                  if price_store is not None else "no substitution, reweighting or zero fill; NAV stops at first gap"),
        "return_protocol": "execution_deferred_exit_v1" if price_store is not None else "label_evaluation_v1",
        "execution_protocol": EXECUTION_PROTOCOL if price_store is not None else None,
        "account_basis": "fractional adjusted-return units; zero fee/slippage; not actual exchange shares",
        "delayed_exits": {tag: daily.attrs.get("delayed_exits", []) for tag, (daily, _) in prepared.items()},
        "pending_positions": {tag: daily.attrs.get("pending_positions", []) for tag, (daily, _) in prepared.items()},
        "blocked_exit_days": {tag: daily.attrs.get("blocked_exit_days", {}) for tag, (daily, _) in prepared.items()},
        "rejected_buy_candidates": {tag: daily.attrs.get("rejected_buy_candidates", {}) for tag, (daily, _) in prepared.items()},
        "price_source_limits": dict(price_store.source_limits) if price_store is not None else {},
        "evaluation_window_policy": "trading calendar between requested score dates and one terminal valuation; never clipped to labels",
        "return_reason_limit": "missing labels do not establish suspension, delisting or maturity",
        "statistics_limit": "initial-capital drawdown and non-daily diagnostic horizons await step6; provisional marks are not verified liquidation values",
        "unsynchronized_callers": ["mresearch/attribution/attribute.py",
                                    "mresearch/attribution/neutral.py", "mresearch/neutralize.py"],
        "nav_plots": [f"nav_{t}.png" for t in CAPITAL_SPECS] + ["nav_all.png"],
        "heatmap_plots": ["heatmap.png"],
        "heatmap_evaluation": heatmap_evaluation,
        "note_st": (
            "tradable_mask v4: can_buy is ask1 notional (yuan); "
            "candidate can_buy>0; execution-time actual limits and fresh book required; "
            "new buys split released cash, zero slippage/fee; no notional cap"
        ),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[save] results → {out_dir}")
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backtest model scores (2024–2025)")
    p.add_argument("--model", required=True, help="model name under mresearch/model/")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: results/{model}; existing backtest files are updated)",
    )
    p.add_argument(
        "--label",
        default=None,
        help="label fea path (default: label/label_2.fea)",
    )
    p.add_argument(
        "--rebuild-mask",
        action="store_true",
        help="已废弃：金额 v4 禁止从此处重建（会覆盖长表）",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run(
        args.model,
        rebuild_mask=args.rebuild_mask,
        label_path=_resolve_label_path(args.label),
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
