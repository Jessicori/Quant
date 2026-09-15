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
  本回测零滑点、零手续费、可买等权；只过滤 can_buy=0，不截断名义金额。
  无 y 的票仍由 label 缺失剔除。禁止 --rebuild-mask（会按旧布尔逻辑覆盖金额表）。
"""
from __future__ import annotations

import argparse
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
    long = long.dropna(subset=["score"])
    return long.sort_values(["date", "code"]).reset_index(drop=True)


def export_score_csv(model_name: str, out_dir: Path) -> Path:
    """把 model/{name}/{name}.pkl 写成 results/{name}/{name}_score.csv。"""
    src = resolve_pred_path(model_name)
    df = pd.read_pickle(src)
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


def backtest_one(
    scores: pd.DataFrame,
    label: pd.DataFrame,
    can_buy: pd.DataFrame,
    capital: float,
    top_n: Optional[int] = None,
) -> Tuple[pd.DataFrame, dict]:
    n_hold = top_n if top_n is not None else top_n_for_capital(capital)
    dates = sorted(
        set(scores.index.astype(str))
        & set(label.index.astype(str))
        & set(can_buy.index.astype(str))
    )
    rows = []
    for date in dates:
        sc = scores.loc[date]
        y = label.loc[date]
        elig = can_buy.loc[date]
        df = pd.concat(
            [sc.rename("score"), y.rename("ret"), elig.rename("can_buy")],
            axis=1,
        ).dropna(subset=["score", "ret"])
        # can_buy=0 / False / NA → 不可买（金额表与旧布尔表同一过滤）
        df = df[can_buy_eligible(df["can_buy"])]
        if df.empty:
            continue
        pick = df.sort_values("score", ascending=False).head(n_hold)
        if pick.empty:
            continue
        w = 1.0 / len(pick)
        day_ret = float((pick["ret"] * w).sum())
        rows.append(
            {
                "date": date,
                "daily_return": day_ret,
                "stk_num": len(pick),
                "ic": float(df["score"].corr(df["ret"])) if len(df) > 2 else np.nan,
                "pnl": capital * day_ret,
            }
        )

    daily = pd.DataFrame(rows).set_index("date")
    if daily.empty:
        return daily, {"capital": capital, "top_n": n_hold, "n_days": 0}

    daily["Nav"] = capital * (1.0 + daily["daily_return"].cumsum())
    daily["Nav_compound"] = capital * (1.0 + daily["daily_return"]).cumprod()
    daily["Max_Nav"] = daily["Nav"].cummax()
    daily["drawdown"] = daily["Max_Nav"] - daily["Nav"]

    ann_ret = float(daily["daily_return"].mean() * 250)
    ann_vol = float(daily["daily_return"].std(ddof=0) * math.sqrt(250))
    max_dd = float(daily["drawdown"].max())
    sharpe = (ann_ret - 0.04) / ann_vol if ann_vol > 0 else float("nan")
    metrics = {
        "capital": capital,
        "top_n": n_hold,
        "n_days": int(len(daily)),
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "max_drawdown": max_dd,
        "sharpe_rf4pct": sharpe,
        "mean_ic": float(daily["ic"].mean()),
        "mean_stk_num": float(daily["stk_num"].mean()),
        "total_pnl_cumsum": float(daily["pnl"].sum()),
        "final_nav_cumsum": float(daily["Nav"].iloc[-1]),
        "final_nav_compound": float(daily["Nav_compound"].iloc[-1]),
    }
    return daily, metrics


def quarterly_stats(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(daily.index)
    g = daily.copy()
    g["quarter"] = [f"{d.year}Q{d.quarter}" for d in idx]
    out = (
        g.groupby("quarter")
        .agg(
            n_days=("daily_return", "size"),
            mean_ret=("daily_return", "mean"),
            sum_ret=("daily_return", "sum"),
            mean_ic=("ic", "mean"),
            mean_stk=("stk_num", "mean"),
        )
        .reset_index()
    )
    return out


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
        m = (~np.isnan(s)) & (~np.isnan(y))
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
    dens = acc / max(n_days, 1)
    uniform = 1.0 / (nbins * nbins)
    lift = dens / uniform - 1.0
    lift_plot = lift.T
    vmax = float(np.nanpercentile(np.abs(lift_plot), 99))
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
    ax.set_title(f"{model_name}: binned density lift vs random  (%)")
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.axvline(0, color="k", lw=0.6, ls="--")
    ax.text(0.75, -0.9, "bottom-right\n(high score, low ret)", color="k", fontsize=7, ha="center")
    ax.text(0.75, 0.85, "top-right\n(high score, high ret)", color="k", fontsize=7, ha="center")
    fig.colorbar(im, ax=ax, label="density lift vs random  (dens/uniform - 1)")
    fig.tight_layout()
    out = out_dir / "heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)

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
) -> Path:
    out_dir = RESULT_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    label_path = Path(label_path) if label_path is not None else DEFAULT_LABEL_PATH

    scores = load_scores(model_name)
    label = load_label_panel(label_path=label_path)
    # 对齐 codes
    codes = sorted(set(scores.columns.astype(str)) & set(label.columns.astype(str)))
    scores = scores.reindex(columns=codes)
    label = label.reindex(columns=codes)

    mask_long = overlay_has_label(
        build_tradable_mask(label, force=rebuild_mask),
        label,
    )
    # 只保留回测窗
    mask_long = mask_long[
        (mask_long["date"] >= TEST_START) & (mask_long["date"] <= TEST_END)
    ]
    can_buy = (
        mask_to_panel(mask_long)
        .reindex(index=label.index, columns=codes)
        .fillna(False)
    )

    summary_rows = []
    q_frames = []
    navs: Dict[str, pd.DataFrame] = {}
    for tag, spec in CAPITAL_SPECS.items():
        capital = spec["capital"]
        top_n = spec["top_n"]
        daily, metrics = backtest_one(scores, label, can_buy, capital, top_n=top_n)
        daily.to_pickle(out_dir / f"daily_{tag}.pkl")
        # 清掉旧 pkl 净值文件
        old_pkl = out_dir / f"nav_{tag}.pkl"
        if old_pkl.exists():
            old_pkl.unlink()
        png_path = out_dir / f"nav_{tag}.png"
        save_nav_png(
            daily,
            png_path,
            title=f"{model_name} | {tag} capital={capital:,} top_n={top_n}",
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

    save_nav_all_png(navs, out_dir / "nav_all.png", model_name=model_name)
    save_score_label_heatmap(scores, label, out_dir, model_name=model_name)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    if q_frames:
        pd.concat(q_frames, ignore_index=True).to_csv(out_dir / "quarterly.csv", index=False)
    export_score_csv(model_name, out_dir)

    meta = {
        "model": model_name,
        "pred": str(resolve_pred_path(model_name)),
        "label": str(label_path),
        "tradable_mask": str(MASK_PATH),
        "test_start": TEST_START,
        "test_end": TEST_END,
        "capital_specs": CAPITAL_SPECS,
        "nav_plots": [f"nav_{t}.png" for t in CAPITAL_SPECS] + ["nav_all.png"],
        "heatmap_plots": ["heatmap.png"],
        "note_st": (
            "tradable_mask v4: can_buy is ask1 notional (yuan); "
            "skip can_buy=0; equal-weight, zero slippage/fee; no notional cap"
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
    )


if __name__ == "__main__":
    main()
