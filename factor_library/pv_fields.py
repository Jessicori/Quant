"""Optional daily inputs for the temporary price-volume candidates.

Turnover uses PIT float A-shares. Limit-up and limit-down days are detected
from unadjusted prices. ``up_limit`` is 1 on a limit-up close, 0 on any other
bar with volume, and empty on a halt. ``one_word`` is 1 on a one-word limit
bar, 0 on any other bar with volume, and empty on a halt. ``turnvol_5m`` is
the sample standard deviation of 5-minute volume divided by the same float
A-shares. ``pv_corr_5m`` is the correlation of 5-minute close and volume.
Announcement returns and the announcement open gap use the three statements'
ACTUAL_ANN_DATE. Missing financial files leave those columns as NaN.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .lowfreq_fields import MINUTE_FEATURES, minute_lowfreq_fields

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TURN_FEATURES = frozenset({"turn", "turn_x"})
_AMPLITUDE_FEATURES = frozenset({"ret_1d_td", "amp_td"})
_LIMIT_UP_FEATURES = frozenset({"up_limit"})
_ONE_WORD_FEATURES = frozenset({"one_word"})
_TURNVOL_FEATURES = frozenset({"turnvol_5m"})
_PV_CORR_FEATURES = frozenset({"pv_corr_5m"})
_AOG_FEATURES = frozenset({"aog"})
_SHARE_CACHE: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
_ANN_CACHE: dict[str, dict[str, np.ndarray]] = {}
_UNADJ_DAY_CACHE: dict[tuple[str, str, str], pd.DataFrame] = {}


def formula_tokens(formula: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(str(formula))}


def _yyyymmdd(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.replace("-", "", regex=False)
    text = text.str.replace("/", "", regex=False)
    return text.str.extract(r"(\d{8})", expand=False)


def _sz_code(stem: str) -> str:
    digits = "".join(ch for ch in stem if ch.isdigit())[-6:]
    return f"sz.{digits}"


def _limit_ratio(codes: list[str], day: str) -> np.ndarray:
    digits = np.array([code.split(".")[-1] for code in codes])
    chinext = np.array([item.startswith(("300", "301")) for item in digits])
    ratio = np.full(len(codes), 0.10, dtype=np.float64)
    if day >= "20200824":
        ratio[chinext] = 0.20
    return ratio


def _daily_trade_flags(
    frames: dict[str, pd.DataFrame],
    codes: list[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per day, boolean masks ``(halt, limit_up, limit_down)``.

    Halt: the stock is absent or volume is not positive. Limit: unadjusted
    close sits on the high (up) or the low (down), and the move from the
    previous unadjusted close is within about one tick of the board limit.
    Main board is 10%. ChiNext (300/301) is 20% on and after 2020-08-24,
    otherwise 10%. ST at 5% and the first five IPO days are not identified.
    The first day in ``frames`` has no previous close, so it is never a limit.
    """
    days = sorted(frames)
    previous: pd.Series | None = None
    flags: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for day in days:
        frame = frames[day]
        close = frame["close"].reindex(codes).to_numpy(dtype=np.float64) if "close" in frame else np.full(len(codes), np.nan)
        high = frame["high"].reindex(codes).to_numpy(dtype=np.float64) if "high" in frame else np.full(len(codes), np.nan)
        low = frame["low"].reindex(codes).to_numpy(dtype=np.float64) if "low" in frame else np.full(len(codes), np.nan)
        volume = frame["volume"].reindex(codes).to_numpy(dtype=np.float64) if "volume" in frame else np.full(len(codes), np.nan)
        listed = np.asarray([code in frame.index for code in codes], dtype=bool)
        halt = (~listed) | ~(np.isfinite(volume) & (volume > 0))
        up = np.zeros(len(codes), dtype=bool)
        down = np.zeros(len(codes), dtype=bool)
        if previous is not None:
            prev = previous.reindex(codes).to_numpy(dtype=np.float64)
            ratio = _limit_ratio(codes, day)
            with np.errstate(divide="ignore", invalid="ignore"):
                ret = close / prev - 1.0
            tol = np.maximum(0.002, 0.012 / np.maximum(prev, 0.01))
            at_high = np.isfinite(close) & np.isfinite(high) & (np.abs(close - high) <= 1e-3)
            at_low = np.isfinite(close) & np.isfinite(low) & (np.abs(close - low) <= 1e-3)
            up = (~halt) & np.isfinite(prev) & (prev > 0) & at_high & (ret >= ratio - tol) & (ret > 0)
            down = (~halt) & np.isfinite(prev) & (prev > 0) & at_low & (ret <= -ratio + tol) & (ret < 0)
        flags[day] = (halt, up, down)
        previous = frame["close"] if "close" in frame else pd.Series(dtype=float)
    return flags


def limit_halt_mask(
    frames: dict[str, pd.DataFrame],
    codes: list[str],
) -> dict[str, np.ndarray]:
    """True where the day is halted or closed at the board limit.

    See ``_daily_trade_flags`` for the limit rule.
    """
    return {
        day: halt | up | down
        for day, (halt, up, down) in _daily_trade_flags(frames, codes).items()
    }


def one_word_values(
    frames: dict[str, pd.DataFrame],
    codes: list[str],
) -> dict[str, np.ndarray]:
    """1 on a one-word limit bar, 0 on any other bar with volume, NaN if halted.

    One-word means the unadjusted open, high, low and close are the same price
    and the close is a limit-up or limit-down under ``_daily_trade_flags``.
    A limit day that still has a range stays 0.
    """
    values: dict[str, np.ndarray] = {}
    for day, (halt, up, down) in _daily_trade_flags(frames, codes).items():
        frame = frames[day]
        column = np.full(len(codes), np.nan, dtype=np.float64)
        needed = ("open", "high", "low", "close")
        if any(name not in frame.columns for name in needed):
            values[day] = column
            continue
        prices = {
            name: frame[name].reindex(codes).to_numpy(dtype=np.float64)
            for name in needed
        }
        flat = np.isfinite(prices["open"])
        for left, right in (("high", "low"), ("open", "close"), ("open", "high")):
            flat = flat & np.isfinite(prices[left]) & np.isfinite(prices[right])
            flat = flat & (np.abs(prices[left] - prices[right]) <= 1e-3)
        traded = ~halt
        column[traded] = 0.0
        column[traded & flat & (up | down)] = 1.0
        values[day] = column
    return values


def limit_up_values(
    frames: dict[str, pd.DataFrame],
    codes: list[str],
) -> dict[str, np.ndarray]:
    """1 on a limit-up close, 0 on any other bar with volume, NaN if halted.

    A halted day has no return to keep or drop, so the momentum product leaves
    it out. Limit-down days stay 0: only limit-up days are removed.
    """
    values: dict[str, np.ndarray] = {}
    for day, (halt, up, _down) in _daily_trade_flags(frames, codes).items():
        column = np.zeros(len(codes), dtype=np.float64)
        column[up] = 1.0
        column[halt] = np.nan
        values[day] = column
    return values


def _share_series(equity_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    key = str(equity_dir.resolve()) if equity_dir.exists() else str(equity_dir)
    cached = _SHARE_CACHE.get(key)
    if cached is not None:
        return cached
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if equity_dir.is_dir():
        for path in sorted(equity_dir.glob("*.parquet")):
            frame = pd.read_parquet(
                path, columns=["ANN_DATE", "CHANGE_DATE", "FLOAT_A_SHARE"]
            )
            frame = frame.dropna(subset=["FLOAT_A_SHARE"])
            if frame.empty:
                continue
            ann = _yyyymmdd(frame["ANN_DATE"].fillna(frame["CHANGE_DATE"]))
            chg = _yyyymmdd(frame["CHANGE_DATE"].fillna(frame["ANN_DATE"]))
            valid = ann.notna() & chg.notna()
            if not valid.any():
                continue
            ann_v = ann[valid].to_numpy()
            chg_v = chg[valid].to_numpy()
            shares = frame.loc[valid, "FLOAT_A_SHARE"].to_numpy(dtype=np.float64) * 10000.0
            effective = np.where(ann_v > chg_v, ann_v, chg_v)
            order = np.argsort(effective, kind="mergesort")
            effective = effective[order]
            shares = shares[order]
            # Same effective date: keep the later row, matching styles.py.
            keep = np.ones(len(effective), dtype=bool)
            keep[:-1] = effective[:-1] != effective[1:]
            effective = effective[keep]
            shares = shares[keep]
            shares = np.where(shares > 0, shares, np.nan)
            series[_sz_code(path.stem)] = (effective.astype(str), shares)
    _SHARE_CACHE[key] = series
    return series


def asof_float_shares(
    equity_dir: Path,
    codes: list[str],
    days: list[str],
) -> np.ndarray:
    """Shares outstanding for float A, in shares, as of each day. Shape (T, S)."""
    series = _share_series(equity_dir)
    out = np.full((len(days), len(codes)), np.nan, dtype=np.float64)
    day_arr = np.array(days, dtype=str)
    for code_i, code in enumerate(codes):
        item = series.get(code)
        if item is None:
            continue
        effective, shares = item
        pos = np.searchsorted(effective, day_arr, side="right") - 1
        valid = pos >= 0
        out[valid, code_i] = shares[pos[valid]]
    return out


def _announcement_dates(financial_root: Path) -> dict[str, np.ndarray]:
    key = str(financial_root.resolve()) if financial_root.exists() else str(financial_root)
    cached = _ANN_CACHE.get(key)
    if cached is not None:
        return cached
    found: dict[str, set[str]] = {}
    for table in ("income", "balance_sheet", "cash_flow"):
        folder = financial_root / "fea" / table
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.parquet")):
            frame = pd.read_parquet(path, columns=["STATEMENT_TYPE", "ACTUAL_ANN_DATE"])
            statement = frame["STATEMENT_TYPE"].astype(str).str.strip()
            dates = _yyyymmdd(frame["ACTUAL_ANN_DATE"])
            keep = (statement == "1") & dates.notna()
            if not keep.any():
                continue
            code = _sz_code(path.stem)
            found.setdefault(code, set()).update(dates[keep].tolist())
    result = {code: np.array(sorted(dates), dtype=str) for code, dates in found.items()}
    _ANN_CACHE[key] = result
    return result


def announcement_returns(
    financial_root: Path,
    codes: list[str],
    days: list[str],
    close: np.ndarray,
) -> np.ndarray:
    """Sticky P(D+1)/P(D-1)-1 after each consolidated announcement.

    D is an ACTUAL_ANN_DATE on income, balance sheet, or cash flow with
    STATEMENT_TYPE 1. D-1 and D+1 are the adjacent trading days in ``days``.
    The return becomes visible on D+1, once that close exists, and stays until
    the next visible announcement. ``close`` is shaped (T, S) and aligned to
    ``days``.
    """
    announcements = _announcement_dates(financial_root)
    out = np.full((len(days), len(codes)), np.nan, dtype=np.float64)
    if not days:
        return out
    day_arr = np.array(days, dtype=str)
    for code_i, code in enumerate(codes):
        dates = announcements.get(code)
        if dates is None or len(dates) == 0:
            continue
        visible_at: list[int] = []
        event_ret: list[float] = []
        closes = close[:, code_i]
        for announcement in dates:
            next_i = int(np.searchsorted(day_arr, announcement, side="right"))
            prev_i = int(np.searchsorted(day_arr, announcement, side="left")) - 1
            if next_i >= len(days) or prev_i < 0:
                continue
            c0 = closes[prev_i]
            c1 = closes[next_i]
            if not np.isfinite(c0) or not np.isfinite(c1) or c0 <= 0:
                continue
            visible_at.append(next_i)
            event_ret.append(c1 / c0 - 1.0)
        if not visible_at:
            continue
        order = np.argsort(np.array(visible_at), kind="mergesort")
        visible = np.array(visible_at, dtype=int)[order]
        rets = np.array(event_ret, dtype=np.float64)[order]
        # Two announcements that become visible on the same session: keep the later one.
        keep = np.ones(len(visible), dtype=bool)
        keep[:-1] = visible[:-1] != visible[1:]
        visible = visible[keep]
        rets = rets[keep]
        pos = np.searchsorted(visible, np.arange(len(days)), side="right") - 1
        valid = pos >= 0
        out[valid, code_i] = rets[pos[valid]]
    return out


def announcement_open_gaps(
    financial_root: Path,
    codes: list[str],
    days: list[str],
    open_: np.ndarray,
    close: np.ndarray,
) -> np.ndarray:
    """Sticky open gap after each consolidated announcement, minus the cross-section.

    ``open_`` and ``close`` are shaped (T, S) and aligned to ``days``. S is the
    first trading day strictly after ACTUAL_ANN_DATE. The stock gap is that
    day's adjusted open over the previous adjusted close, minus the equal-weight
    gap of every finite stock that day. It becomes visible on S and stays until
    the next visible announcement.
    """
    announcements = _announcement_dates(financial_root)
    out = np.full((len(days), len(codes)), np.nan, dtype=np.float64)
    if len(days) < 2:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        overnight = open_[1:] / close[:-1] - 1.0
    good = np.isfinite(overnight) & np.isfinite(close[:-1]) & (close[:-1] > 0)
    overnight = np.where(good, overnight, np.nan)
    market = np.full(len(days), np.nan, dtype=np.float64)
    with np.errstate(all="ignore"):
        market[1:] = np.nanmean(overnight, axis=1)
    day_arr = np.array(days, dtype=str)
    for code_i, code in enumerate(codes):
        dates = announcements.get(code)
        if dates is None or len(dates) == 0:
            continue
        visible_at: list[int] = []
        event_gap: list[float] = []
        for announcement in dates:
            next_i = int(np.searchsorted(day_arr, announcement, side="right"))
            if next_i <= 0 or next_i >= len(days):
                continue
            gap = overnight[next_i - 1, code_i]
            bench = market[next_i]
            if not np.isfinite(gap) or not np.isfinite(bench):
                continue
            visible_at.append(next_i)
            event_gap.append(float(gap - bench))
        if not visible_at:
            continue
        order = np.argsort(np.array(visible_at), kind="mergesort")
        visible = np.array(visible_at, dtype=int)[order]
        gaps = np.array(event_gap, dtype=np.float64)[order]
        keep = np.ones(len(visible), dtype=bool)
        keep[:-1] = visible[:-1] != visible[1:]
        visible = visible[keep]
        gaps = gaps[keep]
        pos = np.searchsorted(visible, np.arange(len(days)), side="right") - 1
        valid = pos >= 0
        out[valid, code_i] = gaps[pos[valid]]
    return out


def _read_unadjusted_frames(
    raw_root: Path,
    availability: str,
    days: list[str],
) -> dict[str, pd.DataFrame]:
    from .validate_candidate import _read_daily_file

    root_key = str(raw_root.resolve())
    frames: dict[str, pd.DataFrame] = {}
    for day in days:
        key = (root_key, availability, day)
        cached = _UNADJ_DAY_CACHE.get(key)
        if cached is None:
            path = raw_root / "1d" / "fea" / f"sz_{availability}_{day}.fea"
            if not path.is_file():
                continue
            cached = _read_daily_file(path)
            _UNADJ_DAY_CACHE[key] = cached
        frames[day] = cached
    return frames


def _column(values: np.ndarray, feature_names: list[str], name: str) -> np.ndarray | None:
    try:
        index = feature_names.index(name)
    except ValueError:
        return None
    return values[:, index, :]


def minute_turnover_std(
    raw_root: Path,
    availability: str,
    days: list[str],
    codes: list[str],
    shares: np.ndarray,
) -> np.ndarray:
    """Sample std of 5-minute turnover. ``shares`` is shaped (days, codes).

    Turnover is bar volume divided by that day's float A shares. A name with
    fewer than two finite bars, or without a positive share count, is empty.
    """
    out = np.full((len(days), len(codes)), np.nan, dtype=np.float64)
    code_index = {code: index for index, code in enumerate(codes)}
    for row, day in enumerate(days):
        path = raw_root / "5m" / "fea" / f"sz_{availability}_{day}.fea"
        if not path.is_file():
            continue
        frame = pd.read_feather(path, columns=["symbol", "volume"])
        symbol = (
            frame["symbol"].astype(str).str.strip().str.lower().str.replace(
                r"^szse\.", "sz.", regex=True
            )
        )
        volume = pd.to_numeric(frame["volume"], errors="coerce")
        grouped = volume.groupby(symbol, sort=False)
        std = grouped.std(ddof=1)
        count = grouped.count()
        std = std.where(count >= 2)
        share_row = shares[row]
        for name, value in std.items():
            column = code_index.get(str(name))
            if column is None or not np.isfinite(value):
                continue
            share = share_row[column]
            if np.isfinite(share) and share > 0:
                out[row, column] = float(value) / share
    return out


def minute_price_volume_corr(
    raw_root: Path,
    availability: str,
    days: list[str],
    codes: list[str],
) -> np.ndarray:
    """Pearson correlation of 5-minute close and volume.

    Bars with volume at or below 0 are dropped. A name with fewer than eight
    remaining bars, or with no variation in price or volume, is empty.
    """
    out = np.full((len(days), len(codes)), np.nan, dtype=np.float64)
    code_index = {code: index for index, code in enumerate(codes)}
    for row, day in enumerate(days):
        path = raw_root / "5m" / "fea" / f"sz_{availability}_{day}.fea"
        if not path.is_file():
            continue
        frame = pd.read_feather(path, columns=["symbol", "close", "volume"])
        symbol = (
            frame["symbol"].astype(str).str.strip().str.lower().str.replace(
                r"^szse\.", "sz.", regex=True
            )
        )
        close = pd.to_numeric(frame["close"], errors="coerce")
        volume = pd.to_numeric(frame["volume"], errors="coerce")
        keep = close.notna() & volume.notna() & (volume > 0)
        grouped_close = close[keep].groupby(symbol[keep], sort=False)
        grouped_volume = volume[keep].groupby(symbol[keep], sort=False)
        count = grouped_close.count()
        enough = count >= 8
        close_std = grouped_close.std(ddof=1)
        volume_std = grouped_volume.std(ddof=1)
        mean_close = grouped_close.mean()
        mean_volume = grouped_volume.mean()
        centered_close = close[keep] - symbol[keep].map(mean_close)
        centered_volume = volume[keep] - symbol[keep].map(mean_volume)
        cov = (centered_close * centered_volume).groupby(symbol[keep], sort=False).sum()
        denom = (count - 1).clip(lower=1) * close_std * volume_std
        corr = cov / denom
        corr = corr.where(enough & (close_std > 0) & (volume_std > 0))
        for name, value in corr.items():
            column = code_index.get(str(name))
            if column is None or not np.isfinite(value):
                continue
            out[row, column] = float(value)
    return out


def extra_pv_features(
    formula: str,
    *,
    days: list[str],
    codes: list[str],
    values: np.ndarray,
    feature_names: list[str],
    raw_root: Path,
    availability: str,
    warmup_padding: int,
) -> dict[str, np.ndarray]:
    """Build turn / tradable-return / announcement columns the formula names."""
    tokens = formula_tokens(formula)
    feature_order = (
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
        *MINUTE_FEATURES,
    )
    needed = [name for name in feature_order if name in tokens]
    if not needed:
        return {}
    out = {
        name: np.full((len(days), len(codes)), np.nan, dtype=np.float32)
        for name in needed
    }
    real_days = days[warmup_padding:]
    if not real_days:
        return out
    raw_slice = slice(warmup_padding, None)
    minute_needed = [name for name in needed if name in MINUTE_FEATURES]
    if minute_needed:
        for name, column in minute_lowfreq_fields(
            raw_root, availability, real_days, codes, minute_needed
        ).items():
            out[name][raw_slice] = column
    wants_trade = bool(
        tokens & (_TURN_FEATURES | _AMPLITUDE_FEATURES | _LIMIT_UP_FEATURES | _ONE_WORD_FEATURES)
    )
    frames: dict[str, pd.DataFrame] = {}
    if wants_trade:
        frames = _read_unadjusted_frames(raw_root, availability, real_days)
    if tokens & _LIMIT_UP_FEATURES:
        up_values = limit_up_values(frames, codes)
        column = np.full((len(real_days), len(codes)), np.nan, dtype=np.float64)
        for row, day in enumerate(real_days):
            values = up_values.get(day)
            if values is not None:
                column[row] = values
        out["up_limit"][raw_slice] = column.astype(np.float32)
    if tokens & _ONE_WORD_FEATURES:
        word_values = one_word_values(frames, codes)
        column = np.full((len(real_days), len(codes)), np.nan, dtype=np.float64)
        for row, day in enumerate(real_days):
            word = word_values.get(day)
            if word is not None:
                column[row] = word
        out["one_word"][raw_slice] = column.astype(np.float32)
    if tokens & _TURNVOL_FEATURES:
        shares = asof_float_shares(
            raw_root / "financial" / "fea" / "equity_structure",
            codes,
            real_days,
        )
        out["turnvol_5m"][raw_slice] = minute_turnover_std(
            raw_root,
            availability,
            real_days,
            codes,
            shares,
        ).astype(np.float32)
    if tokens & _PV_CORR_FEATURES:
        out["pv_corr_5m"][raw_slice] = minute_price_volume_corr(
            raw_root,
            availability,
            real_days,
            codes,
        ).astype(np.float32)
    if wants_trade and tokens & (_TURN_FEATURES | _AMPLITUDE_FEATURES):
        masks = limit_halt_mask(frames, codes)
        volume = np.full((len(real_days), len(codes)), np.nan, dtype=np.float64)
        for row, day in enumerate(real_days):
            frame = frames.get(day)
            if frame is not None and "volume" in frame.columns:
                volume[row] = frame["volume"].reindex(codes).to_numpy(dtype=np.float64)
        halted = np.stack([masks.get(day, np.ones(len(codes), dtype=bool)) for day in real_days])
        if tokens & _TURN_FEATURES:
            shares = asof_float_shares(
                raw_root / "financial" / "fea" / "equity_structure",
                codes,
                real_days,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                turn = volume / shares
            turn[~((shares > 0) & np.isfinite(volume) & (volume > 0))] = np.nan
            turn_x = turn.copy()
            turn_x[halted] = np.nan
            if "turn" in out:
                out["turn"][raw_slice] = turn.astype(np.float32)
            if "turn_x" in out:
                out["turn_x"][raw_slice] = turn_x.astype(np.float32)
        if tokens & _AMPLITUDE_FEATURES:
            ret = _column(values, feature_names, "ret_1d")
            high = _column(values, feature_names, "high")
            low = _column(values, feature_names, "low")
            if ret is not None:
                ret_td = ret[raw_slice].astype(np.float64, copy=True)
                ret_td[halted] = np.nan
                if "ret_1d_td" in out:
                    out["ret_1d_td"][raw_slice] = ret_td.astype(np.float32)
            if high is not None and low is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    amp = high[raw_slice].astype(np.float64) / low[raw_slice].astype(np.float64) - 1.0
                amp[halted] = np.nan
                amp[~np.isfinite(amp)] = np.nan
                if "amp_td" in out:
                    out["amp_td"][raw_slice] = amp.astype(np.float32)
    if "report_ret_2d" in out:
        close = _column(values, feature_names, "close")
        if close is not None:
            report = announcement_returns(
                raw_root / "financial",
                codes,
                real_days,
                close[raw_slice].astype(np.float64),
            )
            out["report_ret_2d"][raw_slice] = report.astype(np.float32)
    if "aog" in out:
        open_ = _column(values, feature_names, "open")
        close = _column(values, feature_names, "close")
        if open_ is not None and close is not None:
            gaps = announcement_open_gaps(
                raw_root / "financial",
                codes,
                real_days,
                open_[raw_slice].astype(np.float64),
                close[raw_slice].astype(np.float64),
            )
            out["aog"][raw_slice] = gaps.astype(np.float32)
    return out
