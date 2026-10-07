"""Execution-time prices and order-book state shared by research accounts.

The stored 13:05 bar open remains the existing proxy for a 13:00 execution
price. Only that exact bar is used. A quote can authorize an order only when
its exchange timestamp is at or before 13:00 and no more than 60 seconds old.
These timestamps do not establish when the vendor delivered historical data.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Iterator, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

QUANT_ROOT = Path(__file__).resolve().parents[2]
CALENDAR_PATH = QUANT_ROOT / "label" / "meta" / "trade_calendar.json"
TICK_DIR = QUANT_ROOT / "data" / "raw_data" / "tick" / "fea"
FIVE_M_DIR = QUANT_ROOT / "data" / "raw_data" / "5m" / "fea"
ADJ_DIR = QUANT_ROOT / "data" / "raw_data" / "adj_factor" / "fea"
PROTOCOL = "execution_snapshot_1300_v1"
MAX_QUOTE_AGE_SECONDS = 60
TICK_COLUMNS = (
    "symbol", "created_at", "price", "pre_close", "high_limited",
    "low_limited", "a1", "a1_v", "b1", "b1_v",
)
SNAPSHOT_COLUMNS = (
    "price", "adjusted_price", "adj_factor", "pre_close", "high_limit",
    "low_limit", "ask_amount", "bid_amount", "quote_time", "quote_known",
    "quote_age_seconds", "quote_source", "quote_price",
)


def _day_str(value: object) -> str:
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y%m%d")
    return str(value).replace("-", "").replace("/", "")[:8]


def _to_code(symbol: object) -> str:
    text = str(symbol).strip()
    upper = text.upper()
    if upper.startswith("SZSE.") or text.lower().startswith("sz."):
        return "sz." + text.split(".", 1)[1]
    if upper.startswith("SHSE.") or text.lower().startswith("sh."):
        return "sh." + text.split(".", 1)[1]
    digits = "".join(ch for ch in text if ch.isdigit())[-6:]
    return f"sz.{digits}"


def _time_us(day: str, hhmm: str) -> int:
    return int(pd.Timestamp(f"{day} {hhmm}", tz="Asia/Shanghai").value // 1000)


def _projected_batches(path: Path, columns: tuple[str, ...]) -> Iterator[pa.RecordBatch]:
    """Project IPC columns while decoding each batch, rather than a whole day."""
    with pa.memory_map(str(path), "r") as source:
        schema = ipc.open_file(source).schema
        missing = [column for column in columns if column not in schema.names]
        if missing:
            raise ValueError(f"{path} missing columns {missing}")
        selected = [schema.get_field_index(column) for column in columns]
        reader = ipc.open_file(source, options=ipc.IpcReadOptions(included_fields=selected))
        for index in range(reader.num_record_batches):
            yield reader.get_batch(index)


def _timestamp_us(batch: pa.RecordBatch) -> np.ndarray:
    column = batch.column(batch.schema.get_field_index("created_at"))
    if not pa.types.is_timestamp(column.type) or column.type.tz is None:
        raise ValueError("created_at must be a timezone-aware exchange timestamp")
    return column.cast(pa.timestamp("us", tz=column.type.tz)).cast(pa.int64()).to_numpy(
        zero_copy_only=False
    )


def _last_per_symbol(table: pa.Table) -> pa.Table:
    if not table.num_rows:
        return table
    symbols = table["symbol"].combine_chunks().to_numpy(zero_copy_only=False)
    stamps = table["created_at"].cast(pa.int64()).combine_chunks().to_numpy(zero_copy_only=False)
    # Actual daily files are already ordered; do not sort millions of ticks
    # again. Check that invariant and retain a sort for arbitrary inputs.
    same = symbols[1:] == symbols[:-1]
    sorted_symbols = bool(np.all(symbols[1:] >= symbols[:-1]))
    sorted_times = bool(np.all(~same | (stamps[1:] >= stamps[:-1])))
    if sorted_symbols and sorted_times:
        ordered = table
    else:
        ordered = table.sort_by([("symbol", "ascending"), ("created_at", "ascending")])
        symbols = ordered["symbol"].combine_chunks().to_numpy(zero_copy_only=False)
    indices = np.flatnonzero(np.append(symbols[1:] != symbols[:-1], True))
    return ordered.take(pa.array(indices))


def _book_amount(price: pd.Series, volume: pd.Series) -> pd.Series:
    price = pd.to_numeric(price, errors="coerce").astype(float)
    volume = pd.to_numeric(volume, errors="coerce").astype(float)
    valid = np.isfinite(price) & np.isfinite(volume) & (price >= 0) & (volume >= 0)
    # A known zero is an empty side; a missing or invalid field stays unknown.
    return (price * volume).where(valid)


class ExecutionPriceStore:
    """Read once per day and share an in-memory snapshot across capital tiers."""

    protocol = PROTOCOL
    quote_max_age_seconds = MAX_QUOTE_AGE_SECONDS

    def __init__(
        self,
        calendar_path: Path | str = CALENDAR_PATH,
        tick_dir: Path | str = TICK_DIR,
        five_m_dir: Path | str = FIVE_M_DIR,
        adj_dir: Path | str = ADJ_DIR,
        *,
        quote_max_age_seconds: int = MAX_QUOTE_AGE_SECONDS,
    ) -> None:
        self.calendar_path = Path(calendar_path)
        self.tick_dir = Path(tick_dir)
        self.five_m_dir = Path(five_m_dir)
        self.adj_dir = Path(adj_dir)
        payload = json.loads(self.calendar_path.read_text(encoding="utf-8"))
        self.calendar = sorted(set(_day_str(value) for value in payload["dates"]))
        if quote_max_age_seconds < 0:
            raise ValueError("quote_max_age_seconds must be nonnegative")
        self.quote_max_age_seconds = int(quote_max_age_seconds)
        self._cache: dict[str, pd.DataFrame] = {}
        self._lock = Lock()
        self.source_limits = {
            "quote_max_age_seconds": self.quote_max_age_seconds,
            "bar_price_proxy": "exact 13:05 bar open; no later-bar fallback",
            "quote_cutoff": "latest exchange timestamp at or before 13:00",
            "arrival_history_available": False,
            "adjustment_arrival_history_available": False,
            "corporate_action_cash_share_ledger_available": False,
            "missing_adjustment_rows": 0,
            "stale_quote_rows": 0,
            "missing_limit_rows": 0,
            "morning_source_days": 0,
        }

    def _tick_path(self, day: str) -> tuple[Path, str]:
        for kind in ("daily", "morning"):
            path = self.tick_dir / f"sz_{kind}_{day}.fea"
            if path.exists():
                return path, kind
        raise FileNotFoundError(
            f"whole-day tick source missing: {day}; not inferred to be suspension"
        )

    def _read_book(self, day: str, path: Path, source: str) -> pd.DataFrame:
        start = _time_us(day, "00:00:00")
        cutoff = _time_us(day, "13:00:00")
        chunks = []
        for batch in _projected_batches(path, TICK_COLUMNS):
            stamp = _timestamp_us(batch)
            keep = np.isfinite(stamp) & (stamp >= start) & (stamp <= cutoff)
            if keep.any():
                table = pa.Table.from_batches([batch]).filter(pa.array(keep))
                chunks.append(_last_per_symbol(table))
        if not chunks:
            return pd.DataFrame(index=pd.Index([], name="code"))
        frame = _last_per_symbol(pa.concat_tables(chunks)).to_pandas()
        frame["code"] = frame["symbol"].map(_to_code)
        frame = frame.drop_duplicates("code", keep="last").set_index("code")
        stamp = pd.to_datetime(frame["created_at"], utc=True).dt.tz_convert("Asia/Shanghai")
        age = (pd.Timestamp(f"{day} 13:00:00", tz="Asia/Shanghai") - stamp).dt.total_seconds()
        out = pd.DataFrame(index=frame.index)
        out["pre_close"] = pd.to_numeric(frame["pre_close"], errors="coerce")
        out["high_limit"] = pd.to_numeric(frame["high_limited"], errors="coerce")
        out["low_limit"] = pd.to_numeric(frame["low_limited"], errors="coerce")
        out["ask_amount"] = _book_amount(frame["a1"], frame["a1_v"])
        out["bid_amount"] = _book_amount(frame["b1"], frame["b1_v"])
        out["quote_time"] = stamp
        out["quote_age_seconds"] = age
        out["quote_known"] = age.between(0, self.quote_max_age_seconds)
        out["quote_source"] = source
        out["quote_price"] = pd.to_numeric(frame["price"], errors="coerce")
        return out

    def _read_prices(self, day: str, path: Path) -> pd.Series:
        target = _time_us(day, "13:05:00")
        chunks = []
        for batch in _projected_batches(path, ("symbol", "created_at", "open")):
            stamp = _timestamp_us(batch)
            keep = stamp == target
            if keep.any():
                chunks.append(pa.Table.from_batches([batch]).filter(pa.array(keep)))
        if not chunks:
            return pd.Series(dtype=float, index=pd.Index([], name="code"), name="price")
        frame = pa.concat_tables(chunks).to_pandas()
        frame["code"] = frame["symbol"].map(_to_code)
        # Duplicated bars are not a license to search forward for another price.
        frame = frame.drop_duplicates("code", keep="first").set_index("code")
        values = pd.to_numeric(frame["open"], errors="coerce").astype(float)
        return values.where(np.isfinite(values) & (values > 0)).rename("price")

    def _read_adjustments(self, day: str) -> pd.Series:
        path = self.adj_dir / f"sz_daily_{day}.fea"
        if not path.exists():
            return pd.Series(dtype=float, index=pd.Index([], name="code"), name="adj_factor")
        chunks = [pa.Table.from_batches([batch]) for batch in _projected_batches(
            path, ("symbol", "adj_factor_bwd_acc")
        )]
        if not chunks:
            return pd.Series(dtype=float, index=pd.Index([], name="code"), name="adj_factor")
        frame = pa.concat_tables(chunks).to_pandas()
        frame["code"] = frame["symbol"].map(_to_code)
        frame = frame.drop_duplicates("code", keep="last").set_index("code")
        values = pd.to_numeric(frame["adj_factor_bwd_acc"], errors="coerce").astype(float)
        return values.where(np.isfinite(values) & (values > 0)).rename("adj_factor")

    def get_snapshot(self, date: str) -> pd.DataFrame:
        day = _day_str(date)
        if day in self._cache:
            return self._cache[day]
        tick_path, source = self._tick_path(day)
        price_path = self.five_m_dir / f"sz_daily_{day}.fea"
        if not price_path.exists():
            raise FileNotFoundError(
                f"whole-day 5m price source missing: {day}; not inferred to be suspension"
            )
        book = self._read_book(day, tick_path, source)
        prices = self._read_prices(day, price_path)
        adjustments = self._read_adjustments(day)
        codes = book.index.union(prices.index).union(adjustments.index).sort_values()
        out = book.reindex(codes)
        out["price"] = prices.reindex(codes)
        out["adj_factor"] = adjustments.reindex(codes)
        out["adjusted_price"] = out["price"] * out["adj_factor"]
        out["quote_known"] = out.get("quote_known", pd.Series(False, index=codes)).eq(True)
        for column in SNAPSHOT_COLUMNS:
            if column not in out.columns:
                out[column] = np.nan
        out = out.loc[:, list(SNAPSHOT_COLUMNS)]
        out.index.name = "code"
        out["buy_reason"] = execution_reasons(out, "buy")
        out["sell_reason"] = execution_reasons(out, "sell")
        out.attrs.update(protocol=PROTOCOL, date=day, quote_source=source,
                         quote_max_age_seconds=self.quote_max_age_seconds)
        valid_price = out["price"].notna()
        with self._lock:
            # Concurrent prefetch submits every date only once. The guard also
            # prevents duplicate diagnostics if another caller raced a read.
            if day not in self._cache:
                self.source_limits["missing_adjustment_rows"] += int((valid_price & out["adj_factor"].isna()).sum())
                self.source_limits["stale_quote_rows"] += int((out["quote_time"].notna() & ~out["quote_known"]).sum())
                self.source_limits["missing_limit_rows"] += int((out["high_limit"].isna() | out["low_limit"].isna()).sum())
                self.source_limits["morning_source_days"] += int(source == "morning")
                self._cache[day] = out
            else:
                out = self._cache[day]
        return out

    def prefetch(self, dates, workers: int = 4) -> None:
        """Read unique days into memory; propagate failures before any backtest."""
        if workers < 1:
            raise ValueError("workers must be positive")
        days = sorted(set(_day_str(day) for day in dates) - self._cache.keys())
        if not days:
            return
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.get_snapshot, day): day for day in days}
            try:
                for future in as_completed(futures):
                    future.result()
                    completed += 1
                    if completed % 20 == 0 or completed == len(days):
                        print(f"[execution] snapshots {completed}/{len(days)}", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


def _number(row: Mapping, key: str) -> float:
    try:
        return float(row.get(key, np.nan))
    except (TypeError, ValueError):
        return float("nan")


def execution_reason(
    row: Mapping,
    side: str,
    *,
    date: str | None = None,
    entry_date: str | None = None,
) -> str:
    """Return an order rejection reason, independently of mark-to-market prices."""
    if side not in ("buy", "sell"):
        raise ValueError(f"invalid execution side: {side}")
    if side == "sell" and date is not None and entry_date is not None:
        if _day_str(date) <= _day_str(entry_date):
            return "t_plus_one"
    price = _number(row, "price")
    if not np.isfinite(price) or price <= 0:
        return "missing_price"
    known = row.get("quote_known", False)
    if pd.isna(known) or not bool(known):
        return "missing_quote"
    high = _number(row, "high_limit")
    low = _number(row, "low_limit")
    if not (np.isfinite(high) and high > 0 and np.isfinite(low) and low > 0 and high >= low):
        return "missing_limit"
    tolerance = 1e-8
    if side == "buy" and price >= high - tolerance:
        return "limit_up"
    if side == "sell" and price <= low + tolerance:
        return "limit_down"
    amount = _number(row, "ask_amount" if side == "buy" else "bid_amount")
    if not np.isfinite(amount):
        return "missing_quote"
    if amount <= 0:
        return "empty_ask" if side == "buy" else "empty_bid"
    return "ok"


def execution_reasons(snapshot: pd.DataFrame, side: str) -> pd.Series:
    """Vectorized eligibility without entry dates; sell callers also enforce T+1."""
    if side not in ("buy", "sell"):
        raise ValueError(f"invalid execution side: {side}")

    def numbers(column: str) -> np.ndarray:
        values = snapshot.get(column, pd.Series(np.nan, index=snapshot.index))
        return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)

    price, high, low = numbers("price"), numbers("high_limit"), numbers("low_limit")
    amount = numbers("ask_amount" if side == "buy" else "bid_amount")
    known = snapshot.get("quote_known", pd.Series(False, index=snapshot.index))
    known = known.fillna(False).to_numpy(dtype=bool)
    valid_limits = np.isfinite(high) & (high > 0) & np.isfinite(low) & (low > 0) & (high >= low)
    at_limit = price >= high - 1e-8 if side == "buy" else price <= low + 1e-8
    values = np.select(
        [~np.isfinite(price) | (price <= 0), ~known, ~valid_limits, at_limit,
         ~np.isfinite(amount), amount <= 0],
        ["missing_price", "missing_quote", "missing_limit",
         "limit_up" if side == "buy" else "limit_down", "missing_quote",
         "empty_ask" if side == "buy" else "empty_bid"],
        default="ok",
    )
    return pd.Series(values, index=snapshot.index, name=f"{side}_reason")
