"""Read-only label reconstruction with price provenance; isolated timing sidecars.

No training cutoff or purge policy is applied here. Availability remains unknown
unless an explicit (non-negative) research delay is supplied by the caller.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

try:
    from . import compute_label_2 as cl2
    from . import compute_label_3 as cl3
except ImportError:  # direct script
    import compute_label_2 as cl2
    import compute_label_3 as cl3

TZ = "Asia/Shanghai"
KEY = ["label_version", "date", "code"]
TIME_COLUMNS = ["entry_at", "planned_exit_at", "actual_exit_at", "entry_bar_at",
                "exit_bar_at", "label_available_at"]


def checked_calendar(calendar: Sequence[str]) -> list[str]:
    cal = [cl2._day_str(d) for d in calendar]
    if not cal or cal != sorted(set(cal)):
        raise ValueError("calendar must be nonempty, sorted and unique")
    for day in cal:
        pd.to_datetime(day, format="%Y%m%d", errors="raise")
    return cal


def at(day: str, hhmm: int = 1300) -> pd.Timestamp:
    hour, minute = divmod(int(hhmm), 100)
    return pd.Timestamp(f"{day[:4]}-{day[4:6]}-{day[6:]} {hour:02}:{minute:02}", tz=TZ)


def label_2_schedule(dates: Sequence[str], calendar: Sequence[str]) -> pd.DataFrame:
    """Normal dates derived from the calendar, not repeated per security."""
    cal = checked_calendar(calendar)
    rows = []
    for raw in dates:
        day = cl2._day_str(raw)
        if day not in cal:
            raise ValueError(f"execution date absent from calendar: {day}")
        nxt = cl2.next_trade_day(day, cal)
        rows.append({"date": day, "entry_at": at(day),
                     "planned_exit_at": at(nxt) if nxt else pd.NaT,
                     "status": "scheduled" if nxt else "calendar_exhausted"})
    return pd.DataFrame(rows)


class TimingBuilder:
    """Reconstruct prices using existing label rules, with bounded observations."""

    def __init__(self, calendar: Sequence[str], observation_end: str, *,
                 five_m_dir: Path = cl2.FIVE_M_DIR, adj_dir: Path = cl2.ADJ_DIR,
                 skip_adjust: bool = False, availability_delay: str | None = None):
        self.calendar = checked_calendar(calendar)
        self.observation_end = cl2._day_str(observation_end)
        if self.observation_end not in self.calendar:
            raise ValueError("observation_end must be a known trading day")
        self.five_m_dir, self.adj_dir = Path(five_m_dir), Path(adj_dir)
        self.skip_adjust = skip_adjust
        self.delay = None if availability_delay is None else pd.Timedelta(availability_delay)
        if self.delay is not None and (pd.isna(self.delay) or self.delay < pd.Timedelta(0)):
            raise ValueError("availability_delay must be finite and non-negative")
        self.sources: dict[str, dict] = {}
        # Bound memory during multi-date sidecar generation.
        self.day = lru_cache(maxsize=32)(self._day)

    def _record(self, path: Path) -> None:
        key = str(path.resolve())
        if key in self.sources:
            return
        if not path.exists():
            self.sources[key] = {"exists": False}
            return
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        self.sources[key] = {"exists": True, "size": path.stat().st_size,
                             "sha256": digest.hexdigest()}

    def _day(self, day: str) -> pd.DataFrame | None:
        if day > self.observation_end:
            raise ValueError("attempt to read beyond observation_end")
        path = self.five_m_dir / f"sz_daily_{day}.fea"
        self._record(path)
        if not path.exists():
            return None
        obs = cl2.extract_1300_observations_from_path(path)
        obs["adjustment_known"] = True
        if not self.skip_adjust:
            self._record(self.adj_dir / f"sz_daily_{day}.fea")
            adj = cl2.load_adj(day, self.adj_dir)
            obs["adjustment_known"] = adj.reindex(obs.index).notna()
            # Preserve legacy missing-adjustment fallback; expose it, don't change y.
            obs["p_entry"] = cl2.apply_adj(obs["p_entry"], adj)
        return obs

    @staticmethod
    def _times(day: str, obs: pd.Series | None) -> tuple:
        if obs is None or not np.isfinite(obs["p_entry"]) or pd.isna(obs["bar_hhmm"]):
            return pd.NaT, pd.NaT
        hhmm = int(obs["bar_hhmm"])
        # 13:05 open proxies 13:00. Other bars use their end stamp conservatively;
        # do not claim every fallback price was observed at 13:00.
        return at(day, 1300 if hhmm == 1305 else hhmm), at(day, hhmm)

    def build(self, date: str, label: str, *, reference: pd.DataFrame | None = None) -> pd.DataFrame:
        if label not in ("label_2", "label_3"):
            raise ValueError("only label_2 and label_3 are supported")
        date = cl2._day_str(date)
        if date not in self.calendar or date > self.observation_end:
            raise ValueError("execution date must be in observed calendar")
        horizon = 1 if label == "label_2" else 21
        plan = cl3.planned_sell_date(date, self.calendar, horizon)
        buy = self.day(date)
        planned = self.day(plan) if plan and plan <= self.observation_end else None
        ref = None
        if reference is not None:
            ref = reference.copy()
            ref["date"] = ref["date"].map(cl2._day_str)
            ref["code"] = ref["code"].astype(str)
            ref = ref.loc[ref["date"] == date]
            if ref.duplicated(["date", "code"]).any():
                raise ValueError("duplicate reference label keys")
            ref = ref.set_index("code")["y"].astype(float)
        codes = sorted(set([] if buy is None else buy.index) |
                       set([] if planned is None else planned.index) |
                       set([] if ref is None else ref.index))
        if not codes:
            # A day-level audit row belongs in the manifest, not a fake security key.
            raise ValueError(f"{date}: no identifiable codes; entry source missing or empty")
        buy_px = pd.Series(dtype=float) if buy is None else buy["p_entry"]
        need = [c for c in codes if np.isfinite(buy_px.get(c, np.nan)) and buy_px[c] > 0]
        observed_cal = [d for d in self.calendar if d <= self.observation_end]
        price_cache = {}

        def get_px(day):
            obs = self.day(day)
            return None if obs is None else obs["p_entry"]

        if label == "label_3" and planned is not None:
            exits = cl3.find_sell_prices(price_cache, observed_cal, date, need,
                                         horizon=21, get_px=get_px, return_dates=True).reindex(codes)
        else:
            prices = pd.Series(np.nan, index=codes)
            if planned is not None:
                prices.loc[need] = planned["p_entry"].reindex(need)
            exits = pd.DataFrame({"p_sell": prices, "actual_exit_date":
                                  [plan if np.isfinite(v) and v > 0 else None for v in prices]})
        y = cl2.build_y(buy_px.reindex(codes), exits["p_sell"]).set_index("code")["y"]
        rows = []
        for code in codes:
            b = None if buy is None or code not in buy.index else buy.loc[code]
            exit_date = exits.at[code, "actual_exit_date"]
            sell = self.day(exit_date).loc[code] if pd.notna(exit_date) else None
            entry_at, entry_bar = self._times(date, b)
            exit_at, exit_bar = self._times(exit_date, sell) if sell is not None else (pd.NaT, pd.NaT)
            gap = False
            if plan and plan <= self.observation_end:
                end = exit_date if pd.notna(exit_date) else self.observation_end
                inspected = [plan] if label == "label_2" else [d for d in observed_cal if plan <= d <= end]
                gap = any(self.day(d) is None for d in inspected)
            adjustment_known = bool(b is not None and b["adjustment_known"] and
                                    sell is not None and sell["adjustment_known"])
            if buy is None:
                status = "missing_entry_source"
            elif pd.isna(entry_at):
                status = "invalid_entry_price"
            elif plan is None:
                status = "calendar_exhausted"
            elif plan > self.observation_end:
                status = "pending"
            elif planned is None:
                status = "missing_exit_source"
            elif pd.isna(exit_at):
                status = "source_gap" if gap else "no_exit_price"
            elif gap:
                status = "realized_with_source_gap"
            elif not adjustment_known:
                status = "realized_with_adjustment_fallback"
            else:
                status = "realized_extended" if exit_date != plan else "realized"
            reliable = status in ("realized", "realized_extended")
            value_match = None
            if ref is not None:
                value_match = bool(code in ref.index and (
                    (pd.isna(y[code]) and pd.isna(ref[code])) or
                    (np.isfinite(y[code]) and np.isfinite(ref[code]) and
                     np.isclose(y[code], ref[code], atol=1e-12, rtol=1e-12))))
                reliable = reliable and value_match
            available = exit_bar + self.delay if reliable and self.delay is not None else pd.NaT
            rows.append({"label_version": label + "_price_ratio_v1", "date": date, "code": code,
                         "entry_at": entry_at, "planned_exit_at": at(plan) if plan else pd.NaT,
                         "actual_exit_at": exit_at, "entry_bar_at": entry_bar, "exit_bar_at": exit_bar,
                         "label_available_at": available,
                         "availability_basis": "unknown" if self.delay is None else "assumed_bar_end_plus_delay",
                         "status": status, "timing_reliable": reliable,
                         "adjustment_known": adjustment_known, "source_gap": gap,
                         "entry_fallback": bool(b is not None and b["fallback"]),
                         "exit_fallback": bool(sell is not None and sell["fallback"]),
                         "y_reconstructed": y[code], "y_reference": ref.get(code, np.nan) if ref is not None else np.nan,
                         "reference_checked": ref is not None,
                         "value_match": value_match, "observation_end": self.observation_end})
        out = pd.DataFrame(rows)
        for column in TIME_COLUMNS:
            out[column] = pd.to_datetime(out[column], utc=True).dt.tz_convert(TZ)
        return validate_timing(out)


def validate_timing(frame: pd.DataFrame) -> pd.DataFrame:
    required = set(KEY + TIME_COLUMNS + ["timing_reliable", "reference_checked", "value_match",
                                        "y_reconstructed", "y_reference", "status", "observation_end", "availability_basis"])
    if missing := required - set(frame.columns):
        raise ValueError(f"timing missing columns: {sorted(missing)}")
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("timing keys must be non-null and unique")
    for column in TIME_COLUMNS:
        if not isinstance(frame[column].dtype, pd.DatetimeTZDtype):
            raise ValueError(f"{column} must carry a timezone")
    known = frame["label_available_at"].notna()
    if (known & (frame["actual_exit_at"].isna() | ~frame["timing_reliable"] |
                 (frame["label_available_at"] < frame["actual_exit_at"]) |
                 (frame["label_available_at"] < frame["exit_bar_at"]))).any():
        raise ValueError("invalid availability timestamp")
    reliable = frame["timing_reliable"]
    if (reliable & (frame["entry_at"].isna() | frame["actual_exit_at"].isna() |
                    (frame["actual_exit_at"] < frame["entry_at"]) |
                    (frame["actual_exit_at"] < frame["planned_exit_at"]) |
                    ~np.isfinite(frame["y_reconstructed"]) |
                    (frame["reference_checked"] & ~frame["value_match"].fillna(False).astype(bool)))).any():
        raise ValueError("unreliable label marked reliable")
    return frame


def read_timing(path: Path, *, require_available: bool = False) -> pd.DataFrame:
    frame = validate_timing(cl2._read_table(Path(path)).to_pandas())
    if require_available:
        finite = np.isfinite(frame["y_reconstructed"]) | np.isfinite(frame["y_reference"])
        verified = frame["reference_checked"] & frame["value_match"].fillna(False).astype(bool)
        if (finite & (~frame["timing_reliable"] | ~verified | frame["label_available_at"].isna())).any():
            raise ValueError("finite labels without verified timing/availability; cannot train by default")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=["label_2", "label_3"], required=True)
    parser.add_argument("--dates", nargs="+", required=True, help="explicit execution dates; no implicit full-history run")
    parser.add_argument("--observation-end", required=True, help="last observed trading day (inclusive)")
    parser.add_argument("--out-dir", type=Path, required=True, help="new isolated directory; must not exist")
    parser.add_argument("--calendar", type=Path, default=cl2.CALENDAR_PATH)
    parser.add_argument("--five-m-dir", type=Path, default=cl2.FIVE_M_DIR)
    parser.add_argument("--adj-dir", type=Path, default=cl2.ADJ_DIR)
    parser.add_argument("--skip-adjust", action="store_true")
    parser.add_argument("--reference", type=Path, help="existing date,code,y long table for value reconciliation")
    parser.add_argument("--availability-delay", help="explicit research assumption after selected bar end; default unknown")
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("out-dir already exists; refusing to overwrite")
    builder = TimingBuilder(json.loads(args.calendar.read_text())["dates"], args.observation_end,
                            five_m_dir=args.five_m_dir, adj_dir=args.adj_dir,
                            skip_adjust=args.skip_adjust, availability_delay=args.availability_delay)
    reference = None if args.reference is None else cl2._read_table(args.reference).to_pandas()
    for code_path in (Path(__file__), Path(cl2.__file__), Path(cl3.__file__)):
        builder._record(code_path)
    builder._record(args.calendar)
    if args.reference is not None:
        builder._record(args.reference)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "label": args.label, "dates": args.dates,
                "observation_end": builder.observation_end, "skip_adjust": args.skip_adjust,
                "availability_delay": args.availability_delay, "timezone": TZ,
                "status": "incomplete", "outputs": [], "errors": []}
    try:
        for date in args.dates:
            frame = builder.build(date, args.label, reference=reference)
            path = args.out_dir / f"{cl2._day_str(date)}.fea"
            if path.exists():
                raise ValueError(f"duplicate output date: {date}")
            cl2.write_fea(frame, path)
            manifest["outputs"].append({"file": path.name, "rows": len(frame),
                                        "statuses": frame["status"].value_counts().to_dict(),
                                        "mismatches": int((frame["value_match"] == False).sum())})
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["errors"].append(str(exc))
        raise
    finally:
        manifest["sources"] = builder.sources
        (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
