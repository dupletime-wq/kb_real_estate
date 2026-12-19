"""Policy-rate and CD91 refresh from ECOS, with the checks that keep a stale or broken series from being mistaken for a fresh one.

The overlay (and the Seoul rate signal) hold the last known level forward. A snapshot that stopped in September therefore acts as "no rate
change since" -- indistinguishable from a real unchanged rate unless the *collection date* is tracked separately. This module keeps the two
apart: `known_through` (the last date the source had a value for) versus `last_change` (the last date the level moved), and reports a series
as stale when `known_through` lags the reference date, whether or not the rate itself moved.

The ECOS key is part of the request URL, so every error message is scrubbed before it leaves this module; the key never reaches logs, CSV files
or exceptions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Callable

import pandas as pd

from .hashing import frame_content_hash
from .macro import MACRO_SPECS, fetch_series
from .overlay import RateSeries

STALE_AFTER_DAYS = 10  # a daily series whose last value is older than this (relative to the KB data date) is stale
MAX_PLAUSIBLE_RATE = 15.0
MAX_DAILY_JUMP_PP = 1.5  # an overnight move larger than this in the CD rate is flagged, not silently used
Fetcher = Callable[[object, str], pd.DataFrame]


def redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


@dataclass
class RateStatus:
    series: str
    source: str  # "ECOS" or "snapshot"
    known_through: str | None
    last_change: str | None
    reference_date: str | None
    lag_days: int | None
    stale: bool
    rows: int
    content_hash: str | None
    revised_values: int = 0
    problems: list[str] = field(default_factory=list)
    message: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _change_points(daily: pd.DataFrame) -> pd.DataFrame:
    """[date, value] change points plus a final 'known through' marker row, the format overlay.load_base_rate reads."""
    changes = daily[daily["value"].diff().fillna(1) != 0][["date", "value"]]
    return pd.concat([changes, daily.iloc[[-1]][["date", "value"]]]).drop_duplicates("date", keep="first").reset_index(drop=True)


def validate_daily(daily: pd.DataFrame, name: str, previous: pd.DataFrame | None) -> tuple[list[str], int]:
    """(problems, revised values): duplicate or unsorted dates, implausible levels / units, large jumps, and past values that changed."""
    problems: list[str] = []
    if daily.empty:
        return ["no data returned"], 0
    if daily["date"].duplicated().any():
        problems.append(f"duplicate dates ({int(daily['date'].duplicated().sum())})")
    if not daily["date"].is_monotonic_increasing:
        problems.append("dates are not sorted")
    if (daily["value"] < 0).any() or (daily["value"] > MAX_PLAUSIBLE_RATE).any():
        problems.append(f"values outside 0-{MAX_PLAUSIBLE_RATE} (a unit error such as basis points or a ratio?)")
    jumps = daily["value"].diff().abs()
    if (jumps > MAX_DAILY_JUMP_PP).any():
        problems.append(f"overnight move above {MAX_DAILY_JUMP_PP} pp on {int((jumps > MAX_DAILY_JUMP_PP).sum())} day(s)")
    revised = 0
    if previous is not None and not previous.empty:
        merged = previous.merge(daily, on="date", how="inner", suffixes=("_old", "_new"))
        revised = int(((merged["value_old"] - merged["value_new"]).abs() > 1e-9).sum()) if not merged.empty else 0
        if len(daily) and daily["date"].max() < previous["date"].max():
            problems.append("the new series ends earlier than the bundled snapshot")
    return problems, revised


FATAL_PREFIXES = ("no data", "duplicate dates", "dates are not sorted", "values outside")


def refresh_series(
    name: str, api_key: str | None, reference_date: pd.Timestamp, fetch: Fetcher = fetch_series, retries: int = 4, sleep: Callable[[float], None] = time.sleep,
) -> tuple[RateSeries, RateStatus, pd.DataFrame]:
    """One series ("base_rate" or "cd91"). Falls back to the bundled snapshot (and says so) without a key, when ECOS keeps failing or when the
    returned series fails validation. Returns (series, status, the daily or change-point frame behind it)."""
    from .overlay import load_base_rate, load_cd91

    snapshot = load_base_rate(None) if name == "base_rate" else load_cd91(None)
    problems: list[str] = []
    message = ""
    daily = None
    if api_key:
        last_error = ""
        for attempt in range(retries):
            try:
                daily = fetch(MACRO_SPECS[name], api_key)
                break
            except Exception as exc:  # noqa: BLE001 - network and API errors are retried, then reported without the key
                last_error = redact(f"{type(exc).__name__}: {exc}", api_key)
                if attempt < retries - 1:
                    sleep(min(2.0 * 2**attempt, 30.0))
        if daily is None:
            problems.append(f"ECOS request failed after {retries} attempts: {last_error[:200]}")
            message = "ECOS 수집 실패: 저장소 스냅샷을 사용합니다 (최신 금리가 반영되지 않았을 수 있음)"
    else:
        message = "ECOS_API_KEY 없음: 저장소 스냅샷을 사용합니다"
    revised = 0
    if daily is not None:
        daily = daily[["date", "value"]].sort_values("date").reset_index(drop=True)
        previous = snapshot.frame if name == "cd91" else None
        found, revised = validate_daily(daily, name, previous)
        problems += found
        if any(p.startswith(FATAL_PREFIXES) for p in found):
            problems.append("the ECOS series failed validation and was not used; the bundled snapshot is used instead")
            message = "ECOS 자료 검증 실패: 저장소 스냅샷을 사용합니다"
            daily = None
    if daily is None:
        series, source, frame = snapshot, "snapshot", snapshot.frame
        known = pd.Timestamp(snapshot.known_through)
        if name == "base_rate":  # the snapshot is change points plus a final "known through" marker row
            changes = frame.iloc[:-1]
            last_change = pd.Timestamp(changes["date"].max()) if len(changes) else known
        else:
            last_change = pd.Timestamp(frame.loc[frame["value"].diff().fillna(1) != 0, "date"].max())
    else:
        source, known = "ECOS", pd.Timestamp(daily["date"].max())
        frame = _change_points(daily) if name == "base_rate" else daily
        series = RateSeries(frame.reset_index(drop=True), known, "ECOS")
        last_change = pd.Timestamp(daily.loc[daily["value"].diff().fillna(1) != 0, "date"].max())
    lag = int((pd.Timestamp(reference_date).normalize() - known.normalize()).days)
    stale = lag > STALE_AFTER_DAYS
    if stale:
        message = (message + " · " if message else "") + f"{name} 자료가 기준일보다 {lag}일 오래됨: '변동 없음'이 아니라 '수집되지 않음'입니다"
    status = RateStatus(
        series=name, source=source, known_through=str(known.date()), last_change=str(last_change.date()), reference_date=str(pd.Timestamp(reference_date).date()), lag_days=lag,
        stale=stale, rows=len(frame), content_hash=frame_content_hash(frame), revised_values=revised, problems=problems, message=message or "정상 갱신",
    )
    return series, status, frame


def refresh_rates(api_key: str | None, reference_date: pd.Timestamp, fetch: Fetcher = fetch_series, retries: int = 4, sleep: Callable[[float], None] = time.sleep) -> dict:
    """Both series. {"rate": RateSeries, "cd": RateSeries, "status": {...}, "daily": {...}}; nothing is written to the repository's data files."""
    rate, rs, rd = refresh_series("base_rate", api_key, reference_date, fetch, retries, sleep)
    cd, cs, cdf = refresh_series("cd91", api_key, reference_date, fetch, retries, sleep)
    return {
        "rate": rate, "cd": cd, "daily": {"base_rate": rd, "cd91": cdf},
        "status": {
            "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "key_present": bool(api_key),
            "base_rate": rs.as_dict(), "cd91": cs.as_dict(), "any_stale": rs.stale or cs.stale, "all_from_ecos": rs.source == "ECOS" and cs.source == "ECOS",
        },
    }
