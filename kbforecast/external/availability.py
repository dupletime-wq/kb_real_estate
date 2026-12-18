"""When was an external observation actually knowable? Aligning quarterly / monthly data to weekly forecast origins without look-ahead.

A quarterly index for the quarter ending 30 June is not known on 30 June: it is published later. Using the period-end date as the date the value
became available leaks the future into every origin of the publication gap. This module is the single place where observation dates become
availability dates:

  * an actual publication date, when one is known (`published_at`), is used as the availability date;
  * otherwise availability is *assumed* to be the observation date plus a lag in days. The assumption is explicit: it is a parameter, recorded
    with every result, and it is never presented as a reconstruction of what was public at the time;
  * values are carried to the weekly dates by a **backward as-of join**: a weekly origin sees the latest observation whose availability date is on
    or before the origin, never a later one, and never a value interpolated or back-filled from the future.

Statistics over a window of quarters (changes, deviations from a trailing mean, ranks) must be computed on the quarterly series *before* the join,
from observations up to that quarter only; `trailing` helpers below do exactly that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LAG_DAYS = 120  # primary assumption for K-HAI: observed releases came 95-99 days after the quarter end, plus a margin
SENSITIVITY_LAGS = (90, 120, 150)


def quarter_end(period: str) -> pd.Timestamp:
    """'2026Q2' -> 2026-06-30."""
    p = pd.Period(period.upper().replace(" ", ""), freq="Q")
    return p.end_time.normalize()


def available_at(observation_date: pd.Series | pd.DatetimeIndex, lag_days: int, published_at: pd.Series | None = None) -> pd.Series:
    """Availability date per observation: the known publication date where there is one, else observation date + `lag_days`."""
    obs = pd.Series(pd.to_datetime(observation_date))
    assumed = obs + pd.Timedelta(days=int(lag_days))
    if published_at is None:
        return assumed.reset_index(drop=True)
    pub = pd.to_datetime(pd.Series(published_at)).reset_index(drop=True)
    return pub.where(pub.notna(), assumed.reset_index(drop=True))


def asof_weekly(frame: pd.DataFrame, weekly_index: pd.DatetimeIndex, available: str = "available_at", by: str = "region") -> dict[str, pd.DataFrame]:
    """Backward as-of join of a long observation frame onto weekly dates.

    `frame` has one row per (region, observation) with an availability column and numeric feature columns. Returns {region: DataFrame(weekly_index
    x feature columns)}, NaN before the first availability date. A weekly date equal to the availability date sees the observation (it is out that day).
    """
    feature_cols = [c for c in frame.columns if c not in (by, available, "observation_date", "observation_period")]
    out: dict[str, pd.DataFrame] = {}
    ns = "datetime64[ns]"  # merge_asof needs identical datetime resolutions on both sides (pandas 3 keeps whatever each side was built with)
    weeks = pd.DataFrame({"week": pd.DatetimeIndex(weekly_index).astype(ns)}).sort_values("week")
    for region, part in frame.groupby(by):
        right = part.sort_values(available)[[available, *feature_cols]].dropna(subset=[available]).astype({available: ns})
        merged = pd.merge_asof(weeks, right, left_on="week", right_on=available, direction="backward")
        out[region] = merged.set_index("week")[feature_cols].reindex(pd.DatetimeIndex(weekly_index))
    return out


def trailing_stat(values: pd.Series, window: int, kind: str) -> pd.Series:
    """Trailing-window statistic over the observations up to and including each one (never later ones): 'mean', 'std', 'max', 'min', 'rank'.

    `rank` is the percentile of the current value among the last `window` values including itself (needs the full window).
    """
    roll = values.rolling(window, min_periods=window)
    if kind == "mean":
        return roll.mean()
    if kind == "std":
        return roll.std(ddof=1)
    if kind == "max":
        return roll.max()
    if kind == "min":
        return roll.min()
    if kind == "rank":
        return roll.apply(lambda w: float((w <= w[-1]).mean()), raw=True)
    raise ValueError(kind)
