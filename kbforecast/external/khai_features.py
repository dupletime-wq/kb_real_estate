"""K-HAI features for the forecast panel.

Quarterly statistics are computed **on the quarterly series, from observations up to that quarter only**, and are carried to the weekly origins by
the backward as-of join of `availability.py` (a quarter's value reaches the origins only from its availability date on). A value repeated over the
13 weeks of a quarter is one observation, not 13: candidates that estimate a coefficient from these features either thin the training origins to
non-overlapping ones (second stage) or rely on the ridge shrinkage of the pooled model; the weekly repetition is never presented as sample size.

Definitions (L = K-HAI level of a region; "20q" = the last 20 quarters including the current one; higher L = a heavier burden):
  khai_level L; khai_qoq L/L(-1) - 1; khai_yoy L/L(-4) - 1; khai_change_4q, khai_change_8q  L - L(-4), L - L(-8);
  khai_dev20q L - mean20; khai_z20q (L - mean20)/std20; khai_pct20q share of the last 20 levels <= L;
  khai_dd12q L - max of the last 12 levels (<= 0); khai_recovery12q L - min of the last 12 levels (>= 0);
  khai_gap_national, khai_gap_gyeonggi, khai_gap_incheon  L - L(전국 / 경기 / 인천).
Duplicates removed: HOUSTAT's own quarter-on-quarter series equals khai_qoq up to rounding to one decimal and is not used; khai_yoy and
khai_change_4q measure the same movement in proportional and in index-point terms and are kept as separate candidates, never together in one model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .availability import asof_weekly, available_at, trailing_stat
from .khai import kb_region_map, wide_levels

QUARTERLY_FEATURES = ("khai_level", "khai_qoq", "khai_yoy", "khai_change_4q", "khai_change_8q", "khai_dev20q", "khai_z20q", "khai_pct20q", "khai_dd12q", "khai_recovery12q",
                      "khai_gap_national", "khai_gap_gyeonggi", "khai_gap_incheon")


def quarterly_features(levels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{feature: quarter x region frame} from the quarter x region level matrix. Every value uses the current and earlier quarters only."""
    out: dict[str, pd.DataFrame] = {"khai_level": levels}
    out["khai_qoq"] = levels / levels.shift(1) - 1.0
    out["khai_yoy"] = levels / levels.shift(4) - 1.0
    out["khai_change_4q"] = levels - levels.shift(4)
    out["khai_change_8q"] = levels - levels.shift(8)
    mean20, std20 = levels.apply(lambda s: trailing_stat(s, 20, "mean")), levels.apply(lambda s: trailing_stat(s, 20, "std"))
    out["khai_dev20q"] = levels - mean20
    out["khai_z20q"] = (levels - mean20) / std20
    out["khai_pct20q"] = levels.apply(lambda s: trailing_stat(s, 20, "rank"))
    out["khai_dd12q"] = levels - levels.apply(lambda s: trailing_stat(s, 12, "max"))
    out["khai_recovery12q"] = levels - levels.apply(lambda s: trailing_stat(s, 12, "min"))
    for name, ref in (("khai_gap_national", "전국"), ("khai_gap_gyeonggi", "경기"), ("khai_gap_incheon", "인천")):
        out[name] = levels.sub(levels[ref], axis=0) if ref in levels else levels * np.nan
    return out


def availability_by_quarter(khai_long: pd.DataFrame, lag_days: int) -> pd.Series:
    """Availability date per observation date: the known publication date where there is one, else the observation date plus `lag_days`."""
    q = khai_long.drop_duplicates("observation_date").sort_values("observation_date").set_index("observation_date")
    return pd.Series(available_at(pd.Series(q.index), lag_days, q["published_at"].reset_index(drop=True)).to_numpy(), index=q.index)


def _long_for_asof(features: dict[str, pd.DataFrame], names: list[str], khai_long: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Observation-level frame (region, observation_date, available_at, one column per feature) ready for the as-of join."""
    merged = None
    for name in names:
        wide = features[name].rename_axis(index="observation_date", columns="region")
        part = wide.reset_index().melt(id_vars="observation_date", var_name="region", value_name=name)
        merged = part if merged is None else merged.merge(part, on=["observation_date", "region"], how="outer")
    merged["available_at"] = merged["observation_date"].map(availability_by_quarter(khai_long, lag_days))
    return merged.dropna(subset=["available_at"])


def weekly_from_features(features: dict[str, pd.DataFrame], khai_long: pd.DataFrame, weekly_index: pd.DatetimeIndex, names: list[str], lag_days: int) -> dict[str, pd.DataFrame]:
    """{K-HAI region: weekly frame} for quarter x region feature frames already computed from past-only data; the availability rule is applied here."""
    return asof_weekly(_long_for_asof(features, names, khai_long, lag_days), weekly_index)


def weekly_khai(khai_long: pd.DataFrame, weekly_index: pd.DatetimeIndex, names: list[str], lag_days: int) -> dict[str, pd.DataFrame]:
    """{K-HAI region: weekly frame of the requested features}, with the availability rule applied (known publication date, else `lag_days`)."""
    return weekly_from_features(quarterly_features(wide_levels(khai_long)), khai_long, weekly_index, names, lag_days)


def to_kb_panel_index(per_region: dict[str, pd.DataFrame], hierarchy: pd.DataFrame, index: pd.MultiIndex, names: list[str], prefix: str = "") -> pd.DataFrame:
    """Long frame (date, region) over the feature index: each KB region gets its province's K-HAI features (None-mapped regions stay NaN)."""
    mapping = kb_region_map(hierarchy)
    dates = index.get_level_values("date")
    regions = index.get_level_values("region")
    out = {f"{prefix}{n}": np.full(len(index), np.nan, dtype="float32") for n in names}
    for kb_key, khai_region in mapping.items():
        if khai_region is None or khai_region not in per_region:
            continue
        mask = np.asarray(regions == kb_key)
        if not mask.any():
            continue
        weekly = per_region[khai_region].reindex(dates[mask])
        for n in names:
            out[f"{prefix}{n}"][mask] = weekly[n].to_numpy(dtype="float32")
    return pd.DataFrame(out, index=index)


def khai_residual_features(
    khai_long: pd.DataFrame, price_q: pd.DataFrame, rate_q: pd.Series, min_quarters: int = 16
) -> pd.DataFrame:
    """K6: the part of K-HAI that price momentum and the policy-rate level do not explain, estimated causally.

    For every region, K-HAI(t) is regressed on [4-quarter log price change(t), rate level(t)] by OLS using the quarters strictly **before** t (at least
    `min_quarters`); the residual at t uses those earlier coefficients. `price_q` is a quarter x region frame of log prices at the quarter ends (columns
    named like K-HAI regions), `rate_q` the policy rate at the quarter ends. Returns a quarter x region frame named like the level matrix.
    """
    levels = wide_levels(khai_long)
    out = pd.DataFrame(np.nan, index=levels.index, columns=levels.columns)
    mom = price_q - price_q.shift(4)
    for region in levels.columns:
        if region not in mom:
            continue
        data = pd.concat([levels[region].rename("y"), mom[region].rename("mom"), rate_q.rename("rate")], axis=1).reindex(levels.index)
        for i in range(len(data)):
            row = data.iloc[i]
            hist = data.iloc[:i].dropna()
            if len(hist) < min_quarters or row.isna().any():
                continue
            X = np.column_stack([np.ones(len(hist)), hist["mom"], hist["rate"]])
            beta, *_ = np.linalg.lstsq(X, hist["y"].to_numpy(), rcond=None)
            out.iloc[i, out.columns.get_loc(region)] = row["y"] - float(np.dot([1.0, row["mom"], row["rate"]], beta))
    return out


def build_extra_features(kb, khai_long: pd.DataFrame, feature_index: pd.MultiIndex, names: list[str], lag_days: int, prefix: str = "") -> pd.DataFrame:
    """The frame `fit_engine(extra_features=...)` takes: K-HAI features of each region's province, available only from their availability date."""
    weekly = weekly_khai(khai_long, kb.sale.index, names, lag_days)
    return to_kb_panel_index(weekly, kb.hierarchy, feature_index, names, prefix)


def price_and_rate_quarterly(kb, rate) -> tuple[pd.DataFrame, pd.Series]:
    """Inputs of the K6 residualisation: log sale price at each quarter end per K-HAI region (the province's KB index) and the policy rate then."""
    from .khai import KB_PROVINCE_TO_KHAI

    keys = {"전국": "전국", **{k: v for k, v in KB_PROVINCE_TO_KHAI.items()}}
    quarter_ends = pd.date_range(kb.sale.index.min(), kb.sale.index.max(), freq="QE")
    cols = {}
    for kb_key, region in keys.items():
        if kb_key in kb.sale.columns:
            weekly = np.log(kb.sale[kb_key].where(kb.sale[kb_key] > 0))
            cols[region] = weekly.reindex(weekly.index.union(quarter_ends)).ffill().reindex(quarter_ends)
    price = pd.DataFrame(cols)
    from ..overlay import rate_change_weekly  # noqa: F401  (documenting the rate source: the same as-of level function)
    from ..overlay import _weekly_level

    level = _weekly_level(rate.frame, pd.DatetimeIndex(quarter_ends))
    return price, level
