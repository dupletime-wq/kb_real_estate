"""Forward-test candidate "short-momentum": the 13- and 26-week sale forecasts of non-Seoul city / gu series, nudged toward their 4-week trend.

`m = log(P[t] / P[t-4]) * horizon / 4` (both prices actually observed and positive), `pred = 0.85 * v8 pred + 0.15 * m`. Where `m` cannot be
computed the v8 value is kept. A post-step on an existing `EngineFit` (no model is trained); the intervals are not touched.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .engine import EngineFit
from .kb_panel import KBPanel, seoul_region_keys

HORIZONS = (13, 26)
TREND_WEEKS = 4
WEIGHT = 0.15
LEVELS = ("city", "gu")
APPLIED = "applied"
FALLBACK = "v8_fallback:no_signal"


def scope(kb: KBPanel) -> set[str]:
    """Series with hierarchy level city or gu, Seoul excluded."""
    level = kb.hierarchy["level"]
    return set(level.index[level.isin(LEVELS)]) - seoul_region_keys(kb.hierarchy)


def _log_observed(kb: KBPanel) -> pd.DataFrame:
    price = kb.sale.where(kb.sale > 0)
    if kb.observed is not None:
        price = price.where(kb.observed["sale"].reindex(index=price.index, columns=price.columns).fillna(False).astype(bool))
    return np.log(price)


def apply_short_momentum(fit: EngineFit, kb: KBPanel, horizons=HORIZONS) -> EngineFit:
    """Return the fit with corrected `pred` for the in-scope series; adds `rp_adjustment` (change of `pred`, log units) and `rp_status`."""
    logp = _log_observed(kb)
    trend = (logp - logp.shift(TREND_WEEKS)).stack()  # NaN unless both ends are observed; stack() drops them
    names = scope(kb)
    predictions = dict(fit.predictions)
    for h in horizons:
        if h not in fit.anchors:
            continue
        df = fit.predictions[h].copy()
        inside = np.asarray(df.index.get_level_values("region").isin(names))
        m = trend.reindex(df.index).to_numpy() * h / TREND_WEEKS
        ok = inside & np.isfinite(m) & df["pred"].notna().to_numpy()
        new = np.where(ok, (1 - WEIGHT) * df["pred"].to_numpy() + WEIGHT * np.where(ok, m, 0.0), df["pred"].to_numpy())
        if "pred_raw" not in df:
            df["pred_raw"] = df["pred"]
        df["rp_adjustment"] = new - df["pred"].to_numpy()
        df["rp_status"] = np.where(ok, APPLIED, np.where(inside, FALLBACK, ""))
        df["pred"] = new
        predictions[h] = df
    spec = {"horizons": list(horizons), "trend_weeks": TREND_WEEKS, "weight": WEIGHT, "levels": list(LEVELS), "seoul_excluded": True}
    return dataclasses.replace(fit, predictions=predictions, settings={**fit.settings, "short_momentum": spec})
