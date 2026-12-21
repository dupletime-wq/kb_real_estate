"""Forward-test candidate "relative-momentum": Seoul sale 52- and 104-week forecasts corrected by Seoul's 104-week momentum relative to Gyeonggi.

`x = log(Seoul[t] / Seoul[t-104]) - log(Gyeonggi[t] / Gyeonggi[t-104])`, from actually observed positive indices only, not standardised. For each
horizon independently, `beta = sum(x*r) / sum(x*x)` (no intercept, expanding window) where `r[s]` is the mean over the 28 Seoul series of
`actual - v8 final pred` at origin `s`, using origins whose outcome is known at `t` (`s + h weeks <= t`), at least 25 of them. The correction added
to every Seoul series is `clip(0.5 * beta * x, +-0.01)` at 52 weeks and `clip(beta * x, +-0.15)` at 104 weeks (log-return units). A missing signal
or too few origins keeps the v8 value. It is a post-step on the `current` fit, never on a fit already corrected by `relative_price`
(no double correction), and the intervals are not touched.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .engine import EngineFit
from .kb_panel import KBPanel, seoul_region_keys
from .relative_price import APPLIED, FALLBACK, PARTIAL, SPEC as _RP_SPEC

LOOKBACK_WEEKS = 104
MIN_ORIGINS = 25
HORIZONS = {52: (0.5, 0.01), 104: (1.0, 0.15)}  # horizon -> (weight, absolute cap of the correction in log-return units)
NUMERATOR, DENOMINATOR = _RP_SPEC["numerator"], _RP_SPEC["denominator"]


def momentum_signal(kb: KBPanel) -> pd.Series:
    """`x[t]` for every week (NaN unless the four prices involved are observed and positive)."""
    price = kb.sale[[NUMERATOR, DENOMINATOR]].where(kb.sale[[NUMERATOR, DENOMINATOR]] > 0) if {NUMERATOR, DENOMINATOR} <= set(kb.sale.columns) else None
    if price is None:
        return pd.Series(np.nan, index=kb.sale.index, dtype=float)
    if kb.observed is not None:
        seen = kb.observed["sale"].reindex(index=price.index, columns=price.columns).fillna(False).astype(bool)
        price = price.where(seen)
    logp = np.log(price)
    change = logp - logp.shift(LOOKBACK_WEEKS)
    return change[NUMERATOR] - change[DENOMINATOR]


def apply_relative_momentum(fit: EngineFit, kb: KBPanel, min_origins: int = MIN_ORIGINS) -> tuple[EngineFit, dict]:
    """Return (fit with corrected Seoul forecasts at 52 and 104 weeks, diagnostics per horizon).

    Same output columns as the other post-steps: `rp_adjustment` and `rp_status` ("applied" / "v8_fallback:<reason>" on Seoul rows). The live row of
    the diagnostics also says whether today's signal lies outside the range of the signals the slope was learned from (`out_of_range`)."""
    if "relative_price" in fit.settings or "rp_status" in fit.predictions.get(104, pd.DataFrame()).columns or "rp_status" in fit.predictions.get(52, pd.DataFrame()).columns:
        raise ValueError("relative-momentum must be applied to the v8 `current` fit, not to a fit that another candidate already corrected")
    x = momentum_signal(kb)
    seoul = seoul_region_keys(kb.hierarchy)
    predictions, diagnostics = dict(fit.predictions), {}
    for h, (weight, cap) in HORIZONS.items():
        if h not in fit.anchors:
            continue
        df = fit.predictions[h]
        dates = df.index.get_level_values("date")
        is_seoul = np.asarray(df.index.get_level_values("region").isin(seoul))
        resid = (df.loc[is_seoul, "y"] - df.loc[is_seoul, "pred"]).groupby(level="date").mean()  # v8 final pred, one residual per origin
        origins = pd.DatetimeIndex(sorted(dates.unique()))
        r, xs = resid.reindex(origins), x.reindex(origins)
        ok = (r.notna() & xs.notna()).to_numpy()
        cum_xr = np.cumsum(np.where(ok, xs.to_numpy() * r.to_numpy(), 0.0))
        cum_xx = np.cumsum(np.where(ok, xs.to_numpy() ** 2, 0.0))
        cum_n = np.cumsum(ok)
        cum_max = np.maximum.accumulate(np.where(ok, np.abs(xs.to_numpy()), 0.0))
        closed = np.searchsorted(origins.to_numpy(), (origins - pd.Timedelta(weeks=h)).to_numpy(), side="right") - 1  # last origin whose outcome is known at t
        adjustment, status, info = np.zeros(len(origins)), [], []
        for i, t in enumerate(origins):
            c = closed[i]
            n, denom = (int(cum_n[c]), float(cum_xx[c])) if c >= 0 else (0, 0.0)
            beta = float(cum_xr[c]) / denom if denom > 0 else float("nan")
            seen_max = float(cum_max[c]) if c >= 0 else 0.0
            if not np.isfinite(xs.iloc[i]):
                status.append(f"{FALLBACK}:no_signal")
            elif n < min_origins:
                status.append(f"{FALLBACK}:insufficient_origins")
            elif not denom > 0:
                status.append(f"{FALLBACK}:zero_denominator")
            else:
                adjustment[i] = float(np.clip(weight * beta * float(xs.iloc[i]), -cap, cap))
                status.append(APPLIED)
            info.append({"origin": t, "status": status[-1], "n_origins": n, "x": float(xs.iloc[i]) if np.isfinite(xs.iloc[i]) else float("nan"), "beta": beta,
                         "train_abs_max": seen_max, "out_of_range": bool(np.isfinite(xs.iloc[i]) and n > 0 and abs(float(xs.iloc[i])) > seen_max),
                         "unclipped": float(weight * beta * xs.iloc[i]) if status[-1] == APPLIED else float("nan"), "adjustment": float(adjustment[i])})
        row_adj = np.where(is_seoul, pd.Series(adjustment, index=origins).reindex(dates).to_numpy(), 0.0)
        out = df.copy()
        if "pred_raw" not in out:
            out["pred_raw"] = df["pred"]
        out["pred"] = df["pred"] + row_adj
        out["rp_adjustment"] = row_adj
        out["rp_status"] = np.where(is_seoul, pd.Series(status, index=origins).reindex(dates).to_numpy(), "")
        predictions[h] = out
        table = pd.DataFrame(info).set_index("origin")
        diagnostics[h] = {"table": table, "live": table.iloc[-1].to_dict() | {"origin": str(origins[-1].date())}}
    spec = {"lookback_weeks": LOOKBACK_WEEKS, "min_origins": min_origins, "standardised": False, "horizons": {str(h): {"weight": w, "cap": c} for h, (w, c) in HORIZONS.items()}}
    return dataclasses.replace(fit, predictions=predictions, settings={**fit.settings, "relative_momentum": spec}), diagnostics


# ----------------------------------------------------------------------------- v2: derived 78-week candidate, 104-week interval, late-surge notice
INTERVAL_SCALE = 0.8  # 104 weeks: the candidate keeps 80% of the base interval's half-widths around its own forecast
DERIVED_78 = 78
SURGE_FIRST_YEAR_ABS = 0.03  # first-year return at most 3% in absolute value ...
SURGE_SECOND_YEAR = 0.15  # ... and a second-year rise of at least 15%


def apply_relative_momentum_interval(fit: EngineFit, kb: KBPanel, scale: float = INTERVAL_SCALE) -> tuple[EngineFit, dict]:
    """`apply_relative_momentum` plus (a) a 78-week candidate `(pred52 + pred104) / 2` and (b) a candidate-specific 104-week interval.

    Both are post-steps on the corrected 52- and 104-week forecasts as they are (a row whose own correction fell back to v8 carries the v8 value
    into them): nothing is trained. Seoul series only, cumulative log returns. The 78-week forecast is the mean wherever both are available (the
    53..103-week path is the log-linear interpolation, see `candidate_path`; its 78-week point is this mean). At 104 weeks, with `base` the v8
    forecast and `new` the candidate (equal to `base` where the point correction fell back), `lower = new + scale * (lower_base - base)` and
    `upper = new + scale * (upper_base - base)`. "Not computable" means a missing forecast or interval: those rows keep the v8 values. `rp_status`
    keeps describing the point correction; at 78 weeks it is "partial:v8_input" when one of the two inputs was a v8 value.
    """
    corrected, diagnostics = apply_relative_momentum(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    predictions = dict(corrected.predictions)
    if 104 in fit.anchors:
        base, new = fit.predictions[104], corrected.predictions[104]
        usable = new.index.get_level_values("region").isin(seoul) & np.isfinite(new["pred"]).to_numpy() & np.isfinite(base[["pred", "lo", "hi"]]).all(axis=1).to_numpy()
        out = new.copy()
        for edge in ("lo", "hi"):
            out[edge] = np.where(usable, new["pred"] + scale * (base[edge] - base["pred"]), base[edge])
        predictions[104] = out
    if DERIVED_78 in fit.anchors and 52 in fit.anchors and 104 in fit.anchors:
        df, p52, p104 = fit.predictions[DERIVED_78], corrected.predictions[52], corrected.predictions[104]
        ok52, ok104 = (p52["rp_status"] == APPLIED).reindex(df.index).fillna(False).to_numpy(bool), (p104["rp_status"] == APPLIED).reindex(df.index).fillna(False).to_numpy(bool)
        in_seoul = df.index.get_level_values("region").isin(seoul)
        mean = (p52["pred"].reindex(df.index) + p104["pred"].reindex(df.index)).to_numpy() / 2
        usable = in_seoul & np.isfinite(mean)
        applied = usable & ok52 & ok104
        out = df.copy()
        if "pred_raw" not in out:
            out["pred_raw"] = df["pred"]
        out["pred"] = np.where(usable, mean, df["pred"])
        out["rp_adjustment"] = out["pred"] - df["pred"]
        out["rp_status"] = np.where(applied, APPLIED, np.where(usable, f"{PARTIAL}:v8_input", np.where(in_seoul, f"{FALLBACK}:no_inputs", "")))
        predictions[DERIVED_78] = out
    settings = {**corrected.settings, "relative_momentum": {**corrected.settings["relative_momentum"], "derived_78": "mean of the 52- and 104-week candidates", "interval_104_scale": scale}}
    return dataclasses.replace(corrected, predictions=predictions, settings=settings), diagnostics


def candidate_path(fit: EngineFit, region: str, start: int = 52, end: int = 104) -> pd.DataFrame:
    """Candidate index path from week `start` to `end` after the fit's origin: cumulative log return interpolated linearly between the 52- and 104-week
    candidates (rows: week, date, level). Empty if the fit has no candidate for the region."""
    key = (fit.last_date, region)
    try:
        p52, p104 = (fit.predictions[h].at[key, "pred"] for h in (52, 104))
    except KeyError:
        return pd.DataFrame(columns=["week", "date", "level"])
    weeks = np.arange(start, end + 1)
    cum = p52 + (p104 - p52) * (weeks - 52) / 52
    return pd.DataFrame({"week": weeks, "date": fit.last_date + pd.to_timedelta(weeks * 7, unit="D"), "level": np.exp(fit.log_price.at[fit.last_date, region] + cum)})


def late_surge(pred52: float, pred104: float) -> dict | None:
    """Notice data for an unusual path: a first year of at most 3% (absolute) followed by a second-year rise of at least 15%. The forecasts are not changed."""
    if not (np.isfinite(pred52) and np.isfinite(pred104)):
        return None
    first, second = float(np.exp(pred52) - 1), float(np.exp(pred104 - pred52) - 1)
    return {"first_year": first, "second_year": second, "flag": abs(first) <= SURGE_FIRST_YEAR_ABS and second >= SURGE_SECOND_YEAR}
