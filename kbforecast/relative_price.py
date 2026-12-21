"""Seoul relative-price correction of the 78- and 104-week sale forecasts: the forward-test candidate "relative-price".

The signal is how expensive Seoul is against Gyeonggi relative to the last 260 weeks, `x = log(Seoul / Gyeonggi)` standardised on the
previous weeks only. The v8 forecasts of the 28 Seoul series are shifted by one common amount per origin, `weight * beta * z[t]`, where `beta`
is a no-intercept regression of the v8 residual on the signal using only origins whose outcome is already known at `t`. It is a post-step on
an existing `EngineFit`: the model, the overlay, the drift handling and the intervals stay those of v8 (the intervals are not recentred).
Whenever the correction cannot be computed the v8 value is kept and the row says why (`rp_status`).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .engine import EngineFit
from .kb_panel import KBPanel, seoul_region_keys

SPEC = {
    "horizons": [78, 104],
    "numerator": "서울특별시",
    "denominator": "경기도",
    "window_weeks": 260,  # previous weeks, the current week excluded
    "min_signal_obs": 156,
    "z_clip": 3.0,
    "min_origins": 25,  # origins with a closed outcome and a valid signal (one residual per origin, not per region)
    "weight": 0.5,
}
SEOUL_GYEONGGI = ("서울특별시", "경기도")
GANGNAM_GANGBUK = ("강남11개구", "강북14개구")
# Forward-test candidates: name -> signals (numerator, denominator, weight). Each signal is regressed independently on the same v8 residuals
# (a later signal never learns from a residual already corrected by an earlier one) and the weighted corrections are added.
CANDIDATES = {
    "relative-price-50": ((*SEOUL_GYEONGGI, 0.5),),
    "relative-price-100": ((*SEOUL_GYEONGGI, 1.0),),
    "relative-gangnam": ((*SEOUL_GYEONGGI, 0.5), (*GANGNAM_GANGBUK, 0.5)),
}
APPLIED = "applied"
PARTIAL = "partial"
FALLBACK = "v8_fallback"
MIN_STD = 1e-12  # a standard deviation below this is zero (float noise on a constant series)


def relative_price_signal(kb: KBPanel, numerator: str | None = None, denominator: str | None = None, window: int = SPEC["window_weeks"],
                          min_obs: int = SPEC["min_signal_obs"], clip: float = SPEC["z_clip"]) -> pd.Series:
    """`z[t]` for every week of the panel (NaN where it cannot be computed).

    `x = log(numerator / denominator)` (default Seoul / Gyeonggi) only where both sale indices are positive and actually observed (no interpolation, no carrying forward,
    a zero index is a missing value). `z[t] = (x[t] - mean) / std` with mean and sample std (ddof=1) over the valid `x` of the previous
    `window` weeks, at least `min_obs` of them; the current week is not part of its own statistics. Clipped to `[-clip, clip]`.
    """
    sale = kb.sale
    num, den = numerator or SPEC["numerator"], denominator or SPEC["denominator"]
    if num not in sale.columns or den not in sale.columns:
        return pd.Series(np.nan, index=sale.index, dtype=float)
    observed = kb.observed["sale"] if kb.observed is not None else sale.notna()

    def valid(name: str) -> pd.Series:
        seen = observed[name].reindex(sale.index).fillna(False).astype(bool) if name in observed.columns else pd.Series(False, index=sale.index)
        return sale[name].where((sale[name] > 0) & seen)

    x = np.log(valid(num) / valid(den))
    prev = x.shift(1)
    mean = prev.rolling(window, min_periods=min_obs).mean()
    std = prev.rolling(window, min_periods=min_obs).std(ddof=1)
    z = ((x - mean) / std).where(std > MIN_STD)
    return z.clip(-clip, clip)


def _component(resid: pd.Series, z: pd.Series, origins: pd.DatetimeIndex, h: int, weight: float, min_origins: int) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """One signal: per origin the correction `weight * beta * z[t]` (0 where the v8 value is kept), its status and a diagnostics table.

    `beta = sum(z[s] * resid[s]) / sum(z[s]^2)` over the origins `s` with a valid signal and residual whose outcome is known at `t` (`s + h weeks <= t`)."""
    r, zs = resid.reindex(origins), z.reindex(origins)
    ok = (r.notna() & zs.notna()).to_numpy()
    cum_zr = np.cumsum(np.where(ok, zs.to_numpy() * r.to_numpy(), 0.0))
    cum_zz = np.cumsum(np.where(ok, zs.to_numpy() ** 2, 0.0))
    cum_n = np.cumsum(ok)
    closed = np.searchsorted(origins.to_numpy(), (origins - pd.Timedelta(weeks=h)).to_numpy(), side="right") - 1  # last origin whose outcome is known at t
    status, adjustment, info = [], np.zeros(len(origins)), []
    for i, t in enumerate(origins):
        n = int(cum_n[closed[i]]) if closed[i] >= 0 else 0
        denom = float(cum_zz[closed[i]]) if closed[i] >= 0 else 0.0
        if not np.isfinite(zs.iloc[i]):
            status.append(f"{FALLBACK}:no_signal")
        elif n < min_origins:
            status.append(f"{FALLBACK}:insufficient_origins")
        elif denom <= 0:
            status.append(f"{FALLBACK}:zero_denominator")
        else:
            adjustment[i] = weight * float(cum_zr[closed[i]]) / denom * float(zs.iloc[i])
            status.append(APPLIED)
        info.append({"origin": t, "status": status[-1], "n_origins": n, "z": float(zs.iloc[i]) if np.isfinite(zs.iloc[i]) else float("nan"),
                     "beta": float(cum_zr[closed[i]] / denom) if (denom > 0 and closed[i] >= 0) else float("nan"), "adjustment": float(adjustment[i])})
    return adjustment, status, pd.DataFrame(info).set_index("origin")


def apply_relative_price(fit: EngineFit, kb: KBPanel, horizons=None, weight: float = SPEC["weight"], min_origins: int = SPEC["min_origins"], signals=None) -> tuple[EngineFit, dict]:
    """Return (fit with the corrected Seoul forecasts, diagnostics). Only the anchors in `horizons` that the fit has are touched.

    `signals` is a sequence of (numerator, denominator, weight); default is the original single Seoul / Gyeonggi signal with `weight`. Every
    signal is estimated on the same v8 residuals, independently, and the corrections are summed. In the corrected frames `pred` is v8
    `pred` plus the correction for Seoul rows, `lo` / `hi` are unchanged, and two columns are added: `rp_adjustment` (log-return units added to
    `pred`; 0 where the v8 value was kept or the row is outside the candidate's scope) and `rp_status` ("applied", "partial:<reasons of the
    signals that fell back>", "v8_fallback:<reason>" for Seoul rows, "" otherwise).
    """
    horizons = tuple(SPEC["horizons"] if horizons is None else horizons)
    legacy = signals is None
    signals = ((SPEC["numerator"], SPEC["denominator"], weight),) if legacy else tuple((str(n), str(d), float(w)) for n, d, w in signals)
    zs_all = [relative_price_signal(kb) if (n, d) == (SPEC["numerator"], SPEC["denominator"]) else relative_price_signal(kb, n, d) for n, d, _ in signals]
    seoul = seoul_region_keys(kb.hierarchy)
    predictions = dict(fit.predictions)
    diagnostics: dict = {}
    for h in horizons:
        if h not in fit.anchors:
            continue
        df = fit.predictions[h]
        dates = df.index.get_level_values("date")
        is_seoul = np.asarray(df.index.get_level_values("region").isin(seoul))
        resid = (df.loc[is_seoul, "y"] - df.loc[is_seoul, "pred"]).groupby(level="date").mean()  # one residual per origin: the mean of its valid Seoul series, from the v8 pred
        origins = pd.DatetimeIndex(sorted(dates.unique()))
        parts = [_component(resid, z, origins, h, w, min_origins) for z, (_, _, w) in zip(zs_all, signals)]
        adjustment = np.sum([p[0] for p in parts], axis=0)
        if len(parts) == 1:
            status, table = parts[0][1], parts[0][2]
        else:
            status = []
            for k in range(len(origins)):
                states = [p[1][k] for p in parts]
                failed = [x.split(":", 1)[1] for x in states if x != APPLIED]
                status.append(APPLIED if not failed else f"{PARTIAL}:{'+'.join(failed)}" if len(failed) < len(parts) else f"{FALLBACK}:{'+'.join(sorted(set(failed)))}")
            table = pd.DataFrame({"status": status, "adjustment": adjustment}, index=origins)
            table.index.name = "origin"
            for k, p in enumerate(parts):
                table = table.join(p[2].drop(columns="adjustment").add_prefix(f"s{k}_")).join(p[2][["adjustment"]].rename(columns={"adjustment": f"s{k}_adjustment"}))
        by_origin_adj = pd.Series(adjustment, index=origins)
        by_origin_status = pd.Series(status, index=origins)
        row_adj = np.where(is_seoul, by_origin_adj.reindex(dates).to_numpy(), 0.0)
        out = df.copy()
        if "pred_raw" not in out:  # the engine writes it only where an overlay or a drift step ran; the model's own value is the v8 forecast
            out["pred_raw"] = df["pred"]
        out["pred"] = df["pred"] + row_adj
        out["rp_adjustment"] = row_adj
        out["rp_status"] = np.where(is_seoul, by_origin_status.reindex(dates).to_numpy(), "")
        predictions[h] = out
        diagnostics[h] = {"table": table, "live": table.iloc[-1].to_dict() | {"origin": str(origins[-1].date())}}
    spec = {**SPEC, "horizons": list(horizons), "weight": weight, "min_origins": min_origins} if legacy else {
        **{k: v for k, v in SPEC.items() if k not in ("numerator", "denominator", "weight")}, "horizons": list(horizons), "min_origins": min_origins, "signals": [list(x) for x in signals]}
    return dataclasses.replace(fit, predictions=predictions, settings={**fit.settings, "relative_price": spec}), diagnostics


def live_summary(diagnostics: dict) -> dict:
    """The live-origin part of the diagnostics, JSON-ready (written next to the log file)."""
    return {str(h): {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in d["live"].items()} for h, d in diagnostics.items()}
