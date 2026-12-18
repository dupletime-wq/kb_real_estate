"""Prediction intervals via online (split) conformal calibration on walk-forward residuals.

At every origin only residuals whose label window has already closed (date + h <= origin) are used, so the
calibration never sees the future. Residuals are normalised by a volatility scale so intervals widen in turbulent
regimes and tighten in calm ones.

Long horizons (52+ weeks) get two extra safeguards because 90% intervals built from the volatility scale alone covered only ~74% at
104 weeks in the walk-forward backtest (too narrow after calm years, far too wide after turbulent ones):
  * `buffered_vol`: the scale is the weekly volatility plus a multiple of the region's own long-run mean volatility, so the width
    depends less on the last year's volatility alone;
  * a minimum half-width: the 90th percentile of absolute h-week returns over every label that had closed by the origin
    (`closed_abs_quantile`), applied around the point forecast.
Both use only information available at the origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def scale_from_vol(vol_weekly: pd.Series, horizon: int) -> pd.Series:
    """Random-walk style horizon scaling of the trailing weekly log-return volatility."""
    return vol_weekly.clip(lower=1e-4) * np.sqrt(float(horizon))


def long_run_vol(vol: pd.Series) -> pd.Series:
    """Each region's mean weekly volatility over its own history up to and including the date (causal; same index as `vol`)."""
    wide = vol.unstack("region")
    return wide.expanding(min_periods=1).mean().stack(future_stack=True).reindex(vol.index)


def buffered_vol(vol: pd.Series, buffer: float) -> pd.Series:
    """Weekly volatility + `buffer` x the region's long-run mean volatility (NaN where `vol` is NaN)."""
    return vol if buffer == 0 else vol + buffer * long_run_vol(vol)


def closed_abs_quantile(y: pd.Series, horizon: int, dates: pd.DatetimeIndex, q: float = 0.90, at: pd.DatetimeIndex | None = None, min_rows: int = 400) -> pd.Series:
    """Pooled q-quantile of |label| over all labels that had closed at each date (origin + horizon <= date), indexed by date.

    `y` is the long (date, region) label series (NaN where the future is unobserved or not an actual observation). NaN until `min_rows`
    labels have closed. `at` restricts the computation to the dates that are needed.
    """
    wide = y.abs().unstack("region").reindex(dates).to_numpy(dtype=float)
    out = pd.Series(np.nan, index=dates)
    wanted = np.arange(len(dates)) if at is None else dates.get_indexer(pd.DatetimeIndex(at).unique())
    for i in wanted[wanted >= horizon]:
        block = wide[: i - horizon + 1]
        vals = block[np.isfinite(block)]
        if vals.size >= min_rows:
            out.iloc[i] = np.quantile(vals, q)
    return out


def conformal_quantiles(
    pred: pd.DataFrame,
    scale: pd.Series,
    horizon: int,
    dates: pd.DatetimeIndex,
    lower_q: float = 0.10,
    upper_q: float = 0.90,
    window_weeks: int | None = 260,
    min_calib: int = 400,
    half_width_floor: pd.Series | None = None,
) -> pd.DataFrame:
    """Add columns [lo, hi] (return space) to `pred` (index (date, region), columns y/pred).

    lo/hi = pred + z_quantile * scale, where z = (y - pred) / scale over previously-realised rows.
    `half_width_floor` (date-indexed, return units, see `closed_abs_quantile`) widens any interval that is narrower than
    pred -/+ floor; rows without a calibrated interval stay NaN.
    """
    df = pred.copy()
    df["scale"] = scale.reindex(df.index).to_numpy()
    df["z"] = (df["y"] - df["pred"]) / df["scale"]
    date_index = df.index.get_level_values("date")
    pos = pd.Series(np.arange(len(dates)), index=dates)
    df_pos = pos.reindex(date_index).to_numpy()
    z = df["z"].to_numpy()
    lo = np.full(len(df), np.nan)
    hi = np.full(len(df), np.nan)
    for origin in np.unique(df_pos[~np.isnan(df_pos)]):
        calib = (df_pos + horizon <= origin) & np.isfinite(z)
        if window_weeks is not None:
            calib &= df_pos > origin - window_weeks - horizon
        zc = z[calib]
        rows = df_pos == origin
        if zc.size < min_calib:
            continue
        lo[rows] = np.quantile(zc, lower_q)
        hi[rows] = np.quantile(zc, upper_q)
    df["lo"] = df["pred"] + lo * df["scale"]
    df["hi"] = df["pred"] + hi * df["scale"]
    if half_width_floor is not None:
        floor = half_width_floor.reindex(date_index).to_numpy(dtype=float)
        ok = np.isfinite(floor) & np.isfinite(df["lo"].to_numpy()) & np.isfinite(df["hi"].to_numpy())
        df["lo"] = np.where(ok, np.minimum(df["lo"].to_numpy(), df["pred"].to_numpy() - floor), df["lo"].to_numpy())
        df["hi"] = np.where(ok, np.maximum(df["hi"].to_numpy(), df["pred"].to_numpy() + floor), df["hi"].to_numpy())
    return df.drop(columns=["z"])


def adaptive_widen(
    df: pd.DataFrame,
    horizon: int,
    dates: pd.DatetimeIndex,
    target_miss: float = 0.20,
    window_weeks: int = 52,
    gain: float = 3.0,
    bounds: tuple[float, float] = (0.85, 1.6),
    min_rows: int = 300,
) -> pd.DataFrame:
    """Adaptive-conformal style feedback: scale interval half-widths by the recently *realised* miss rate.

    Only intervals whose label window closed by the current origin (date + h <= origin) feed back, so this is causal.
    """
    out = df.copy()
    pos = pd.Series(np.arange(len(dates)), index=dates)
    dpos = pos.reindex(out.index.get_level_values("date")).to_numpy()
    y, lo, hi, pred = out["y"].to_numpy(), out["lo"].to_numpy(), out["hi"].to_numpy(), out["pred"].to_numpy()
    miss = np.where(np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi), ((y < lo) | (y > hi)).astype(float), np.nan)
    new_lo, new_hi = lo.copy(), hi.copy()
    for origin in np.unique(dpos[~np.isnan(dpos)]):
        realised = (dpos + horizon <= origin) & (dpos > origin - window_weeks - horizon) & np.isfinite(miss)
        if realised.sum() < min_rows:
            continue
        factor = float(np.clip(1.0 + gain * (miss[realised].mean() - target_miss), *bounds))
        rows = dpos == origin
        new_lo[rows] = pred[rows] - (pred[rows] - lo[rows]) * factor
        new_hi[rows] = pred[rows] + (hi[rows] - pred[rows]) * factor
    out["lo"], out["hi"] = new_lo, new_hi
    return out


def interval_metrics(df: pd.DataFrame, lower_q: float = 0.10, upper_q: float = 0.90) -> dict:
    d = df.dropna(subset=["y", "lo", "hi"])
    if d.empty:
        return {"n": 0}
    inside = ((d["y"] >= d["lo"]) & (d["y"] <= d["hi"])).mean()
    width = (d["hi"] - d["lo"]).mean() * 100
    below = (d["y"] < d["lo"]).mean()
    above = (d["y"] > d["hi"]).mean()
    # interval (Winkler) score at nominal coverage
    alpha = 1.0 - (upper_q - lower_q)
    winkler = (d["hi"] - d["lo"]) + (2 / alpha) * ((d["lo"] - d["y"]).clip(lower=0) + (d["y"] - d["hi"]).clip(lower=0))
    return {
        "n": int(len(d)),
        "coverage": float(inside),
        "below": float(below),
        "above": float(above),
        "width_pp": float(width),
        "winkler_pp": float(winkler.mean() * 100),
    }


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    """Winkler interval score of a (1 - alpha) interval (lower is better): width plus 2/alpha times the miss distance.

    Rewards narrow intervals only as long as they still cover; reported next to coverage and mean width so a method
    cannot look good by being wide (coverage) or narrow (width) alone. Units of y (log return).
    """
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)
