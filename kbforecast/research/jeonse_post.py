"""Post-hoc jeonse candidates built on the predictions of the v8 jeonse fit (J0): drift weights, a dynamic drift weight, a signal correction,
ensembles and interval variants. Everything uses only labels that had closed at each origin (date + horizon <= origin).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..intervals import adaptive_widen, closed_abs_quantile, conformal_quantiles, scale_from_vol

WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def drift_variant(frame: pd.DataFrame, hist_mean: pd.Series, weight: float, exempt: set[str]) -> pd.DataFrame:
    """pred = pred_model - weight * pooled mean of the closed labels, for non-exempt regions (Seoul keeps the model's own forecast)."""
    out = frame.copy()
    mean = hist_mean.reindex(out.index).to_numpy(dtype=float)
    skip = np.asarray(out.index.get_level_values("region").isin(exempt))
    out["pred"] = out["pred_model"] - np.where(np.isfinite(mean) & ~skip, weight * mean, 0.0)
    return out


def dynamic_drift(frame: pd.DataFrame, hist_mean: pd.Series, horizon: int, dates: pd.DatetimeIndex, exempt: set[str], grid: tuple[float, ...] = WEIGHT_GRID,
                  window_weeks: int = 208, min_rows: int = 2000, default: float = 0.5) -> tuple[pd.DataFrame, pd.Series]:
    """The drift share is chosen at every origin from `grid` as the one with the lowest MAE on non-exempt rows whose labels closed within the last
    `window_weeks` weeks; with fewer than `min_rows` such rows the share is `default`. Returns (frame, share per origin)."""
    pos = pd.Series(np.arange(len(dates)), index=dates)
    d = frame.copy()
    row_dates = d.index.get_level_values("date")
    dpos = pos.reindex(row_dates).to_numpy()
    region_ok = ~np.asarray(d.index.get_level_values("region").isin(exempt))
    mean = hist_mean.reindex(d.index).to_numpy(dtype=float)
    model, y = d["pred_model"].to_numpy(dtype=float), d["y"].to_numpy(dtype=float)
    err = {w: np.abs(model - w * np.nan_to_num(mean) - y) for w in grid}
    usable = region_ok & np.isfinite(y) & np.isfinite(model) & np.isfinite(mean)
    chosen: dict[pd.Timestamp, float] = {}
    pred = d["pred"].to_numpy(dtype=float).copy()
    for origin in pd.unique(row_dates):
        o = int(pos[origin])
        closed = usable & (dpos + horizon <= o) & (dpos + horizon > o - window_weeks)
        w = default
        if closed.sum() >= min_rows:
            w = min(grid, key=lambda g: float(err[g][closed].mean()))
        chosen[origin] = w
        rows = (row_dates == origin) & region_ok & np.isfinite(mean)
        pred[rows] = model[rows] - w * mean[rows]
    d["pred"] = pred
    return d, pd.Series(chosen)


def ensemble(frames: list[pd.DataFrame], weights: list[float] | None = None) -> pd.DataFrame:
    """Weighted average of the predictions of frames that share an index (outcomes and interval bounds taken from the first)."""
    w = np.asarray(weights if weights is not None else [1.0] * len(frames), dtype=float)
    w = w / w.sum()
    idx = frames[0].index
    out = frames[0].copy()
    out["pred"] = sum(wi * f["pred"].reindex(idx) for wi, f in zip(w, frames))
    return out


# ----------------------------------------------------------------------------- interval variants
def region_floor(y: pd.Series, horizon: int, dates: pd.DatetimeIndex, at: pd.DatetimeIndex, q: float = 0.9, min_region_rows: int = 52, own_share: float = 0.5, min_rows: int = 400) -> pd.DataFrame:
    """date x region floor: own_share x the region's own closed |label - closed pooled mean| quantile + (1 - own_share) x the pooled one (pooled alone for a
    region with fewer than `min_region_rows` closed labels). Closed means the label window ended by the date."""
    wide = y.unstack("region").reindex(dates)
    arr = wide.to_numpy(dtype=float)
    out = pd.DataFrame(np.nan, index=dates, columns=wide.columns)
    for i in dates.get_indexer(pd.DatetimeIndex(at).unique()):
        if i < horizon:
            continue
        block = arr[: i - horizon + 1]
        vals = block[np.isfinite(block)]
        if vals.size < min_rows:
            continue
        mu = vals.mean()
        pooled = np.quantile(np.abs(vals - mu), q)
        row = np.full(arr.shape[1], pooled)
        for j in range(arr.shape[1]):
            col = block[:, j]
            col = col[np.isfinite(col)]
            if col.size >= min_region_rows:
                row[j] = own_share * np.quantile(np.abs(col - mu), q) + (1 - own_share) * pooled
        out.iloc[i] = row
    return out


def build_intervals(pred: pd.DataFrame, vol: pd.Series, y: pd.Series, dates: pd.DatetimeIndex, horizon: int, variant: str) -> pd.DataFrame:
    """The 52+ week interval of variant I0 .. I4 for the point forecasts in `pred` (columns y, pred; index (date, region)); returns pred with lo and hi."""
    scale = scale_from_vol(vol + 0.001, horizon)
    at = pred.index.get_level_values("date")
    base = pred[["y", "pred"]]
    abs_floor = closed_abs_quantile(y, horizon, dates, at=at)
    cen_floor = closed_abs_quantile(y, horizon, dates, at=at, centered=True)
    if variant in ("I0", "I3"):
        out = conformal_quantiles(base, scale, horizon, dates, 0.05, 0.95, window_weeks=260, half_width_floor=abs_floor)
        if variant == "I3":
            out = adaptive_widen(out, horizon, dates, target_miss=0.10, window_weeks=52, gain=3.0, bounds=(0.85, 1.6), min_rows=300)
        return out
    if variant == "I1":
        return conformal_quantiles(base, scale, horizon, dates, 0.05, 0.95, window_weeks=260, half_width_floor=cen_floor)
    if variant == "I2":
        return conformal_quantiles(base, scale, horizon, dates, 0.05, 0.95, window_weeks=260, half_width_floor=0.5 * abs_floor + 0.5 * cen_floor)
    if variant == "I4":
        rf = region_floor(y, horizon, dates, at)
        floor_series = pd.Series(rf.stack(future_stack=True).reindex(pred.index).to_numpy(), index=pred.index)
        out = conformal_quantiles(base, scale, horizon, dates, 0.05, 0.95, window_weeks=260)
        f = floor_series.to_numpy(dtype=float)
        ok = np.isfinite(f) & np.isfinite(out["lo"].to_numpy()) & np.isfinite(out["hi"].to_numpy())
        out["lo"] = np.where(ok, np.minimum(out["lo"].to_numpy(), out["pred"].to_numpy() - f), out["lo"].to_numpy())
        out["hi"] = np.where(ok, np.maximum(out["hi"].to_numpy(), out["pred"].to_numpy() + f), out["hi"].to_numpy())
        return out
    raise ValueError(variant)
