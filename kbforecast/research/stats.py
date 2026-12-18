"""Statistical tests for forecast comparisons that respect how the data are dependent.

The 197 regions (or the 28 Seoul series) at one origin are not independent observations: they share the market regime, and the h-week labels of
neighbouring origins overlap. Every test here therefore works on **origin-level** loss differentials (the mean over regions at each date), uses a
Newey-West variance with a lag that covers the label overlap, and offers non-overlapping origins and a moving-block bootstrap as cross-checks.
With 104-week labels there are only a handful of independent windows in 2014-2026: p-values and intervals at the longest horizons are indicative.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..evaluation import newey_west_var


def aligned_losses(a: pd.DataFrame, b: pd.DataFrame, rows: pd.Index | None = None, kind: str = "abs", column: str = "pred") -> tuple[pd.Series, pd.Series]:
    """Loss of two prediction frames (columns y, pred) on their common rows with an outcome."""
    idx = a.dropna(subset=["y", column]).index.intersection(b.dropna(subset=["y", column]).index)
    if rows is not None:
        idx = idx.intersection(rows)
    ea, eb = (a.loc[idx, column] - a.loc[idx, "y"]), (b.loc[idx, column] - b.loc[idx, "y"])
    return (ea.abs(), eb.abs()) if kind == "abs" else (ea**2, eb**2)


def date_differential(loss_a: pd.Series, loss_b: pd.Series) -> pd.Series:
    """Per-origin mean of (loss_a - loss_b) over regions; negative = a better."""
    return (loss_a - loss_b).groupby(level="date").mean().dropna()


def dm_test(d: pd.Series, horizon: int, eval_step: int = 2) -> tuple[float, float]:
    """Diebold-Mariano statistic and two-sided normal p-value on origin-level differentials with Newey-West HAC; (nan, nan) below 20 origins."""
    x = d.to_numpy(dtype=float)
    n = len(x)
    if n < 20:
        return float("nan"), float("nan")
    lags = int(math.ceil(horizon / eval_step)) + 1
    stat = x.mean() / math.sqrt(newey_west_var(x, lags) / n)
    from scipy import stats as st

    return float(stat), float(2 * (1 - st.norm.cdf(abs(stat))))


def block_bootstrap_ci(d: pd.Series, block: int, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Moving-block bootstrap interval for the mean of the origin-level differential (block length ~ the label overlap, in origins)."""
    x = d.to_numpy(dtype=float)
    n = len(x)
    if n < 2 * max(block, 1):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    block = max(int(block), 1)
    starts_max = n - block
    k = int(math.ceil(n / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=k)
        means[b] = np.concatenate([x[s : s + block] for s in starts])[:n].mean()
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def non_overlapping(d: pd.Series, horizon: int, eval_step: int = 2) -> dict:
    """Mean differential over origins spaced `horizon` weeks apart, for every start offset: {origins, mean, min, max}. Not an independent-sample count."""
    step = max(horizon // eval_step, 1)
    values = d.to_numpy(dtype=float)
    means = [values[k::step].mean() for k in range(step) if len(values[k::step])]
    counts = [len(values[k::step]) for k in range(step) if len(values[k::step])]
    return {"origins": float(np.mean(counts)) if counts else 0.0, "mean": float(np.mean(means)) if means else float("nan"),
            "min": float(np.min(means)) if means else float("nan"), "max": float(np.max(means)) if means else float("nan")}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (NaN stays NaN and does not count towards the family size)."""
    items = {k: v for k, v in pvalues.items() if v == v}
    order = sorted(items, key=items.get)
    m = len(order)
    adjusted, running = {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m - rank) * items[k]))
        adjusted[k] = running
    return {k: adjusted.get(k, float("nan")) for k in pvalues}
