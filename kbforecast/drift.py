"""Shrink the forecast's built-in average return towards zero (used for the jeonse index at 26+ weeks).

The pooled models predict `mean(training labels) + signal`. For the jeonse index the walk-forward forecasts overshot: the mean error
(forecast - outcome) over all regions was +1.0 percentage point at 26 weeks and +7.8 points at 104 weeks. The correction subtracts a
fixed share (`shrink`, 0.5 in the engine) of the pooled average return of every label that had closed at the origin
(`evaluation.pooled_mean_baseline`; causal).

Seoul series are left unchanged: their recent momentum is the strongest signal in the model and the rule would pull it back.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_drift_correction(pred: pd.DataFrame, hist_mean: pd.Series, shrink: float, exempt: set[str] | frozenset[str] = frozenset()) -> pd.DataFrame:
    """Return `pred` with columns pred_model (the uncorrected forecast), drift_adj (the correction added) and pred (corrected).

    `pred` has MultiIndex (date, region) and columns y, pred; `hist_mean` is aligned to the same index (NaN -> no correction).
    Regions in `exempt` are not changed.
    """
    out = pred.copy()
    out["pred_model"] = out["pred"]
    mean = hist_mean.reindex(out.index).to_numpy(dtype=float)
    skip = np.asarray(out.index.get_level_values("region").isin(exempt))
    adj = np.where(np.isfinite(mean) & ~skip, -shrink * mean, 0.0)
    out["drift_adj"] = adj
    out["pred"] = out["pred_model"] + adj
    return out
