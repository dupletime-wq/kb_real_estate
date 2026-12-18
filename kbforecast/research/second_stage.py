"""Second-stage corrections of an existing forecast with a few economic signals (K3-K5).

forecast = base forecast + signal_t . beta, with beta a ridge estimate (fixed penalty, towards zero, optional sign projection) fitted on the
**residuals of the base forecast of one reference series** (the Seoul city index), using only labels already closed at the origin
(date + horizon <= origin) and only origins at least `horizon` weeks apart, so the training labels do not overlap and the 28 Seoul series, which
share the macro signals, are never counted as 28 independent observations. The same correction is then added to every series in `apply_to`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def thinned_closed_rows(positions: np.ndarray, origin_pos: int, horizon: int, min_gap: int) -> list[int]:
    """Indices (into `positions`, ascending order) of closed rows (position + horizon <= origin_pos) at least `min_gap` weeks apart, newest first."""
    closed = np.flatnonzero(positions + horizon <= origin_pos)
    chosen: list[int] = []
    last = None
    for i in closed[::-1]:
        if last is None or last - positions[i] >= min_gap:
            chosen.append(int(i))
            last = positions[i]
    return chosen


def ridge_beta(X: np.ndarray, r: np.ndarray, lam: float, upper: np.ndarray | None = None) -> np.ndarray:
    """Ridge towards zero; `upper` (per coefficient, e.g. 0.0 for 'not above zero') projects the solution (np.inf = unconstrained)."""
    p = X.shape[1]
    beta = np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ r)
    return beta if upper is None else np.minimum(beta, upper)


def second_stage(
    base: pd.DataFrame, signals: pd.DataFrame, horizon: int, dates: pd.DatetimeIndex, fit_region: str, apply_to: set[str], lam: float = 1.0, upper: list[float] | None = None,
    min_obs: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(corrected frame, coefficient history). `base` has columns y, pred (index (date, region)); `signals` is a date-indexed frame of the signal columns."""
    pos = pd.Series(np.arange(len(dates)), index=dates)
    ref = base.xs(fit_region, level="region") if fit_region in base.index.get_level_values("region") else base.iloc[0:0].droplevel("region")
    ref = ref.dropna(subset=["y", "pred"])
    ref_pos = pos.reindex(ref.index).to_numpy()
    sig = signals.reindex(dates)
    S = sig.reindex(ref.index).to_numpy(dtype=float)
    resid = (ref["y"] - ref["pred"]).to_numpy(dtype=float)
    ok_rows = np.isfinite(S).all(axis=1) & np.isfinite(resid)
    out = base.copy()
    correction = np.zeros(len(out))
    in_scope = np.asarray(out.index.get_level_values("region").isin(apply_to))
    row_dates = out.index.get_level_values("date")
    coef_rows = []
    valid = np.flatnonzero(ok_rows)
    upper_arr = None if upper is None else np.asarray(upper, dtype=float)
    for origin in pd.unique(row_dates[in_scope]):
        o = int(pos[origin])
        idx = valid[thinned_closed_rows(ref_pos[valid], o, horizon, horizon)]
        s_now = sig.loc[origin].to_numpy(dtype=float)
        if len(idx) < min_obs or not np.isfinite(s_now).all():
            coef_rows.append({"date": origin, "n_obs": len(idx), **{c: 0.0 for c in sig.columns}})
            continue
        beta = ridge_beta(S[idx], resid[idx], lam, upper_arr)
        c = float(s_now @ beta)
        correction[np.asarray(row_dates == origin) & in_scope] = c
        coef_rows.append({"date": origin, "n_obs": len(idx), **dict(zip(sig.columns, beta))})
    for column in ("pred", "pred_raw", "lo", "hi"):
        if column in out:
            out[column] = out[column] + correction
    out["stage2_adj"] = correction
    return out, pd.DataFrame(coef_rows).set_index("date")
