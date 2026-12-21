"""Walk-forward (expanding-window, purged) evaluation for the pooled direct forecasters."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .features import FeatureSet, make_targets
from .models import ModelFn

REQUIRED_FEATURES = ("r52", "vol52")  # a row is usable only when the basic price history exists


@dataclass(frozen=True)
class WFConfig:
    horizon: int
    first_origin: str = "2014-01-06"
    eval_step: int = 2  # weeks between evaluated origins
    refit_every: int = 26  # weeks between refits
    train_regions: tuple[str, ...] | None = None  # None = all regions
    eval_regions: tuple[str, ...] | None = None
    min_train_rows: int = 5000


def _usable(X: pd.DataFrame) -> pd.Series:
    return X[list(REQUIRED_FEATURES)].notna().all(axis=1)


def walk_forward(fs: FeatureSet, feature_cols: list[str], model_fn: ModelFn, cfg: WFConfig, y: pd.Series | None = None) -> pd.DataFrame:
    """Returns rows [date, region, y, pred] for every evaluated origin (y is NaN when the future is unobserved)."""
    h = cfg.horizon
    dates = fs.log_price.index
    y = make_targets(fs.log_price, h) if y is None else y
    X = fs.X
    usable = _usable(X)
    date_pos = pd.Series(np.arange(len(dates)), index=dates)
    row_date_pos = date_pos.reindex(X.index.get_level_values("date")).to_numpy()
    regions = X.index.get_level_values("region")
    train_ok = usable.to_numpy() & y.notna().to_numpy()
    if cfg.train_regions is not None:
        train_ok &= regions.isin(cfg.train_regions)
    eval_ok = usable.to_numpy()
    if cfg.eval_regions is not None:
        eval_ok &= regions.isin(cfg.eval_regions)

    first = int(date_pos.index.searchsorted(pd.Timestamp(cfg.first_origin)))
    last = len(dates) - 1  # origins beyond len-1-h have no realised y but are still predicted (forecast rows)
    out = []
    origin = first
    while origin <= last:
        block_end = min(origin + cfg.refit_every, last + 1)
        tr = train_ok & (row_date_pos + h <= origin)  # purge: label window must close by the refit origin
        if tr.sum() < cfg.min_train_rows:
            origin = block_end
            continue
        Xtr = X.loc[tr, feature_cols]
        ytr = y.to_numpy()[tr]
        ev = eval_ok & (row_date_pos >= origin) & (row_date_pos < block_end) & ((row_date_pos - origin) % cfg.eval_step == 0)
        if ev.any():
            Xev = X.loc[ev, feature_cols]
            pred = model_fn(Xtr, ytr, Xev)
            out.append(pd.DataFrame({"y": y.to_numpy()[ev], "pred": pred}, index=Xev.index))
        origin = block_end
    if not out:
        return pd.DataFrame(columns=["y", "pred"])
    return pd.concat(out).sort_index()


def baseline_predictions(fs: FeatureSet, horizon: int, kind: str) -> pd.Series:
    X = fs.X
    if kind == "rw":
        return pd.Series(0.0, index=X.index)
    if kind.startswith("drift"):
        k = int(kind[5:])
        return X[f"r{k}"] * (horizon / k)
    raise ValueError(kind)


def pooled_mean_baseline(fs: FeatureSet, horizon: int, y: pd.Series | None = None) -> pd.Series:
    """Unconditional forecast: the pooled average h-week return over all labels that had closed by each origin (causal).

    At 2-4 year horizons "no change" is a straw man (prices drift up with inflation and growth); the honest question is whether
    the model beats simply predicting the historical average return. Long-indexed like the feature frame.
    """
    y = make_targets(fs.log_price, horizon) if y is None else y
    ok = _usable(fs.X) & y.notna()
    dates = fs.log_price.index
    total = y.where(ok).groupby(level="date").sum().reindex(dates).fillna(0.0).cumsum()
    count = ok.groupby(level="date").sum().reindex(dates).fillna(0).cumsum()
    mean = (total.shift(horizon) / count.shift(horizon).replace(0, np.nan))  # labels of origins <= t - h are closed at t
    return pd.Series(mean.reindex(fs.X.index.get_level_values("date")).to_numpy(), index=fs.X.index)


def newey_west_var(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    var = float(np.dot(d, d) / n)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        var += 2.0 * w * float(np.dot(d[lag:], d[:-lag]) / n)
    return max(var, 1e-18)


def dm_test(loss_a: pd.Series, loss_b: pd.Series, horizon: int, eval_step: int) -> tuple[float, float]:
    """Diebold-Mariano on per-origin cross-sectional mean loss differentials (a - b); negative => A better."""
    d = (loss_a - loss_b).groupby(level="date").mean().dropna().to_numpy()
    n = len(d)
    if n < 20:
        return float("nan"), float("nan")
    lags = int(math.ceil(horizon / eval_step)) + 1
    stat = d.mean() / math.sqrt(newey_west_var(d, lags) / n)
    from scipy import stats as st

    return float(stat), float(2 * (1 - st.norm.cdf(abs(stat))))


PERIODS = {
    "2014-2019": ("2014-01-01", "2019-12-31"),
    "2020-2021": ("2020-01-01", "2021-12-31"),
    "2022-2023": ("2022-01-01", "2023-12-31"),
    "2024+": ("2024-01-01", "2030-12-31"),
}


def score(pred: pd.DataFrame, name: str, base_rw: pd.Series, base_drift: pd.Series, horizon: int, eval_step: int, mom_pred: pd.Series | None = None) -> dict:
    """Metrics on realised rows. Errors in cumulative-return percentage points."""
    df = pred.dropna(subset=["y", "pred"]).copy()
    idx = df.index
    err = (df["pred"] - df["y"])
    e_rw = base_rw.reindex(idx) - df["y"]
    e_dr = base_drift.reindex(idx) - df["y"]
    row = {
        "model": name,
        "n": len(df),
        "MAE_pp": float(err.abs().mean() * 100),
        "RMSE_pp": float(math.sqrt((err**2).mean()) * 100),
        "skill_vs_RW": float(1 - (err**2).mean() / (e_rw**2).mean()),
        "skill_vs_drift26": float(1 - (err**2).mean() / (e_dr**2).mean()),
    }
    stat, p = dm_test(err**2, e_dr**2, horizon, eval_step)
    row["DM_vs_drift26_t"], row["DM_p"] = stat, p
    if mom_pred is not None:
        e_m = mom_pred.reindex(idx) - df["y"]
        row["skill_vs_linmom"] = float(1 - (err**2).mean() / (e_m**2).mean())
        s2, p2 = dm_test(err**2, e_m**2, horizon, eval_step)
        row["DM_vs_linmom_t"], row["DM_vs_linmom_p"] = s2, p2
    # direction: model sign vs realised sign; momentum benchmark = sign(r26)
    row["dir_acc"] = float((np.sign(df["pred"]) == np.sign(df["y"])).mean())
    return row


def score_by_period(pred: pd.DataFrame, base_drift: pd.Series, base_rw: pd.Series) -> pd.DataFrame:
    rows = []
    df = pred.dropna(subset=["y", "pred"])
    dates = df.index.get_level_values("date")
    for label, (a, b) in PERIODS.items():
        m = (dates >= a) & (dates <= b)
        if m.sum() == 0:
            continue
        sub = df[m]
        err = sub["pred"] - sub["y"]
        e_dr = base_drift.reindex(sub.index) - sub["y"]
        e_rw = base_rw.reindex(sub.index) - sub["y"]
        rows.append({"period": label, "n": len(sub), "MAE_pp": float(err.abs().mean() * 100), "skill_vs_RW": float(1 - (err**2).mean() / (e_rw**2).mean()), "skill_vs_drift26": float(1 - (err**2).mean() / (e_dr**2).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- confirmatory tests on the MAE differential
# The plan below is fixed before any run and is not changed according to a result: one primary metric and one primary test per comparison, a fixed
# comparison family (see stat_validation.FAMILY) and Holm correction over that whole family.
STAT_PLAN = {
    "primary_metric": "MAE: per forecast origin the mean over regions of |error|; differential = new - base (negative: new is better)",
    "primary_test": "two-sided sign-flip test on the means of non-overlapping time blocks of the origin-level differential",
    "supplementary": ("Diebold-Mariano with Newey-West on the same differential", "moving-block bootstrap 95% interval of the improvement"),
    "block_weeks": "the forecast horizon (52 or 104)",
    "n_permutations": 10_000,
    "n_bootstrap": 10_000,
    "seed": 20261221,
    "exact_enumeration_max_blocks": 16,
    "alpha": 0.05,
    "multiplicity": "Holm over the whole fixed family (not only the tests that could be run)",
    "min_blocks_rule": "judgement withheld when even the most extreme outcome cannot reach alpha / family size (smallest attainable p = 2 / 2^blocks)",
}
SIGNIFICANT, NO_EVIDENCE, TOO_FEW = "통계적으로 유의", "근거 부족", "표본 부족"


def origin_differential(abs_new: pd.Series, abs_base: pd.Series) -> pd.DataFrame:
    """Per origin date (rows with both losses finite): mean |error| of the new forecast, of the base forecast, and their difference."""
    both = pd.concat({"new": abs_new, "base": abs_base}, axis=1).dropna()
    per = both.groupby(level="date").mean().sort_index()
    per["d"] = per["new"] - per["base"]
    return per


def block_layout(n_origins: int, horizon: int, eval_step: int) -> tuple[int, int, int]:
    """(origins per block, number of full blocks, origins skipped at the start). A block spans at least `horizon` weeks so that the
    outcome windows of different blocks do not overlap; the oldest remainder that does not fill a block is dropped."""
    length = max(int(math.ceil(horizon / eval_step)), 1)
    blocks = n_origins // length
    return length, blocks, n_origins - blocks * length


def sign_flip_test(d: np.ndarray, horizon: int, eval_step: int, n_perm: int = STAT_PLAN["n_permutations"], seed: int = STAT_PLAN["seed"]) -> dict:
    """Two-sided sign-flip test of mean(d) = 0 on block means: exact enumeration up to 16 blocks, otherwise `n_perm` random sign vectors (fixed seed)."""
    length, k, skip = block_layout(len(d), horizon, eval_step)
    out = {"blocks": k, "block_origins": length, "skipped_origins": skip, "p": float("nan"), "min_p": float("nan"), "method": "none"}
    if k < 2:
        return out
    means = d[skip:].reshape(k, length).mean(axis=1)
    observed = abs(means.mean())
    tol = 1e-12 * max(1.0, float(np.abs(means).max()))
    if k <= STAT_PLAN["exact_enumeration_max_blocks"]:
        signs = ((np.arange(2**k)[:, None] >> np.arange(k)) & 1) * 2 - 1
        out.update(p=float(np.mean(np.abs(signs @ means) / k >= observed - tol)), min_p=2.0 / 2**k, method="exact")
    else:
        signs = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(n_perm, k))
        out.update(p=float((1 + np.sum(np.abs(signs @ means) / k >= observed - tol)) / (1 + n_perm)), min_p=max(1.0 / (1 + n_perm), 2.0 / 2**k), method=f"monte-carlo {n_perm}")
    return out


def block_bootstrap_ci(new: np.ndarray, base: np.ndarray, horizon: int, eval_step: int, n_boot: int = STAT_PLAN["n_bootstrap"], seed: int = STAT_PLAN["seed"]) -> dict:
    """Moving-block bootstrap (block = origins spanning `horizon` weeks) of the origin-level losses: 95% intervals of the MAE difference (pp) and of the
    improvement `1 - MAE_new / MAE_base` (%). Origins are resampled together, so the pairing is kept."""
    n = len(new)
    length = max(int(math.ceil(horizon / eval_step)), 1)
    if n < 2 * length:
        return {"diff_lo_pp": float("nan"), "diff_hi_pp": float("nan"), "improve_lo_pct": float("nan"), "improve_hi_pct": float("nan")}
    rng = np.random.default_rng(seed)
    per_rep = int(math.ceil(n / length))
    starts = rng.integers(0, n - length + 1, size=(n_boot, per_rep))
    idx = (starts[:, :, None] + np.arange(length)).reshape(n_boot, -1)[:, :n]
    m_new, m_base = new[idx].mean(axis=1), base[idx].mean(axis=1)
    diff, improve = (m_new - m_base) * 100, (1 - m_new / m_base) * 100
    lo, hi = np.percentile(diff, [2.5, 97.5]), np.percentile(improve, [2.5, 97.5])
    return {"diff_lo_pp": float(lo[0]), "diff_hi_pp": float(lo[1]), "improve_lo_pct": float(hi[0]), "improve_hi_pct": float(hi[1])}


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values over the whole list; a missing p-value counts as 1 in the ordering and stays missing in the result."""
    m = len(p_values)
    raw = np.array([1.0 if not np.isfinite(p) else p for p in p_values])
    order = np.argsort(raw, kind="stable")
    adjusted, running = np.empty(m), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * raw[i]))
        adjusted[i] = running
    return [float(adjusted[i]) if np.isfinite(p_values[i]) else float("nan") for i in range(m)]


def compare_abs_errors(abs_new: pd.Series, abs_base: pd.Series, horizon: int, eval_step: int) -> dict:
    """All the numbers of one comparison (no verdict yet: the verdict needs the family, see `verdict`)."""
    both = pd.concat({"new": abs_new, "base": abs_base}, axis=1).dropna()
    abs_new, abs_base = both["new"], both["base"]
    per = origin_differential(abs_new, abs_base)
    n = len(per)
    out = {"origins": n, "MAE_new_pp": float(per["new"].mean() * 100) if n else float("nan"), "MAE_base_pp": float(per["base"].mean() * 100) if n else float("nan")}
    out["improvement_pct"] = float((1 - per["new"].mean() / per["base"].mean()) * 100) if n and per["base"].mean() else float("nan")
    flip = sign_flip_test(per["d"].to_numpy(), horizon, eval_step) if n else {"blocks": 0, "block_origins": 0, "skipped_origins": 0, "p": float("nan"), "min_p": float("nan"), "method": "none"}
    out.update({"p_raw": flip["p"], "blocks": flip["blocks"], "block_origins": flip["block_origins"], "min_p": flip["min_p"], "method": flip["method"]})
    out.update(block_bootstrap_ci(per["new"].to_numpy(), per["base"].to_numpy(), horizon, eval_step) if n else {})
    _, out["dm_p"] = dm_test(abs_new, abs_base, horizon, eval_step)  # supplementary: the existing DM + Newey-West on the same (absolute-error) differential
    return out


def verdict(row: dict, family_size: int, alpha: float = STAT_PLAN["alpha"]) -> str:
    """Too few blocks when the smallest attainable p cannot reach alpha / family size; significant when the Holm-adjusted p < alpha (the direction
    is part of the label); otherwise no evidence."""
    if not np.isfinite(row.get("min_p", float("nan"))) or row["min_p"] > alpha / family_size:
        return TOO_FEW
    if np.isfinite(row.get("p_holm", float("nan"))) and row["p_holm"] < alpha:
        return f"{SIGNIFICANT}(개선)" if row["improvement_pct"] > 0 else f"{SIGNIFICANT}(악화)"
    return NO_EVIDENCE
