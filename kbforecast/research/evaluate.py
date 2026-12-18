"""Candidate-versus-baseline evaluation tables shared by the v9 studies.

Inputs are prediction frames indexed (date, region) with columns y and pred (and lo / hi for intervals). All candidates are compared with the
baseline on **identical rows** (the intersection of rows that every candidate and the baseline have), so a candidate cannot look better by
being scored on easier rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..intervals import interval_score
from . import stats
from .sets import PERIODS, PHASES, period_mask


def common_rows(frames: dict[str, pd.DataFrame], column: str = "pred") -> pd.Index:
    idx = None
    for f in frames.values():
        ok = f.dropna(subset=["y", column]).index
        idx = ok if idx is None else idx.intersection(ok)
    return idx


def point_metrics(f: pd.DataFrame, baseline_pred: pd.Series | None = None) -> dict:
    e = (f["pred"] - f["y"]) * 100
    out = {"n": int(len(f)), "origins": int(f.index.get_level_values("date").nunique()), "MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e**2).mean())), "bias": float(e.mean()),
           "direction_hit": float((np.sign(f["pred"]) == np.sign(f["y"])).mean()), "no_change_MAE": float((f["y"].abs() * 100).mean())}
    out["improve_vs_no_change_pct"] = float((1 - out["MAE"] / out["no_change_MAE"]) * 100) if out["no_change_MAE"] else float("nan")
    return out


def evaluate(
    frames: dict[str, pd.DataFrame], baseline: str, horizon: int, sets: dict[str, set[str]], eval_step: int = 2, extra_baselines: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Rows: candidate x region set x period; columns: the metrics, the improvement over the baseline, and the share of regions / origins that improved."""
    idx = common_rows(frames)
    base = frames[baseline].loc[idx]
    dates = idx.get_level_values("date")
    regions = idx.get_level_values("region")
    rows = []
    for name, f in frames.items():
        f = f.loc[idx]
        for set_name, keys in sets.items():
            in_set = np.asarray(regions.isin(keys))
            if not in_set.any():
                continue
            for period in PERIODS:
                m = in_set & np.asarray(period_mask(dates, period))
                if not m.any():
                    continue
                sub, bsub = f[m], base[m]
                row = {"candidate": name, "horizon": horizon, "set": set_name, "period": period, **point_metrics(sub)}
                row["baseline_MAE"] = float((bsub["pred"] - bsub["y"]).abs().mean() * 100)
                row["improve_vs_baseline_pct"] = float((1 - row["MAE"] / row["baseline_MAE"]) * 100) if row["baseline_MAE"] else float("nan")
                ea, eb = (sub["pred"] - sub["y"]).abs(), (bsub["pred"] - bsub["y"]).abs()
                per_region = (ea - eb).groupby(level="region").mean()
                per_origin = (ea - eb).groupby(level="date").mean()
                row["share_regions_improved"] = float((per_region < 0).mean())
                row["share_origins_improved"] = float((per_origin < 0).mean())
                if extra_baselines:
                    for bname, series in extra_baselines.items():
                        b = series.reindex(sub.index)
                        row[f"improve_vs_{bname}_pct"] = float((1 - (sub["pred"] - sub["y"]).abs().mean() / (b - sub["y"]).abs().mean()) * 100) if b.notna().all() else float("nan")
                rows.append(row)
    return pd.DataFrame(rows)


def significance(frames: dict[str, pd.DataFrame], baseline: str, horizon: int, regions: set[str], eval_step: int = 2, periods: tuple[str, ...] = ("all", "2020+"), seed: int = 0) -> pd.DataFrame:
    """MAE difference (candidate - baseline, pp), Newey-West DM p-value on origin-level differentials, moving-block bootstrap interval and non-overlapping
    origins, per candidate and period; Holm-adjusted across candidates for each (horizon, period)."""
    idx = common_rows(frames)
    idx = idx[np.asarray(idx.get_level_values("region").isin(regions))]
    base = frames[baseline].loc[idx]
    rows = []
    block = max(int(np.ceil(horizon / eval_step)), 1)
    for period in periods:
        mask = np.asarray(period_mask(idx.get_level_values("date"), period))
        sub_idx = idx[mask]
        for name, f in frames.items():
            if name == baseline:
                continue
            ea, eb = (f.loc[sub_idx, "pred"] - f.loc[sub_idx, "y"]).abs(), (base.loc[sub_idx, "pred"] - base.loc[sub_idx, "y"]).abs()
            d = stats.date_differential(ea, eb) * 100
            stat, p = stats.dm_test(d, horizon, eval_step)
            lo, hi = stats.block_bootstrap_ci(d, block, seed=seed)
            no = stats.non_overlapping(d, horizon, eval_step)
            rows.append({"candidate": name, "horizon": horizon, "period": period, "rows": int(len(sub_idx)), "origins": int(len(d)), "MAE_diff_pp": float(d.mean()), "ci95_low": lo, "ci95_high": hi,
                         "DM_stat": stat, "DM_p": p, "nonoverlap_origins": no["origins"], "nonoverlap_mean_diff": no["mean"], "nonoverlap_min": no["min"], "nonoverlap_max": no["max"]})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["DM_p_holm"] = np.nan
    for period, part in out.groupby("period"):
        adj = stats.holm(dict(zip(part["candidate"], part["DM_p"])))
        out.loc[part.index, "DM_p_holm"] = part["candidate"].map(adj)
    return out


def interval_table(frames: dict[str, pd.DataFrame], sets: dict[str, set[str]], horizon: int, phases: tuple[str, ...] = PHASES) -> pd.DataFrame:
    """Coverage, mean / median width, 90% interval score, lower and upper exceedance, by candidate x set x phase and 'all'; plus the worst phase coverage."""
    rows = []
    for name, f in frames.items():
        d = f.dropna(subset=["y", "lo", "hi"])
        dates, regions = d.index.get_level_values("date"), d.index.get_level_values("region")
        for set_name, keys in sets.items():
            in_set = np.asarray(regions.isin(keys))
            for period in ("all", *phases):
                m = in_set & np.asarray(period_mask(dates, period))
                if not m.any():
                    continue
                g = d[m]
                rows.append({"candidate": name, "horizon": horizon, "set": set_name, "period": period, "n": int(len(g)), "coverage": float(((g["y"] >= g["lo"]) & (g["y"] <= g["hi"])).mean()),
                             "width_pp": float((g["hi"] - g["lo"]).mean() * 100), "median_width_pp": float((g["hi"] - g["lo"]).median() * 100),
                             "score90_pp": float(interval_score(g["y"], g["lo"], g["hi"]).mean() * 100), "below": float((g["y"] < g["lo"]).mean()), "above": float((g["y"] > g["hi"]).mean())})
    out = pd.DataFrame(rows)
    if not out.empty:
        worst = out[out["period"].isin(phases)].groupby(["candidate", "set"])["coverage"].min().rename("worst_phase_coverage").reset_index()
        out = out.merge(worst, on=["candidate", "set"], how="left")
    return out
