"""Production forecasting pipeline: pooled direct multi-horizon Ridge+HGB blend with conformal intervals.

Design decisions are the ones that survived walk-forward validation (see tests/validation notes):
  * pool all regions in the workbook (pooling is the single largest gain vs. per-region fits)
  * features: own momentum/vol + KB sentiment indices + region-vs-parent relative momentum
    (broadcast macro / market-level features overfit in out-of-time tests and are excluded by default)
  * one direct model per anchor horizon; the weekly path is interpolated between anchors
  * intervals: online conformal on walk-forward residuals, normalised by trailing volatility; from 52 weeks on with a volatility
    buffer and a minimum width from past absolute returns, with settings per target (see intervals.py)
  * jeonse (target="jeonse"): from 26 weeks on, half of the pooled average return is taken off non-Seoul forecasts (see drift.py)
  * the live forecast (latest origin) is always produced by a model refit on every label that has closed by then
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
import pandas as pd

from . import models as M
from .drift import apply_drift_correction
from .evaluation import WFConfig, baseline_predictions, pooled_mean_baseline, walk_forward
from .features import FeatureSet, build_features, make_targets
from .hashing import DATA_POLICY_VERSION, frame_content_hash, panel_content_hash
from .intervals import closed_abs_quantile, conformal_quantiles, interval_score, scale_from_vol
from .kb_panel import KBPanel, seoul_region_keys
from .overlay import RateSeries, apply_seoul_rate_overlay, rate_change_weekly, rate_signal_weekly

ENGINE_VERSION = "v8"  # bump when model/feature/interval settings change (invalidates on-disk caches)
ANCHORS = (4, 8, 13, 20, 26, 39, 52, 78, 104)
LONG_HORIZON = 78  # from here on the tree model is dropped: the ridge alone beats the blend (Seoul MAE 6.18 vs 6.36 at 78w, 7.88 vs 8.07 at 104w)
REL_FEATURES = ("rel13", "rel26", "cs_rank13", "cs_rank26")
# Features that add nothing out of sample (kept in FeatureSet, left out of the models). Found by dropping each feature family in the
# pooled walk-forward (13/26/52 weeks, all regions and Seoul) and then dropping the neutral ones together: 60 -> 33 features (then +6 sentiment-drawdown features = 39) with
# the same accuracy (all regions MSE +0.1/-0.0/-1.0%, Seoul MAE -1.4/-1.0/-1.1%; every DM p > 0.38). Volatility is still used to scale
# the prediction intervals. Families whose removal hurt (short momentum, own2 r2/r6/r39, ma4dev, dev156, jeonse_supply, rel13/26,
# sale_txn) are kept.
PRUNED_FEATURES = frozenset({
    "r13", "r26", "r52", "vol13", "vol52", "trend_t13", "dd52", "up52", "gap26",  # own momentum/vol/position (r1..r8, r39, acc13/26 stay)
    "dd26", "acc8", "r4_over_vol",  # own2 leftovers
    "buyer_z52", "sale_txn_z52", "jeonse_supply_z52", "jeonse_txn_z52",  # 52-week z-scores (dev156 / lvl / changes cover them)
    "buyer_vs_prov_d13", "sale_txn_vs_prov_d13", "jeonse_supply_vs_prov_d13", "jeonse_txn_vs_prov_d13",
    "jeonse_txn_lvl", "jeonse_txn_d4", "jeonse_txn_d13", "jeonse_txn_d8", "jeonse_txn_d26", "jeonse_txn_ma4dev", "jeonse_txn_dev156",  # jeonse trading activity
})
# validated per-horizon settings: ridge alpha (stronger shrinkage for longer horizons), conformal levels for ~80% coverage
RIDGE_ALPHA = {4: 10000.0, 8: 30000.0, 13: 30000.0, 20: 100000.0, 26: 100000.0, 39: 100000.0, 52: 100000.0, 78: 100000.0, 104: 100000.0}
# One stated target for every horizon: 90% two-sided intervals (5% / 95% conformal quantiles of the residuals that had closed at each origin).
# The levels are the nominal ones, not widened to fit past coverage; the realised coverage is reported as measured (validation tab, README).
INTERVAL_TARGET = 0.90
CONFORMAL_LEVELS = {h: ((1 - INTERVAL_TARGET) / 2, 1 - (1 - INTERVAL_TARGET) / 2) for h in (4, 8, 13, 20, 26, 39, 52, 78, 104)}
# The Seoul policy-rate overlay helps at 13-52 weeks but not at 78+ (104w Seoul MAE 7.92 -> 7.98, 208w 13.00 -> 13.22): off from here on by default
OVERLAY_MAX_HORIZON = 52
# Jeonse only: from 26 weeks on, subtract this share of the pooled average return of the labels closed at each origin (Seoul series exempt).
# The 0.5 comes from the backtest report and was not tuned further (sensitivity: README). 13 weeks and shorter are left alone (gain only 1.6%
# at 13 weeks, and none for sale). Sale forecasts get no correction by default.
DRIFT_FROM_HORIZON = 26
DRIFT_SHRINK = {"sale": 0.0, "jeonse": 0.5}
# Intervals from 52 weeks on: scale = (weekly vol + INTERVAL_VOL_BUFFER) x sqrt(h); every interval is at least +/- INTERVAL_FLOOR[target] x the
# 90th percentile of |h-week return| over all labels closed at the origin (INTERVAL_FLOOR_CENTERED[target]: of |return - mean| instead).
# The conformal window stays 260 weeks. At 39 weeks and shorter the old intervals are kept (the floor over-widens them in calm years and
# does not improve the interval score). The two targets have separate settings; today they are equal: for jeonse the intervals come out
# wider than 90% (coverage 96-98%), and the centred floor that fixes that overall loses coverage in the 2020-23 stress years (README), so it
# stays a forward-test candidate (scripts/forecast_log.py --variants ...) rather than the default.
ROBUST_INTERVAL_FROM = 52
INTERVAL_VOL_BUFFER = 0.001
INTERVAL_FLOOR = {"sale": 1.0, "jeonse": 1.0}
INTERVAL_FLOOR_CENTERED = {"sale": False, "jeonse": False}
HGB_KW = {
    "default": dict(),
    26: dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=6, min_samples_leaf=400, l2=10.0),
}


def model_columns(fs: FeatureSet, use_macro: bool = False) -> list[str]:
    groups = fs.groups
    cols = list(groups.get("own", [])) + list(groups.get("own2", [])) + list(groups.get("sentiment", [])) + list(groups.get("sent2", [])) + list(groups.get("sent3", []))
    cols += [c for c in REL_FEATURES if c in fs.X.columns]
    if use_macro:
        cols += list(groups.get("macro", []))
    return [c for c in cols if c not in PRUNED_FEATURES]


def blend_model(horizon: int, model_kind: str = "blend", alpha_scale: float = 1.0) -> M.ModelFn:
    """The production model of an anchor: ridge alone from LONG_HORIZON on, otherwise the ridge + HGB blend. `model_kind="ridge"` forces ridge alone
    and `alpha_scale` multiplies the ridge penalty (research options; the defaults are the production model)."""
    alpha = RIDGE_ALPHA.get(horizon, 100000.0) * alpha_scale
    if horizon >= LONG_HORIZON or model_kind == "ridge":
        return M.ridge_model(alpha)
    hgb_kw = HGB_KW.get(horizon, HGB_KW["default"])
    return M.blend([M.ridge_model(alpha), M.hgb_model(**hgb_kw)])


@dataclass(frozen=True)
class EngineFit:
    """Everything needed to forecast any region in the panel, computed once per workbook (kept small for caching)."""

    log_price: pd.DataFrame  # wide log sale index
    anchors: tuple[int, ...]
    columns: list[str]
    predictions: dict[int, pd.DataFrame]  # per anchor: walk-forward + live-origin rows with y/pred/lo/hi
    baselines: dict[int, pd.DataFrame]  # per anchor: rw / drift26 / hist_mean (pooled average return of closed labels) predictions aligned to `predictions`
    contributions: dict[int, pd.DataFrame]  # per anchor: ridge-component contribution by feature group (rows = regions)
    hierarchy: pd.DataFrame
    kb_fingerprint: str
    last_date: pd.Timestamp
    use_macro: bool
    settings: dict = field(default_factory=dict)
    overlay: dict = field(default_factory=dict)  # per anchor: slope / rate change / rate-data source (empty if not applied)


def fit_engine(
    kb: KBPanel,
    macro_weekly: pd.DataFrame | None = None,
    anchors: tuple[int, ...] = ANCHORS,
    first_origin: str | None = None,
    refit_every: int = 39,
    eval_step: int = 2,
    use_macro: bool = False,
    rate: RateSeries | None = None,
    cd: RateSeries | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    overlay_max_horizon: int = OVERLAY_MAX_HORIZON,
    observed_only: bool = True,
    target: str = "sale",
    drift_shrink: float | None = None,
    robust_intervals: bool = True,
    interval_floor: float | None = None,
    interval_floor_centered: bool | None = None,
    base_cache: dict | None = None,
    extra_features: pd.DataFrame | None = None,
    extra_transform: dict | None = None,
    columns: list[str] | None = None,
    model_kind: str = "blend",
    ridge_alpha_scale: float = 1.0,
    train_window_weeks: int | None = None,
    half_life_weeks: float | None = None,
) -> EngineFit:
    """Walk-forward fit at every anchor horizon (also yields the live-origin forecasts and calibrated intervals).

    If `rate` is given, Seoul series get the rate overlay (base rate, averaged with the CD rate when `cd` is given; see overlay.py)
    before intervals are calibrated, for anchors up to `overlay_max_horizon` weeks (longer anchors keep the raw model forecast and
    their intervals are calibrated on its own residuals). With `observed_only` (and a panel that records observations) a training or
    validation label exists only where the origin price and the price h weeks later were actual observations, never filled values.

    `target` names the index the (possibly swapped) panel's "sale" frame holds: "sale" or "jeonse". For "jeonse" the drift correction
    (`drift_shrink`, default DRIFT_SHRINK) is applied from DRIFT_FROM_HORIZON weeks on. `robust_intervals=False` restores the plain
    volatility-scaled conformal intervals at every horizon; `interval_floor` / `interval_floor_centered` override the per-target defaults of the
    52+ week intervals.

    `base_cache` (a dict the caller keeps between calls) lets variants of the same data share the expensive part: the feature set and each
    anchor's walk-forward model predictions are stored under a key made of the panel's content hash and every setting that affects them, and
    reused by the next call. Drift correction, the rate overlay and the intervals are applied after that point, so variants that differ only
    there (current / corrections off / centred floor) give the same numbers as independent runs (tests/test_calibration.py checks this).

    `extra_features` adds columns to the model: a long frame indexed like the feature set (date, region) whose values at each date may use only
    information published by that date (the caller guarantees this; see kbforecast/external). Rows missing in it are NaN, which the models impute.
    `extra_transform` describes how they were built and becomes part of the model specification, next to the column names. Nothing is added by default.

    Research options, all off by default (the defaults are the v8 model exactly): `columns` replaces the model's feature list, `model_kind="ridge"` drops
    the trees, `ridge_alpha_scale` scales the ridge penalty, `train_window_weeks` trains only on the most recent origins and `half_life_weeks` weights
    training rows by recency. Whatever is set is recorded in the settings and therefore in the model specification and its hash.
    """
    cache_prefix = None
    if base_cache is not None:
        cache_prefix = (panel_content_hash(kb), bool(use_macro), observed_only, first_origin, refit_every, eval_step, frame_content_hash(extra_features),
                        model_kind, ridge_alpha_scale, train_window_weeks, half_life_weeks)
    fs_key = None if cache_prefix is None else ("fs", cache_prefix[0], cache_prefix[1])
    if fs_key is not None and fs_key in base_cache:
        fs = base_cache[fs_key]
    else:
        fs = build_features(kb, macro_weekly if use_macro else None)
        if fs_key is not None:
            base_cache[fs_key] = fs
    cols = model_columns(fs, use_macro) if columns is None else list(columns)
    missing = [c for c in cols if c not in fs.X.columns]
    if missing:
        raise ValueError(f"unknown model column(s): {missing}")
    if extra_features is not None:
        extra = extra_features.reindex(fs.X.index).astype("float32")
        clash = [c for c in extra.columns if c in fs.X.columns]
        if clash:
            raise ValueError(f"extra feature name(s) already used by the engine: {clash}")
        fs = replace(fs, X=pd.concat([fs.X, extra], axis=1))
        cols = cols + list(extra.columns)
    dates = fs.log_price.index
    if first_origin is None:
        first_origin = "2014-01-06"  # the validated walk-forward start; the overlay slope needs the 2022-23 tightening in-sample
    seoul = seoul_region_keys(kb.hierarchy) & set(fs.log_price.columns)
    z_rate = rate_signal_weekly(rate, cd, dates) if rate is not None else None
    z_base = rate_change_weekly(rate, dates) if rate is not None else None
    z_cd = rate_change_weekly(cd, dates) if cd is not None else None
    overlay_info: dict = {}
    vol = 0.5 * fs.X["vol52"] + 0.5 * fs.X["vol13"]
    shrink = DRIFT_SHRINK.get(target, 0.0) if drift_shrink is None else float(drift_shrink)
    floor_mult = INTERVAL_FLOOR.get(target, 1.0) if interval_floor is None else float(interval_floor)
    floor_centered = INTERVAL_FLOOR_CENTERED.get(target, False) if interval_floor_centered is None else bool(interval_floor_centered)
    observed = kb.observed["sale"] if (observed_only and kb.observed is not None) else None
    preds: dict[int, pd.DataFrame] = {}
    bases: dict[int, pd.DataFrame] = {}
    contrib: dict[int, pd.DataFrame] = {}
    for i, h in enumerate(anchors):
        if progress:
            progress(i, len(anchors), f"{h}주 예측 모델 학습·검증 중")
        cfg = WFConfig(horizon=h, first_origin=first_origin, eval_step=eval_step, refit_every=refit_every, train_window_weeks=train_window_weeks, half_life_weeks=half_life_weeks)
        model = blend_model(h, model_kind, ridge_alpha_scale)
        y = make_targets(fs.log_price, h, observed)
        pred_key = None if cache_prefix is None else ("pred", h, tuple(cols), cache_prefix)
        if pred_key is not None and pred_key in base_cache:
            pred = base_cache[pred_key].copy()
        else:
            pred = walk_forward(fs, cols, model, cfg, y=y)
            pred = _append_live_origin(fs, cols, model, h, pred, cfg, y)
            if pred_key is not None:
                base_cache[pred_key] = pred.copy()
        hist_mean = pooled_mean_baseline(fs, h, y)
        if shrink > 0 and h >= DRIFT_FROM_HORIZON:
            pred = apply_drift_correction(pred, hist_mean, shrink, exempt=seoul)
        if z_rate is not None and seoul and h <= overlay_max_horizon:
            pred, slopes = apply_seoul_rate_overlay(pred, z_rate, h, dates, seoul)
            overlay_info[h] = {
                "slope": float(slopes.iloc[-1]) if len(slopes) else 0.0,
                "signal": float(z_rate.iloc[-1]) if np.isfinite(z_rate.iloc[-1]) else float("nan"),
                "rate_change_26w": float(z_base.iloc[-1]) if np.isfinite(z_base.iloc[-1]) else float("nan"),
                "cd_change_26w": float(z_cd.iloc[-1]) if z_cd is not None and np.isfinite(z_cd.iloc[-1]) else float("nan"),
                "rate_known_through": str(rate.known_through.date()),
                "rate_source": rate.source,
                "cd_known_through": str(cd.known_through.date()) if cd is not None else "",
            }
        lq, uq = CONFORMAL_LEVELS.get(h, (0.05, 0.95))
        if robust_intervals and h >= ROBUST_INTERVAL_FROM:
            floor = floor_mult * closed_abs_quantile(y, h, dates, at=pred.index.get_level_values("date"), centered=floor_centered)
            preds[h] = conformal_quantiles(pred, scale_from_vol(vol + INTERVAL_VOL_BUFFER, h), h, dates, lower_q=lq, upper_q=uq, window_weeks=260, half_width_floor=floor)
        else:
            preds[h] = conformal_quantiles(pred, scale_from_vol(vol, h), h, dates, lower_q=lq, upper_q=uq, window_weeks=260)
        bases[h] = pd.DataFrame(
            {
                "rw": baseline_predictions(fs, h, "rw").reindex(pred.index),
                "drift26": baseline_predictions(fs, h, "drift26").reindex(pred.index),
                "hist_mean": hist_mean.reindex(pred.index),
            }
        )
        contrib[h] = _ridge_contributions(fs, cols, h, y)
        if h in overlay_info and not contrib[h].empty:
            live = preds[h].xs(dates[-1], level="date")["overlay"].reindex(contrib[h].index).fillna(0.0) * 100.0
            contrib[h]["서울 금리 보정"] = live
    if progress:
        progress(len(anchors), len(anchors), "완료")
    settings = {"first_origin": first_origin, "refit_every": refit_every, "eval_step": eval_step, "anchors": list(anchors)}
    settings["seoul_rate_overlay"] = bool(overlay_info)
    settings["overlay_max_horizon"] = overlay_max_horizon
    settings["observed_only_labels"] = observed is not None
    settings["interval_target"] = INTERVAL_TARGET
    settings["target"] = target
    research = {"columns_override": list(columns)} if columns is not None else {}
    research.update({k: v for k, v in (("model_kind", model_kind if model_kind != "blend" else None), ("ridge_alpha_scale", ridge_alpha_scale if ridge_alpha_scale != 1.0 else None),
                                       ("train_window_weeks", train_window_weeks), ("half_life_weeks", half_life_weeks)) if v is not None})
    settings["research_options"] = research
    settings["external_features"] = [] if extra_features is None else list(extra_features.columns)
    settings["external_transform"] = extra_transform or {}
    settings["drift"] = {"shrink": shrink, "from_horizon": DRIFT_FROM_HORIZON, "exempt": "서울 28개 시계열"} if shrink > 0 else {}
    settings["robust_intervals"] = (
        {"from_horizon": ROBUST_INTERVAL_FROM, "vol_buffer": INTERVAL_VOL_BUFFER, "floor_q90_multiple": floor_mult, "floor_centered": floor_centered, "window_weeks": 260}
        if robust_intervals else {}
    )
    return EngineFit(fs.log_price, tuple(anchors), cols, preds, bases, contrib, kb.hierarchy, kb.fingerprint, dates[-1], use_macro, settings, overlay_info)


def model_spec(fit: EngineFit) -> dict:
    """Everything that defines the model apart from the data and the origin: the identity behind `model_spec_hash`.

    Per-origin quantities (the overlay slope, rate values, the last date, estimated coefficients) are deliberately absent, so the same
    model keeps the same specification as new weeks arrive.
    """
    import inspect

    from . import overlay as O

    s = fit.settings
    hgb_defaults = {k: v.default for k, v in inspect.signature(M.hgb_model).parameters.items() if v.default is not inspect.Parameter.empty}
    return {
        "engine_version": ENGINE_VERSION,
        "target": s.get("target", "sale"),
        "anchors": list(fit.anchors),
        "feature_columns": list(fit.columns),
        "pruned_features": sorted(PRUNED_FEATURES),
        "external_features": list(s.get("external_features", [])),
        "external_transform": s.get("external_transform", {}),
        "ridge": {"alpha_by_horizon": {str(k): v for k, v in RIDGE_ALPHA.items()}, "preprocess": "train-median impute, train mean/std (ddof=1), clip +/-5 sigma"},
        "hgb": {"defaults": hgb_defaults, "per_horizon_overrides": {str(k): v for k, v in HGB_KW.items()}},
        "blend": {"weights": "equal", "ridge_only_from_horizon": LONG_HORIZON},
        "seoul_rate_overlay": {
            "enabled": bool(s.get("seoul_rate_overlay")), "max_horizon": s.get("overlay_max_horizon"), "sigma_base": O.SIGMA_BASE, "sigma_cd": O.SIGMA_CD,
            "change_weeks": O.CHANGE_WEEKS, "rate_lag_days": O.RATE_LAG_DAYS, "min_train_rows": O.MIN_TRAIN_ROWS, "slope_sign_constraint": "<=0",
        },
        "drift": s.get("drift", {}),
        "intervals": {
            "target": s.get("interval_target", INTERVAL_TARGET), "conformal_levels": {str(k): list(v) for k, v in CONFORMAL_LEVELS.items()},
            "robust": s.get("robust_intervals", {}), "standard_window_weeks": 260, "min_calibration_rows": 400,
        },
        "training": {
            "first_origin": s.get("first_origin"), "refit_every_weeks": s.get("refit_every"), "eval_step_weeks": s.get("eval_step"),
            "min_train_rows": WFConfig.min_train_rows, "window": "expanding", "sample_weights": None, "observed_only_labels": bool(s.get("observed_only_labels")),
        },
        "random_seeds": {"hgb": hgb_defaults.get("seed", 0)},
        "data_policy": DATA_POLICY_VERSION,
        **({"research_options": s["research_options"]} if s.get("research_options") else {}),
    }


def _feature_group_map(fs: FeatureSet, cols: list[str]) -> dict[str, str]:
    out = {}
    for group, names in fs.groups.items():
        for n in names:
            out[n] = group
    for n in REL_FEATURES:
        out[n] = "market"
    return {c: out.get(c, "other") for c in cols}


GROUP_LABELS = {"own": "자체 모멘텀·변동성", "own2": "자체 모멘텀(보조)", "sentiment": "KB 심리지표", "sent2": "KB 심리지표(보조)", "sent3": "KB 심리 낙폭(고점 대비)", "market": "지역 상대강도", "macro": "거시지표", "jeonse": "전세"}


def _ridge_contributions(fs: FeatureSet, cols: list[str], h: int, y: pd.Series | None = None) -> pd.DataFrame:
    """Interpretability: the ridge half of the blend, decomposed into (coefficient x standardized feature) by group,
    at the live origin. Values are cumulative-return contributions in percentage points (relative to the mean forecast)."""
    from sklearn.linear_model import Ridge

    X = fs.X
    y = make_targets(fs.log_price, h) if y is None else y
    n = len(fs.log_price)
    date_pos = pd.Series(np.arange(n), index=fs.log_price.index)
    row_pos = date_pos.reindex(X.index.get_level_values("date")).to_numpy()
    usable = X[["r52", "vol52"]].notna().all(axis=1).to_numpy()
    tr = usable & y.notna().to_numpy() & (row_pos + h <= n - 1)
    live = usable & (row_pos == n - 1)
    if not live.any() or tr.sum() < 5000:
        return pd.DataFrame()
    from .models import _prepare

    a, b = _prepare(X.loc[tr, cols], X.loc[live, cols])
    yt = y.to_numpy()[tr]
    model = Ridge(alpha=RIDGE_ALPHA.get(h, 100000.0)).fit(a, yt - yt.mean())
    parts = b * model.coef_[None, :]
    gmap = _feature_group_map(fs, cols)
    frame = pd.DataFrame(parts, index=X.index[live].get_level_values("region"), columns=cols)
    grouped = frame.T.groupby(pd.Series(gmap)).sum().T * 100.0
    return grouped.rename(columns=GROUP_LABELS)


def _append_live_origin(fs: FeatureSet, cols: list[str], model_fn: M.ModelFn, h: int, pred: pd.DataFrame, cfg: WFConfig, y: pd.Series | None = None) -> pd.DataFrame:
    """Live-origin forecasts from a model fit on every label closed by the latest week.

    The walk-forward refits only every `refit_every` weeks, and when its evaluation grid happens to include the latest week that row
    comes from a model up to that many weeks old; it is replaced here, so the live forecast does not depend on where the grid falls.
    """
    last = fs.log_price.index[-1]
    X = fs.X
    y = make_targets(fs.log_price, h) if y is None else y
    date_pos = pd.Series(np.arange(len(fs.log_price)), index=fs.log_price.index)
    row_pos = date_pos.reindex(X.index.get_level_values("date")).to_numpy()
    usable = X[["r52", "vol52"]].notna().all(axis=1).to_numpy()
    tr = usable & y.notna().to_numpy() & (row_pos + h <= len(date_pos) - 1)
    live = usable & (row_pos == len(date_pos) - 1)
    if not live.any() or tr.sum() < cfg.min_train_rows:
        return pred
    last_pos = len(date_pos) - 1
    if cfg.train_window_weeks is not None:
        tr = tr & (row_pos > last_pos - cfg.train_window_weeks)
        if tr.sum() < cfg.min_train_rows:
            return pred
    if cfg.half_life_weeks is None:
        p = model_fn(X.loc[tr, cols], y.to_numpy()[tr], X.loc[live, cols])
    else:
        p = model_fn(X.loc[tr, cols], y.to_numpy()[tr], X.loc[live, cols], sample_weight=np.power(0.5, (last_pos - row_pos[tr]) / float(cfg.half_life_weeks)))
    extra = pd.DataFrame({"y": y.to_numpy()[live], "pred": p}, index=X.index[live])
    kept = pred[pred.index.get_level_values("date") != last] if len(pred) else pred
    return pd.concat([kept, extra]).sort_index()


@dataclass(frozen=True)
class RegionForecast:
    region: str
    horizon: int
    origin: pd.Timestamp
    last_value: float
    path: pd.DataFrame  # columns: date, p10, p50, p90 (index level)
    anchor_table: pd.DataFrame  # per anchor: pred/lo/hi cumulative return (pct)


def forecast_region(fit: EngineFit, region: str, horizon: int) -> RegionForecast:
    if region not in fit.log_price.columns:
        raise KeyError(region)
    last = fit.last_date
    last_level = float(np.exp(fit.log_price[region].iloc[-1]))
    rows = []
    for h in fit.anchors:
        df = fit.predictions[h]
        try:
            r = df.loc[(last, region)]
        except KeyError:
            continue
        if not np.isfinite(r["pred"]):
            continue
        lo = r["lo"] if np.isfinite(r["lo"]) else r["pred"]
        hi = r["hi"] if np.isfinite(r["hi"]) else r["pred"]
        rows.append({"h": h, "pred": float(r["pred"]), "lo": float(min(lo, r["pred"])), "hi": float(max(hi, r["pred"]))})
    if not rows:
        raise ValueError(f"{region}: 예측에 필요한 이력이 부족합니다.")
    table = pd.DataFrame(rows)
    steps = np.arange(1, horizon + 1)
    xs = np.concatenate([[0], table["h"].to_numpy(dtype=float)])

    def interp(col: str) -> np.ndarray:
        ys = np.concatenate([[0.0], table[col].to_numpy()])
        return np.interp(steps, xs, ys)

    dates = pd.date_range(last + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON")
    path = pd.DataFrame(
        {
            "date": dates,
            "p10": last_level * np.exp(interp("lo")),
            "p50": last_level * np.exp(interp("pred")),
            "p90": last_level * np.exp(interp("hi")),
        }
    )
    tbl = table.assign(pred_pct=(np.exp(table["pred"]) - 1) * 100, lo_pct=(np.exp(table["lo"]) - 1) * 100, hi_pct=(np.exp(table["hi"]) - 1) * 100)
    return RegionForecast(region, horizon, last, last_level, path, tbl[["h", "pred_pct", "lo_pct", "hi_pct"]])


def _interval_stats(df: pd.DataFrame) -> tuple[float, float, float]:
    """(coverage, mean width in pp, mean 90% interval score in pp) over rows that have a calibrated interval and a realised outcome."""
    d = df.dropna(subset=["lo", "hi", "y"])
    if d.empty:
        return float("nan"), float("nan"), float("nan")
    cover = float(((d["y"] >= d["lo"]) & (d["y"] <= d["hi"])).mean())
    return cover, float((d["hi"] - d["lo"]).mean() * 100), float(interval_score(d["y"], d["lo"], d["hi"]).mean() * 100)


def _coverage(df: pd.DataFrame) -> float:
    """Share of realised outcomes inside [lo, hi], counting only rows that actually have a calibrated interval."""
    d = df.dropna(subset=["lo", "hi", "y"])
    return float(((d["y"] >= d["lo"]) & (d["y"] <= d["hi"])).mean()) if len(d) else float("nan")


def validation_summary(fit: EngineFit, regions: tuple[str, ...] | None, horizons: tuple[int, ...] = (13, 26, 52)) -> pd.DataFrame:
    """Walk-forward accuracy vs simple baselines on the realised part of the engine's own predictions."""
    rows = []
    for h in horizons:
        if h not in fit.predictions:
            continue
        df = fit.predictions[h].join(fit.baselines[h])
        if regions is not None:
            df = df[df.index.get_level_values("region").isin(regions)]
        df = df.dropna(subset=["y", "pred", "drift26"])
        if df.empty:
            continue
        err = df["pred"] - df["y"]
        e_dr = df["drift26"] - df["y"]
        e_rw = df["rw"] - df["y"]
        raw_mae = float((df["pred_raw"] - df["y"]).abs().mean() * 100) if "pred_raw" in df else float("nan")
        pre_drift_mae = float((df["pred_model"] - df["y"]).abs().mean() * 100) if "pred_model" in df else float("nan")  # before the jeonse drift correction
        rows.append(
            {
                "horizon": h,
                "n": int(len(df)),
                "raw_model_MAE_pp": raw_mae,  # before the Seoul policy-rate overlay (equal to model_MAE_pp if none applied)
                "pre_drift_MAE_pp": pre_drift_mae,
                "model_MAE_pp": float(err.abs().mean() * 100),
                "drift26_MAE_pp": float(e_dr.abs().mean() * 100),
                "randomwalk_MAE_pp": float(e_rw.abs().mean() * 100),
                "histmean_MAE_pp": float((df["hist_mean"] - df["y"]).abs().mean() * 100) if "hist_mean" in df and df["hist_mean"].notna().any() else float("nan"),
                "skill_vs_drift26": float(1 - (err**2).mean() / (e_dr**2).mean()),
                "interval_coverage": _interval_stats(df)[0],
                "interval_width_pp": _interval_stats(df)[1],
                "interval_score90_pp": _interval_stats(df)[2],
                "interval_n": int(df[["lo", "hi"]].notna().all(axis=1).sum()),
                "from": df.index.get_level_values("date").min(),
                "to": df.index.get_level_values("date").max(),
            }
        )
    return pd.DataFrame(rows)
