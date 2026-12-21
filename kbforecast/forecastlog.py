"""Forward (pre-registered) prediction log: freeze what the model said at each origin, score it once the future is observed.

Walk-forward results on one historical workbook are selected-on-the-same-data evidence (about two dozen candidate features were
tried, a few adopted). The only evidence that is free of that selection is a forecast written down *before* the outcome exists.
Each logging run stores, per origin date, data snapshot, index (target: sale or jeonse) and model variant:
  <origin>_<data id>_<target>_<variant>_<config hash>.csv   one row per (region, horizon): prediction / interval / baselines, in cumulative log-return units
  <origin>_<data id>_<target>_<variant>_<config hash>.json  metadata: git commit, engine version, data fingerprint, model configuration, rate-data vintage
A second run with the same origin, data, target, variant and model configuration is a no-op; a different data revision, target, variant or
configuration is a new file, so point-in-time information is never overwritten and two model versions logged on the same origin never collide.
`score_log` evaluates matured rows against prices that were actually observed (sale rows against the sale index, jeonse rows against the jeonse
index); `compare_variants` pairs two variants on the same origin / region / horizon. Files written before targets and variants existed
(`<origin>_<data id>.csv`) are read as target "sale" and the variant named by their metadata's engine version.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import re

import numpy as np
import pandas as pd

from .engine import CONFORMAL_LEVELS, ENGINE_VERSION, LONG_HORIZON, PRUNED_FEATURES, RIDGE_ALPHA, EngineFit
from .intervals import interval_score
from .kb_panel import KBPanel, seoul_region_keys

# pred_raw: before the Seoul rate overlay; pred_model: the pooled model's own forecast, before the overlay and the jeonse drift correction
LOG_COLUMNS = ["origin", "target", "variant", "region", "horizon", "pred", "pred_raw", "pred_model", "lo", "hi", "rw", "drift26", "adjustment", "adjust_status"]
# `adjustment`: log-return amount a candidate's post-step added to `pred` (0 = none, or the v8 value was kept); `adjust_status`: "applied", "v8_fallback:<reason>" or "".
TARGETS = ("sale", "jeonse")


def git_commit(repo: Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=10, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "")
    except Exception:  # not a git checkout (e.g. a packaged deployment)
        return "unknown"


def model_config(fit: EngineFit) -> dict:
    """Everything that determines the forecast apart from the data; its hash identifies the frozen candidate."""
    config = {
        "engine_version": ENGINE_VERSION,
        "anchors": list(fit.anchors),
        "feature_columns": list(fit.columns),
        "pruned_features": sorted(PRUNED_FEATURES),
        "ridge_alpha": {str(k): v for k, v in RIDGE_ALPHA.items()},
        "conformal_levels": {str(k): list(v) for k, v in CONFORMAL_LEVELS.items()},
        "long_horizon_ridge_only_from": LONG_HORIZON,
        "settings": fit.settings,
        "overlay": fit.overlay,
    }
    config["hash"] = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return config


def snapshot(fit: EngineFit, regions: set[str] | None = None, target: str = "sale", variant: str = "", horizons: set[int] | None = None) -> pd.DataFrame:
    """Live-origin predictions of every anchor horizon (or of `horizons`) for the chosen regions (default: all regions in the fit)."""
    origin = fit.last_date
    rows = []
    for h in fit.anchors:
        if horizons is not None and h not in horizons:
            continue
        df = fit.predictions[h].join(fit.baselines[h])
        try:
            live = df.xs(origin, level="date")
        except KeyError:
            continue
        if regions is not None:
            live = live[live.index.isin(regions)]
        live = live[np.isfinite(live["pred"])]
        raw = live["pred_raw"] if "pred_raw" in live else live["pred"]
        model = live["pred_model"] if "pred_model" in live else raw
        rows.append(
            pd.DataFrame(
                {
                    "origin": origin.date().isoformat(), "target": target, "variant": variant, "region": live.index, "horizon": h, "pred": live["pred"].to_numpy(),
                    "pred_raw": raw.to_numpy(), "pred_model": model.to_numpy(), "lo": live["lo"].to_numpy(), "hi": live["hi"].to_numpy(),
                    "rw": live["rw"].to_numpy(), "drift26": live["drift26"].to_numpy(),
                    "adjustment": live["rp_adjustment"].to_numpy() if "rp_adjustment" in live else 0.0,
                    "adjust_status": live["rp_status"].to_numpy() if "rp_status" in live else "",
                }
            )
        )
    return pd.concat(rows, ignore_index=True)[LOG_COLUMNS] if rows else pd.DataFrame(columns=LOG_COLUMNS)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "x"


def write_log(
    fit: EngineFit, kb: KBPanel, log_dir: Path, regions: set[str] | None = None, note: str = "", target: str | None = None, variant: str | None = None,
    horizons: set[int] | None = None, extra_metadata: dict | None = None,
) -> tuple[Path | None, str]:
    """Persist the live forecasts. Returns (csv path or None if this origin + data + target + variant + configuration is already logged, message).

    `target` defaults to the fit's own ("sale" if it records none), `variant` to the engine version.
    """
    target = target or fit.settings.get("target", "sale")
    variant = variant or ENGINE_VERSION
    frame = snapshot(fit, regions, target, variant, horizons)
    if frame.empty:
        return None, "기록할 예측이 없습니다."
    config = model_config(fit)
    data_id = hashlib.sha256(kb.fingerprint.encode()).hexdigest()[:10]
    stem = f"{fit.last_date.date().isoformat()}_{data_id}_{_slug(target)}_{_slug(variant)}_{config['hash'][:8]}"
    csv, meta = Path(log_dir) / f"{stem}.csv", Path(log_dir) / f"{stem}.json"
    if csv.exists():
        return None, f"이미 기록됨: {csv.name}"
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    metadata = {
        "origin": fit.last_date.date().isoformat(),
        "target": target,
        "variant": variant,
        "logged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(Path(__file__).resolve().parents[1]),
        "data_fingerprint": kb.fingerprint,  # sha256 of the workbook, plus the hub extension date if the hub was used
        "workbook_last_date": str(kb.sale.index.max().date()),
        "rows": int(len(frame)),
        "regions": int(frame["region"].nunique()),
        "model_config": config,
        "note": note,
        **(extra_metadata or {}),
    }
    frame.to_csv(csv, index=False, float_format="%.6f")
    meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return csv, f"기록 완료: {csv.name} ({len(frame)}행, 모델 설정 {config['hash']})"


def load_log(log_dir: Path) -> pd.DataFrame:
    """All logged forecasts. Older files without target / variant / pred_model columns are read as sale, the variant named by their
    metadata's engine version ("legacy" if there is none), and pred_model = pred_raw."""
    frames = []
    for csv in sorted(Path(log_dir).glob("*.csv")):
        f = pd.read_csv(csv, parse_dates=["origin"])
        sidecar = csv.with_suffix(".json")
        meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        if "target" not in f:
            f["target"] = meta.get("target", "sale")
        if "variant" not in f:
            f["variant"] = meta.get("variant") or meta.get("model_config", {}).get("engine_version") or "legacy"
        if "pred_model" not in f:
            f["pred_model"] = f["pred_raw"]
        f = f.reindex(columns=LOG_COLUMNS)
        f["adjustment"] = f["adjustment"].fillna(0.0)  # files written before candidates could adjust forecasts had no adjustment
        f["adjust_status"] = f["adjust_status"].fillna("")  # an empty CSV cell is read as NaN
        f.insert(0, "log_file", csv.name)
        frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["log_file", *LOG_COLUMNS])


def score_log(log: pd.DataFrame, kb: KBPanel) -> pd.DataFrame:
    """Attach realised returns to logged forecasts whose target week has arrived; only actually observed prices count.

    A row is scored when the index of its own target (sale or jeonse) was a real observation both at the origin week and at origin + horizon
    weeks (`kb.observed`; if the panel carries no mask, every non-missing value counts). Errors are cumulative log-return differences.
    """
    if log.empty:
        return log.assign(target_date=pd.NaT, y=np.nan)
    out = log.copy()
    if "target" not in out:
        out["target"] = "sale"
    frames = {"sale": kb.sale, "jeonse": kb.jeonse}
    price = {name: np.log(frame.where(frame > 0)) for name, frame in frames.items()}  # a zero in the workbook is a missing value, as in features.py
    seen = {name: (kb.observed[name] if kb.observed is not None else frame.notna()) for name, frame in frames.items()}
    out["target_date"] = out["origin"] + pd.to_timedelta(out["horizon"] * 7, unit="D")
    y = np.full(len(out), np.nan)
    for i, row in enumerate(out.itertuples()):
        p = price.get(row.target)
        if p is None or row.region not in p.columns or row.target_date not in p.index or row.origin not in p.index:
            continue
        if not (seen[row.target].at[row.origin, row.region] and seen[row.target].at[row.target_date, row.region]):
            continue
        y[i] = p.at[row.target_date, row.region] - p.at[row.origin, row.region]
    out["y"] = y
    return out


SUMMARY_COLUMNS = [
    "target", "variant", "set", "horizon", "origins", "n", "MAE_pp", "raw_MAE_pp", "model_MAE_pp", "drift26_MAE_pp", "rw_MAE_pp",
    "interval_coverage", "interval_width_pp", "interval_score90_pp",
]


def _is_seoul(df: pd.DataFrame, seoul: set[str]) -> pd.Series:
    return df["region"].isin(seoul)


def summarize(scored: pd.DataFrame, kb: KBPanel) -> pd.DataFrame:
    """Per target, variant and horizon: MAE of the logged forecast vs the random walk and the 26-week drift, interval coverage, width and score,
    for Seoul series and for all logged regions. `model_MAE_pp` is the pooled model before the overlay and the jeonse correction."""
    done = scored.dropna(subset=["y"])
    if done.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    done = done.assign(target=done["target"].fillna("sale") if "target" in done else "sale", variant=done["variant"].fillna("legacy") if "variant" in done else "legacy")
    if "pred_model" not in done:
        done = done.assign(pred_model=done["pred_raw"])
    seoul = seoul_region_keys(kb.hierarchy)
    rows = []
    for (target, variant), part in done.groupby(["target", "variant"]):
        for label, sub in (("서울", part[_is_seoul(part, seoul)]), ("전체", part)):
            for h, g in sub.groupby("horizon"):
                rows.append(
                    {
                        "target": target, "variant": variant, "set": label, "horizon": int(h), "origins": int(g["origin"].nunique()), "n": int(len(g)),
                        "MAE_pp": float((g["pred"] - g["y"]).abs().mean() * 100), "raw_MAE_pp": float((g["pred_raw"] - g["y"]).abs().mean() * 100),
                        "model_MAE_pp": float((g["pred_model"] - g["y"]).abs().mean() * 100),
                        "drift26_MAE_pp": float((g["drift26"] - g["y"]).abs().mean() * 100), "rw_MAE_pp": float((g["rw"] - g["y"]).abs().mean() * 100),
                        "interval_coverage": float(((g["y"] >= g["lo"]) & (g["y"] <= g["hi"])).mean()),
                        "interval_width_pp": float((g["hi"] - g["lo"]).mean() * 100),
                        "interval_score90_pp": float(interval_score(g["y"], g["lo"], g["hi"]).mean() * 100),
                    }
                )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def compare_variants(scored: pd.DataFrame, kb: KBPanel, base: str, new: str) -> pd.DataFrame:
    """Paired comparison of two variants on identical (origin, target, region, horizon) rows that have matured.

    Per target, region set and horizon: MAE, mean error (forecast - outcome), interval coverage and 90% interval score of both, and the change
    of MAE and of the score in percent (negative = `new` is better). Rows missing in either variant are dropped.
    """
    cols = ["origin", "target", "region", "horizon"]
    done = scored.dropna(subset=["y"])
    a = done[done["variant"] == base].set_index(cols)
    b = done[done["variant"] == new].set_index(cols)
    keys = a.index.intersection(b.index)
    out_cols = ["target", "set", "horizon", "origins", "n", "MAE_base", "MAE_new", "MAE_change_pct", "bias_base", "bias_new",
                "coverage_base", "coverage_new", "score_base", "score_new", "score_change_pct"]
    if len(keys) == 0:
        return pd.DataFrame(columns=out_cols)
    a, b = a.loc[keys], b.loc[keys]
    seoul = seoul_region_keys(kb.hierarchy)
    rows = []
    for target in sorted(set(keys.get_level_values("target"))):
        in_target = np.asarray(keys.get_level_values("target") == target)
        for label in ("서울", "전체"):
            keep = in_target & (np.asarray(keys.get_level_values("region").isin(seoul)) if label == "서울" else True)
            for h in sorted(set(keys.get_level_values("horizon")[keep])):
                m = keep & np.asarray(keys.get_level_values("horizon") == h)
                x, z = a[m], b[m]
                if x.empty:
                    continue
                sa = interval_score(x["y"], x["lo"], x["hi"]).mean() * 100
                sb = interval_score(z["y"], z["lo"], z["hi"]).mean() * 100
                ma, mb = (x["pred"] - x["y"]).abs().mean() * 100, (z["pred"] - z["y"]).abs().mean() * 100
                rows.append({
                    "target": target, "set": label, "horizon": int(h), "origins": int(x.index.get_level_values("origin").nunique()), "n": int(len(x)),
                    "MAE_base": float(ma), "MAE_new": float(mb), "MAE_change_pct": float((mb / ma - 1) * 100) if ma else float("nan"),
                    "bias_base": float((x["pred"] - x["y"]).mean() * 100), "bias_new": float((z["pred"] - z["y"]).mean() * 100),
                    "coverage_base": float(((x["y"] >= x["lo"]) & (x["y"] <= x["hi"])).mean()), "coverage_new": float(((z["y"] >= z["lo"]) & (z["y"] <= z["hi"])).mean()),
                    "score_base": float(sa), "score_new": float(sb), "score_change_pct": float((sb / sa - 1) * 100) if sa else float("nan"),
                })
    return pd.DataFrame(rows, columns=out_cols)
