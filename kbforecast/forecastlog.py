"""Pre-registered forward forecast log: freeze what the model said at each origin, score it once the future is observed.

Walk-forward results on one historical workbook are selected-on-the-same-data evidence (about two dozen candidate features were
tried, a few adopted). The only evidence that is free of that selection is a forecast written down *before* the outcome exists.

One logging run writes, per origin, target (sale / jeonse index) and model variant, two files:
  <origin>_<target>_<variant>_<spec hash>_<input hash>.csv   one row per (region, horizon): prediction, interval, baselines and the origin
                                                             index value the forecast was made against, in cumulative log-return units
  <origin>_<target>_<variant>_<spec hash>_<input hash>.json  metadata and the completion marker (it holds the CSV's SHA-256)
  * `model_spec_hash`     identifies the model (features, hyper-parameters, corrections, intervals, schedule, seeds, data policy);
                          it does not change when a new origin arrives or a coefficient is re-estimated
  * `input_snapshot_hash` identifies the data used (KB prices, sentiment, observation masks, hub weeks, rate series, extra external inputs),
                          by content: a changed value on the same date gives a different hash and therefore a separate file
Both files are written to a temporary name and renamed, the JSON last; a CSV without its JSON (or vice versa) is an unfinished run and is
moved to `_incomplete/` by `recover_log_dir`, never silently used. A repeat of the same inputs and model does nothing.
Files written before this scheme (`<origin>_<data id>.csv`, `<origin>_<data id>_<target>_<variant>_<config hash>.csv`) are still read.

A row counts as a forward forecast only if it was logged before its target date and not flagged as a backfill; everything else
(`kind` retrospective / backfill) is kept for reference but excluded from the official scores.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from .engine import CONFORMAL_LEVELS, ENGINE_VERSION, LONG_HORIZON, PRUNED_FEATURES, RIDGE_ALPHA, EngineFit, model_spec
from .hashing import canonical_hash, input_snapshot
from .intervals import interval_score
from .kb_panel import KBPanel, seoul_region_keys

# pred_raw: before the Seoul rate overlay; pred_model: the pooled model's own forecast, before the overlay and the jeonse drift correction;
# origin_value: the index level at the origin as it was known when the forecast was logged
LOG_COLUMNS = ["origin", "target", "variant", "region", "horizon", "target_date", "pred", "pred_raw", "pred_model", "lo", "hi", "rw", "drift26", "origin_value"]
TARGETS = ("sale", "jeonse")
SCHEMA_VERSION = 2
INCOMPLETE_DIR = "_incomplete"
REBASE_TOLERANCE = 0.005  # median relative change of the logged origin value that is read as an index rebase / re-basing of the whole series


def git_commit(repo: Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=10, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "")
    except Exception:  # not a git checkout (e.g. a packaged deployment)
        return "unknown"


def model_config(fit: EngineFit) -> dict:
    """The pre-v9 configuration record (kept in the metadata for continuity). It includes per-origin values (`overlay`: slope, rate dates), so
    its hash changes with every origin; use `model_spec(fit)` / `model_spec_hash` to identify a model."""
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


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "x"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- snapshot
def snapshot(fit: EngineFit, regions: set[str] | None = None, target: str = "sale", variant: str = "") -> pd.DataFrame:
    """Live-origin predictions of every anchor horizon for the chosen regions (default: all regions in the fit)."""
    frame, _ = snapshot_with_skips(fit, regions, target, variant)
    return frame


def snapshot_with_skips(fit: EngineFit, regions: set[str] | None = None, target: str = "sale", variant: str = "") -> tuple[pd.DataFrame, list[dict]]:
    """(rows, skipped): `skipped` lists every requested region that has no forecast for some horizon, with the reason."""
    origin = fit.last_date
    universe = list(fit.log_price.columns) if regions is None else [r for r in fit.log_price.columns if r in regions]
    origin_level = np.exp(fit.log_price.loc[origin]) if origin in fit.log_price.index else pd.Series(dtype=float)
    rows = []
    have: dict[str, set[int]] = {}
    for h in fit.anchors:
        df = fit.predictions[h].join(fit.baselines[h])
        try:
            live = df.xs(origin, level="date")
        except KeyError:
            continue
        live = live[live.index.isin(universe)]
        live = live[np.isfinite(live["pred"])]
        raw = live["pred_raw"] if "pred_raw" in live else live["pred"]
        model = live["pred_model"] if "pred_model" in live else raw
        for region in live.index:
            have.setdefault(region, set()).add(h)
        rows.append(
            pd.DataFrame(
                {
                    "origin": origin.date().isoformat(), "target": target, "variant": variant, "region": live.index, "horizon": h,
                    "target_date": (origin + pd.Timedelta(weeks=h)).date().isoformat(), "pred": live["pred"].to_numpy(),
                    "pred_raw": raw.to_numpy(), "pred_model": model.to_numpy(), "lo": live["lo"].to_numpy(), "hi": live["hi"].to_numpy(),
                    "rw": live["rw"].to_numpy(), "drift26": live["drift26"].to_numpy(), "origin_value": origin_level.reindex(live.index).to_numpy(),
                }
            )
        )
    frame = pd.concat(rows, ignore_index=True)[LOG_COLUMNS] if rows else pd.DataFrame(columns=LOG_COLUMNS)
    skipped = []
    for region in universe:
        missing = [h for h in fit.anchors if h not in have.get(region, set())]
        if not missing:
            continue
        level = origin_level.get(region, np.nan)
        reason = "no price at the origin week (series ended or not yet started)" if not np.isfinite(level) else "no forecast: not enough history for the features"
        skipped.append({"region": region, "reason": reason, "horizons_missing": missing})
    return frame, skipped


# ----------------------------------------------------------------------------- writing, atomically
def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def recover_log_dir(log_dir: Path, apply: bool = False) -> list[dict]:
    """Find unfinished runs: stray temp files, a CSV without its JSON, a JSON without its CSV, a CSV whose hash does not match the JSON.

    With `apply`, unfinished files are moved to `<log_dir>/_incomplete/` (temp files are removed); nothing is ever deleted otherwise and complete
    entries are never touched. Legacy files (JSON without `schema_version`) are not checked beyond pairing.
    """
    log_dir = Path(log_dir)
    problems: list[dict] = []
    if not log_dir.exists():
        return problems
    for tmp in sorted(log_dir.glob(".*.tmp-*")):
        problems.append({"file": tmp.name, "problem": "temporary file of an interrupted write", "action": "removed" if apply else "would remove"})
        if apply:
            tmp.unlink(missing_ok=True)
    stems = {p.stem for p in log_dir.glob("*.csv")} | {p.stem for p in log_dir.glob("*.json") if not p.name.startswith(".")}
    for stem in sorted(stems):
        csv, meta = log_dir / f"{stem}.csv", log_dir / f"{stem}.json"
        problem = ""
        if csv.exists() and not meta.exists():
            problem = "CSV without its JSON metadata"
        elif meta.exists() and not csv.exists():
            problem = "JSON metadata without its CSV"
        else:
            try:
                info = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                problem = "unreadable JSON metadata"
                info = {}
            if not problem and info.get("schema_version", 0) >= 2:
                if info.get("status") != "complete":
                    problem = "run not marked complete"
                elif info.get("csv_sha256") and info["csv_sha256"] != _sha256_file(csv):
                    problem = "CSV content does not match the recorded SHA-256"
        if problem:
            problems.append({"file": stem, "problem": problem, "action": f"moved to {INCOMPLETE_DIR}/" if apply else f"would move to {INCOMPLETE_DIR}/"})
            if apply:
                target_dir = log_dir / INCOMPLETE_DIR
                target_dir.mkdir(exist_ok=True)
                stamp = _now().strftime("%Y%m%dT%H%M%S")
                for p in (csv, meta):
                    if p.exists():
                        os.replace(p, target_dir / f"{p.stem}.{stamp}{p.suffix}")
    return problems


def find_logged(log_dirs, origin: str, target: str, variant: str, input_hash: str | None = None, data_fingerprint: str | None = None, spec_hash: str | None = None) -> str | None:
    """Name of an existing complete entry for this origin, target and variant in any of `log_dirs`, or None.

    Schema-2 entries match on the input snapshot hash (and the model specification hash if given). Entries written before schema 2 carry no input
    hash; they match on the workbook part of the data fingerprint, so an origin an old-format file already holds is not logged a second time.
    """
    for log_dir in log_dirs:
        for meta in Path(log_dir).glob("*.json") if Path(log_dir).exists() else []:
            if meta.name.startswith("."):
                continue
            try:
                info = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                continue
            if info.get("origin") != origin or not (Path(log_dir) / f"{meta.stem}.csv").exists():
                continue
            entry_variant = info.get("variant") or info.get("model_config", {}).get("engine_version")
            if info.get("target", "sale") != target or entry_variant != variant:
                continue
            if info.get("schema_version", 0) >= 2:
                if info.get("status") == "complete" and input_hash and info.get("input_snapshot_hash") == input_hash and (not spec_hash or info.get("model_spec_hash") == spec_hash):
                    return meta.stem
            elif data_fingerprint and str(info.get("data_fingerprint", "")).split("+")[0] == data_fingerprint.split("+")[0]:
                return meta.stem
    return None


def write_log(
    fit: EngineFit,
    kb: KBPanel,
    log_dir: Path,
    regions: set[str] | None = None,
    note: str = "",
    target: str | None = None,
    variant: str | None = None,
    *,
    rate=None,
    cd=None,
    extra_inputs: dict | None = None,
    logged_at: datetime | None = None,
    collected_at: datetime | None = None,
    kind: str = "prospective",
    new_data: bool | None = None,
    runtime_seconds: float | None = None,
    external_latest_release: dict | None = None,
    dry_run: bool = False,
    check_dirs: tuple[Path, ...] = (),
) -> tuple[Path | None, str]:
    """Persist the live forecasts. Returns (csv path, message); the path is None when this exact record already exists.

    `target` defaults to the fit's own ("sale" if none), `variant` to the engine version. `kind` is "prospective" for a normal run and
    "backfill" for a forecast reconstructed after the fact (kept, but never scored as forward). With `dry_run` nothing is written and the
    returned path is the file that would be created.
    """
    target = target or fit.settings.get("target", "sale")
    variant = variant or ENGINE_VERSION
    frame, skipped = snapshot_with_skips(fit, regions, target, variant)
    if frame.empty:
        return None, "기록할 예측이 없습니다."
    log_dir = Path(log_dir)
    spec = model_spec(fit)
    spec_hash = canonical_hash(spec)
    snap = input_snapshot(kb, rate, cd, extra_inputs, as_of=fit.last_date)
    origin = fit.last_date.date().isoformat()
    stem = f"{origin}_{_slug(target)}_{_slug(variant)}_{spec_hash[:8]}_{snap['input_snapshot_hash'][:8]}"
    csv, meta = log_dir / f"{stem}.csv", log_dir / f"{stem}.json"
    if csv.exists() and meta.exists():
        return None, f"이미 기록됨: {csv.name}"
    existing = find_logged((log_dir, *check_dirs), origin, target, variant, snap["input_snapshot_hash"], kb.fingerprint, spec_hash)
    if existing:
        return None, f"이미 기록됨({existing})"
    if dry_run:
        return csv, f"[dry-run] 기록 예정: {csv.name} ({len(frame)}행) — 파일을 쓰지 않았습니다"
    log_dir.mkdir(parents=True, exist_ok=True)
    if csv.exists() or meta.exists():  # a half-finished earlier attempt of this very record: set it aside, then write afresh
        recover_log_dir(log_dir, apply=True)
    logged_at = logged_at or _now()
    provenance = dict(kb.provenance or {})
    csv_bytes = frame.to_csv(index=False, float_format="%.6f").encode("utf-8")
    rate_through = None if rate is None else str(pd.Timestamp(rate.known_through).date())
    cd_through = None if cd is None else str(pd.Timestamp(cd.known_through).date())
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "origin": origin,
        "target": target,
        "variant": variant,
        "kind": kind,
        "logged_at_utc": _iso(logged_at),
        "collected_at_utc": _iso(collected_at or logged_at),
        "git_commit": git_commit(Path(__file__).resolve().parents[1]),
        "model_spec_hash": spec_hash,
        "input_snapshot_hash": snap["input_snapshot_hash"],
        "common_input_hash": snap["common_input_hash"],
        "rate_input_hash": snap["rate_input_hash"],
        "extra_input_hash": snap["extra_input_hash"],
        "data_fingerprint": kb.fingerprint,  # workbook sha256, plus the hub extension date and content hash if the hub was used
        "workbook_last_date": str(kb.sale.index.max().date()),
        "data_last_date": str(kb.sale.index.max().date()),
        "rate_last_date": rate_through,
        "cd_last_date": cd_through,
        "external_latest_release": external_latest_release or {},
        "region_count": int(frame["region"].nunique()),
        "forecast_count": int(len(frame)),
        "rows": int(len(frame)),
        "regions": int(frame["region"].nunique()),
        "skipped_regions": skipped,
        "proxied_scopes": list(provenance.get("proxied_scopes", [])),
        "hub_applied": bool(provenance.get("hub_applied", False)),
        "provenance": provenance,
        "new_data": new_data,
        "runtime_seconds": None if runtime_seconds is None else round(float(runtime_seconds), 1),
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "model_spec": spec,
        "model_config": model_config(fit),
        "note": note,
    }
    _atomic_write(csv, csv_bytes)
    _atomic_write(meta, json.dumps(metadata, ensure_ascii=False, indent=2, default=str).encode("utf-8"))
    return csv, f"기록 완료: {csv.name} ({len(frame)}행, 모델 사양 {spec_hash[:12]}, 입력 {snap['input_snapshot_hash'][:12]})"


# ----------------------------------------------------------------------------- reading
def load_log(log_dir: Path) -> pd.DataFrame:
    """All complete logged forecasts. Older files without target / variant / pred_model / target_date / origin_value columns are read as sale,
    the variant named by their metadata's engine version ("legacy" if none), pred_model = pred_raw, target_date = origin + horizon weeks.
    Files in `_incomplete/` and entries whose CSV does not match their recorded SHA-256 are skipped (see `recover_log_dir`)."""
    frames = []
    for csv in sorted(Path(log_dir).glob("*.csv")):
        sidecar = csv.with_suffix(".json")
        if not sidecar.exists():  # a CSV without its metadata is an unfinished run, never data (legacy files always had a JSON)
            continue
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("schema_version", 0) >= 2 and (meta.get("status") != "complete" or (meta.get("csv_sha256") and meta["csv_sha256"] != _sha256_file(csv))):
            continue
        f = pd.read_csv(csv, parse_dates=["origin"])
        if "target" not in f:
            f["target"] = meta.get("target", "sale")
        if "variant" not in f:
            f["variant"] = meta.get("variant") or meta.get("model_config", {}).get("engine_version") or "legacy"
        if "pred_model" not in f:
            f["pred_model"] = f["pred_raw"]
        if "target_date" not in f:
            f["target_date"] = f["origin"] + pd.to_timedelta(f["horizon"] * 7, unit="D")
        f["target_date"] = pd.to_datetime(f["target_date"])
        if "origin_value" not in f:
            f["origin_value"] = np.nan
        f = f.reindex(columns=LOG_COLUMNS)
        f.insert(0, "log_file", csv.name)
        f["logged_at_utc"] = pd.to_datetime(meta.get("logged_at_utc"), utc=True, errors="coerce")
        f["kind"] = meta.get("kind", "prospective")
        f["model_spec_hash"] = meta.get("model_spec_hash")
        f["input_snapshot_hash"] = meta.get("input_snapshot_hash")
        f["common_input_hash"] = meta.get("common_input_hash")
        frames.append(f)
    columns = ["log_file", *LOG_COLUMNS, "logged_at_utc", "kind", "model_spec_hash", "input_snapshot_hash", "common_input_hash"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


# ----------------------------------------------------------------------------- scoring
def score_log(log: pd.DataFrame, kb: KBPanel) -> pd.DataFrame:
    """Attach realised returns to logged forecasts whose target week has arrived, and say why a row was or was not scored.

    Added columns: `y` (realised cumulative log return, from the origin value logged with the forecast when there is one, else from the
    current origin price), `y_current` (always from the current, possibly revised, origin price), `origin_revised` (the logged origin value
    differs from today's), `forward_valid` (kind is prospective and the row was logged before its target date) and `invalid_reason`
    ("" for a scorable row). A row is scored only if the index of its own target (sale or jeonse) was a real, positive observation both at the
    origin week and at the target week (`kb.observed`; without a mask every non-missing value counts). If the logged origin values of an
    origin differ from the current ones by a common factor (an index rebase) its rows are not scored.
    """
    out = log.copy()
    for col, default in (("target", "sale"), ("variant", "legacy"), ("kind", "prospective"), ("origin_value", np.nan), ("logged_at_utc", pd.NaT)):
        if col not in out:
            out[col] = default
    out["target_date"] = pd.to_datetime(out["target_date"]) if "target_date" in out else out["origin"] + pd.to_timedelta(out["horizon"] * 7, unit="D")
    if out.empty:
        return out.assign(y=np.nan, y_current=np.nan, origin_revised=False, forward_valid=False, invalid_reason="")
    frames = {"sale": kb.sale, "jeonse": kb.jeonse}
    price = {name: frame.where(frame > 0) for name, frame in frames.items()}  # a zero or negative level is a missing value, as in features.py
    seen = {name: (kb.observed[name] if kb.observed is not None else frame.notna()) for name, frame in frames.items()}
    last_date = kb.sale.index.max()
    logged = pd.to_datetime(out["logged_at_utc"], utc=True, errors="coerce").dt.tz_convert(None)
    out["forward_valid"] = (out["kind"] == "prospective") & ((logged < out["target_date"]) | logged.isna())
    n = len(out)
    y, y_cur, reason = np.full(n, np.nan), np.full(n, np.nan), [""] * n
    for i, row in enumerate(out.itertuples()):
        p = price.get(row.target)
        if p is None or row.region not in p.columns:
            reason[i] = "unknown target or region"
            continue
        if row.target_date > last_date:
            reason[i] = "immature"
            continue
        if row.target_date not in p.index or row.origin not in p.index:
            reason[i] = "date not in the price index"
            continue
        p0, p1 = p.at[row.origin, row.region], p.at[row.target_date, row.region]
        if not (np.isfinite(p0) and np.isfinite(p1)):
            reason[i] = "non-positive or missing price"
            continue
        if not (seen[row.target].at[row.origin, row.region] and seen[row.target].at[row.target_date, row.region]):
            reason[i] = "price was carried forward, not observed"
            continue
        y_cur[i] = np.log(p1) - np.log(p0)
        ov = row.origin_value
        y[i] = np.log(p1) - np.log(ov) if np.isfinite(ov) and ov > 0 else y_cur[i]
    out["y"], out["y_current"] = y, y_cur
    ov = out["origin_value"].to_numpy(dtype=float)
    cur_origin = np.array([price[t].at[o, r] if (t in price and r in price[t].columns and o in price[t].index) else np.nan for t, o, r in zip(out["target"], out["origin"], out["region"])])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = ov / cur_origin
    out["origin_revised"] = np.isfinite(ratio) & (np.abs(np.log(ratio)) > 1e-6)
    rebased = pd.Series(ratio, index=out.index).groupby([out["origin"], out["target"]]).transform("median")
    is_rebase = np.isfinite(rebased) & (np.abs(rebased - 1.0) > REBASE_TOLERANCE)
    for i in np.flatnonzero(is_rebase.to_numpy() & np.isfinite(y)):
        y[i] = np.nan
        reason[i] = "possible index rebase: logged origin values differ by a common factor"
    out["y"] = y
    for i in np.flatnonzero(~out["forward_valid"].to_numpy() & np.isfinite(y)):
        reason[i] = "not a forward forecast (backfill or logged after its target date)"
    out["invalid_reason"] = reason
    return out


def official(scored: pd.DataFrame) -> pd.DataFrame:
    """Rows that count as forward results: realised, scorable and logged before their target date as a prospective record."""
    if scored.empty:
        return scored
    return scored[scored["y"].notna() & scored["forward_valid"].fillna(False).astype(bool)]


SUMMARY_COLUMNS = [
    "target", "variant", "set", "horizon", "origins", "n", "MAE_pp", "raw_MAE_pp", "model_MAE_pp", "drift26_MAE_pp", "rw_MAE_pp",
    "interval_coverage", "interval_width_pp", "interval_score90_pp",
]


def summarize(scored: pd.DataFrame, kb: KBPanel) -> pd.DataFrame:
    """Per target, variant and horizon: MAE of the logged forecast vs the random walk and the 26-week drift, interval coverage, width and score,
    for Seoul series and for all logged regions; official (forward, scorable) rows only. `model_MAE_pp` is the pooled model before the overlay
    and the jeonse correction."""
    done = official(scored)
    if done.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    done = done.assign(target=done["target"].fillna("sale") if "target" in done else "sale", variant=done["variant"].fillna("legacy") if "variant" in done else "legacy")
    if "pred_model" not in done:
        done = done.assign(pred_model=done["pred_raw"])
    seoul = seoul_region_keys(kb.hierarchy)
    rows = []
    for (target, variant), part in done.groupby(["target", "variant"]):
        for label, sub in (("서울", part[part["region"].isin(seoul)]), ("전체", part)):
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


KEY = ["origin", "target", "region", "horizon"]


def select_data_version(rows: pd.DataFrame, policy: str = "first") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve several logged versions of the same (origin, target, variant, region, horizon) -- a revised data snapshot logged later.

    Policy "first" (the default and the one used for headline results) keeps the version logged first; "latest" keeps the last. Returns
    (chosen rows, the other versions) so revisions are reported separately and never silently dropped or double counted. Ties on the logging
    time are broken by the input snapshot hash, so the choice is deterministic.
    """
    if rows.empty:
        return rows, rows.iloc[0:0]
    key = ["origin", "target", "variant", "region", "horizon"]
    ordered = rows.sort_values(["logged_at_utc", "input_snapshot_hash"], ascending=policy != "latest", na_position="last", kind="mergesort")
    dup = ordered.duplicated(key, keep="first")
    return ordered[~dup], ordered[dup]


def compare_variants(scored: pd.DataFrame, kb: KBPanel, base: str, new: str, policy: str = "first") -> pd.DataFrame:
    """Paired comparison of two variants on identical (origin, target, region, horizon) rows that have matured (official rows only).

    Per target, region set and horizon: MAE, mean error (forecast - outcome), interval coverage and 90% interval score of both, and the change
    of MAE and of the score in percent (negative = `new` is better). The pairing is one-to-one (pandas `validate="one_to_one"`): if a variant has
    several data versions for a key, `policy` ("first" / "latest") picks one before pairing. Pairs whose two sides were computed from different
    common KB input snapshots (both hashes known and different) are dropped; the counts are in `result.attrs`.
    """
    cols_out = ["target", "set", "horizon", "origins", "n", "MAE_base", "MAE_new", "MAE_change_pct", "bias_base", "bias_new",
                "coverage_base", "coverage_new", "score_base", "score_new", "score_change_pct"]
    done = official(scored)
    a, extra_a = select_data_version(done[done["variant"] == base], policy)
    b, extra_b = select_data_version(done[done["variant"] == new], policy)
    keep = KEY + ["y", "pred", "lo", "hi", "common_input_hash", "region"]
    keep = list(dict.fromkeys(keep))
    merged = a[keep].merge(b[keep], on=KEY, suffixes=("_a", "_b"), how="inner", validate="one_to_one")
    ha, hb = merged["common_input_hash_a"], merged["common_input_hash_b"]
    mismatch = ha.notna() & hb.notna() & (ha != hb)
    result_attrs = {"policy": policy, "paired": int((~mismatch).sum()), "dropped_input_mismatch": int(mismatch.sum()),
                    "other_versions_base": int(len(extra_a)), "other_versions_new": int(len(extra_b))}
    merged = merged[~mismatch]
    if merged.empty:
        out = pd.DataFrame(columns=cols_out)
        out.attrs.update(result_attrs)
        return out
    seoul = seoul_region_keys(kb.hierarchy)
    rows = []
    for target, mt in merged.groupby("target"):
        for label, ms in (("서울", mt[mt["region"].isin(seoul)]), ("전체", mt)):
            for h, g in ms.groupby("horizon"):
                if g.empty:
                    continue
                sa = interval_score(g["y_a"], g["lo_a"], g["hi_a"]).mean() * 100
                sb = interval_score(g["y_b"], g["lo_b"], g["hi_b"]).mean() * 100
                ma, mb = (g["pred_a"] - g["y_a"]).abs().mean() * 100, (g["pred_b"] - g["y_b"]).abs().mean() * 100
                rows.append({
                    "target": target, "set": label, "horizon": int(h), "origins": int(g["origin"].nunique()), "n": int(len(g)),
                    "MAE_base": float(ma), "MAE_new": float(mb), "MAE_change_pct": float((mb / ma - 1) * 100) if ma else float("nan"),
                    "bias_base": float((g["pred_a"] - g["y_a"]).mean() * 100), "bias_new": float((g["pred_b"] - g["y_b"]).mean() * 100),
                    "coverage_base": float(((g["y_a"] >= g["lo_a"]) & (g["y_a"] <= g["hi_a"])).mean()),
                    "coverage_new": float(((g["y_b"] >= g["lo_b"]) & (g["y_b"] <= g["hi_b"])).mean()),
                    "score_base": float(sa), "score_new": float(sb), "score_change_pct": float((sb / sa - 1) * 100) if sa else float("nan"),
                })
    out = pd.DataFrame(rows, columns=cols_out)
    out.attrs.update(result_attrs)
    return out
