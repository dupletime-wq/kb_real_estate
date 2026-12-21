"""Seoul-28 MAE of v8 and of the "relative-price" candidate on identical evaluation rows (78 and 104 weeks, sale).

    python scripts/validate_relative_price.py 20261214_주간시계열.xlsx --output-dir validation_runs/relative_price_20261214 [--predictions K0.pkl]

`--predictions` is a pickle of the v8 walk-forward predictions ({"predictions", "baselines", "settings", ...}, as written by the research
runs). It is reused only if its metadata (`<name>.meta.json`) names this workbook's SHA256 and the v8 walk-forward settings and its row
counts match; otherwise the 78- and 104-week v8 predictions are generated once and saved in the output directory. No parameter is tuned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.engine import ENGINE_VERSION, EngineFit, fit_engine  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel, seoul_region_keys  # noqa: E402
from kbforecast.relative_price import APPLIED, SPEC, apply_relative_price  # noqa: E402

V8_WALK_FORWARD = {"first_origin": "2014-01-06", "refit_every": 39, "eval_step": 2, "observed_only_labels": True, "target": "sale"}


def _git() -> dict:
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1]).stdout.strip()  # noqa: E731
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _cache_problems(meta_path: Path, workbook_sha: str, predictions: dict) -> list[str]:
    """Reasons the cached v8 predictions cannot be used for this workbook (empty = they match)."""
    if not meta_path.exists():
        return [f"no metadata file {meta_path.name}"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    problems = []
    if meta.get("workbook_sha256") != workbook_sha:
        problems.append("workbook SHA256 differs")
    settings = meta.get("model_settings", {})
    for key, want in V8_WALK_FORWARD.items():
        if settings.get(key) != want:
            problems.append(f"setting {key}: cache {settings.get(key)!r}, v8 {want!r}")
    if settings.get("external_features"):
        problems.append("the cached run used extra features")
    counts = meta.get("sample_counts", {})
    for h in SPEC["horizons"]:
        have = int(predictions[h]["y"].notna().sum()) if h in predictions else -1
        if counts.get(f"h{h}_rows") != have:
            problems.append(f"h{h}: {have} labelled rows in the cache, {counts.get(f'h{h}_rows')} recorded")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True, help="must be new or empty; nothing existing is overwritten")
    ap.add_argument("--predictions", type=Path, help="cached v8 walk-forward predictions (pickle), reused if they match this workbook and the v8 settings")
    args = ap.parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; choose a new --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = args.workbook.read_bytes()
    workbook_sha = hashlib.sha256(data).hexdigest()
    kb = parse_kb_panel(data)

    source, problems = "generated", []
    cache = None
    if args.predictions:
        cache = pickle.loads(args.predictions.read_bytes())
        problems = _cache_problems(args.predictions.with_suffix(".meta.json"), workbook_sha, cache["predictions"])
        if problems:
            print("cached predictions NOT reused:", "; ".join(problems))
            cache = None
        else:
            source = f"cache {args.predictions.name} (sha256 {hashlib.sha256(args.predictions.read_bytes()).hexdigest()[:16]})"
    if cache is None:
        fit = fit_engine(kb, anchors=tuple(SPEC["horizons"]), target="sale")  # v8 defaults: first origin 2014-01-06, refit 39, eval step 2, observed-only labels
        (out / "v8_predictions.pkl").write_bytes(pickle.dumps({"predictions": fit.predictions, "baselines": fit.baselines, "settings": fit.settings, "columns": fit.columns}))
        predictions, baselines, settings, columns = fit.predictions, fit.baselines, fit.settings, fit.columns
    else:
        predictions, baselines, settings, columns = cache["predictions"], cache["baselines"], cache["settings"], cache["columns"]
    horizons = tuple(h for h in SPEC["horizons"] if h in predictions)
    fit = EngineFit(pd.DataFrame(columns=kb.sale.columns), horizons, list(columns), {h: predictions[h] for h in horizons}, {h: baselines[h] for h in horizons}, {},
                    kb.hierarchy, kb.fingerprint, kb.sale.index.max(), False, dict(settings), {})
    cand, diagnostics = apply_relative_price(fit, kb)

    seoul = seoul_region_keys(kb.hierarchy)
    rows = []
    for h in horizons:
        a, b = fit.predictions[h], cand.predictions[h]
        keep = np.asarray(a.index.get_level_values("region").isin(seoul)) & a["y"].notna().to_numpy() & a["pred"].notna().to_numpy()  # identical rows for both
        ea, eb = (a.loc[keep, "pred"] - a.loc[keep, "y"]).abs() * 100, (b.loc[keep, "pred"] - b.loc[keep, "y"]).abs() * 100
        status = b.loc[keep, "rp_status"]
        applied = (status == APPLIED).to_numpy()
        origins = a.index.get_level_values("date")[keep]
        rows.append({
            "horizon": h, "series": int(a.index.get_level_values("region")[keep].nunique()), "eval_rows": int(keep.sum()), "eval_origins": int(origins.nunique()),
            "first_origin": str(origins.min().date()), "last_origin": str(origins.max().date()),
            "MAE_v8_pp": float(ea.mean()), "MAE_candidate_pp": float(eb.mean()), "change_pct": float((eb.mean() / ea.mean() - 1) * 100),
            "applied_rows": int(applied.sum()), "applied_origins": int(pd.Series(origins[applied]).nunique()),
            "fallback_insufficient_origins_rows": int((status == "v8_fallback:insufficient_origins").sum()),
            "fallback_no_signal_rows": int((status == "v8_fallback:no_signal").sum()), "fallback_zero_denominator_rows": int((status == "v8_fallback:zero_denominator").sum()),
            "MAE_v8_applied_rows_pp": float(ea[applied].mean()) if applied.any() else float("nan"), "MAE_candidate_applied_rows_pp": float(eb[applied].mean()) if applied.any() else float("nan"),
        })
        diagnostics[h]["table"].to_csv(out / f"origin_table_h{h}.csv", float_format="%.6f")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    meta = {
        "script": "scripts/validate_relative_price.py", "git": _git(), "python": platform.python_version(), "workbook_sha256": workbook_sha, "workbook": args.workbook.name,
        "v8_predictions": source, "cache_problems": problems, "engine_version": ENGINE_VERSION, "walk_forward": V8_WALK_FORWARD, "candidate_spec": SPEC,
        "packages": {m: __import__(m).__version__ for m in ("numpy", "pandas", "sklearn", "scipy")}, "runtime_seconds": round(time.time() - t0, 1),
        "last_origin_in_data": str(kb.sale.index.max().date()),
    }
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summary[["horizon", "eval_rows", "eval_origins", "MAE_v8_pp", "MAE_candidate_pp", "change_pct", "applied_rows", "applied_origins"]].round(3).to_string(index=False))
    print(f"v8 predictions: {source}; {meta['runtime_seconds']} s; output {out}")


if __name__ == "__main__":
    main()
