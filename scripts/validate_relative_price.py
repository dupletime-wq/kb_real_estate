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
from kbforecast.relative_price import APPLIED, CANDIDATES, PARTIAL, SPEC, apply_relative_price  # noqa: E402

PERIODS = {"전체": ("2000-01-01", "2100-01-01"), "2014-19": ("2014-01-01", "2020-01-01"), "2020-21": ("2020-01-01", "2022-01-01"),
           "2022-23": ("2022-01-01", "2024-01-01"), "2024+": ("2024-01-01", "2100-01-01")}  # by forecast origin date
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
    ap.add_argument("--candidates", default=",".join(CANDIDATES), help=f"comma-separated, from {', '.join(CANDIDATES)}; or 'relative-price' for the original single-signal 50%% candidate")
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
    names = [c.strip() for c in args.candidates.split(",") if c.strip()]
    unknown = [n for n in names if n != "relative-price" and n not in CANDIDATES]
    if unknown:
        sys.exit(f"unknown candidate: {unknown}")
    seoul = seoul_region_keys(kb.hierarchy)
    rows = []
    for name in names:
        cand, diagnostics = apply_relative_price(fit, kb, signals=CANDIDATES.get(name))  # the same v8 predictions for every candidate: nothing is refitted
        for h in horizons:
            diagnostics[h]["table"].to_csv(out / f"origin_table_{name}_h{h}.csv", float_format="%.6f")
            a, b = fit.predictions[h], cand.predictions[h]
            keep = np.asarray(a.index.get_level_values("region").isin(seoul)) & a["y"].notna().to_numpy() & a["pred"].notna().to_numpy()  # identical rows for both
            origin = a.index.get_level_values("date")
            ea, eb = (a["pred"] - a["y"]).abs() * 100, (b["pred"] - b["y"]).abs() * 100
            status = b["rp_status"]
            for period, (lo, hi) in PERIODS.items():
                m = keep & np.asarray((origin >= lo) & (origin < hi))
                if not m.any():
                    continue
                rows.append({
                    "candidate": name, "horizon": h, "period": period, "series": int(a.index.get_level_values("region")[m].nunique()), "eval_rows": int(m.sum()),
                    "eval_origins": int(origin[m].nunique()), "MAE_v8_pp": float(ea[m].mean()), "MAE_pp": float(eb[m].mean()), "change_pct": float((eb[m].mean() / ea[m].mean() - 1) * 100),
                    "applied_rows": int((status[m] == APPLIED).sum()), "partial_rows": int(status[m].str.startswith(PARTIAL).sum()), "fallback_rows": int(status[m].str.startswith("v8_fallback").sum()),
                })
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    meta = {
        "script": "scripts/validate_relative_price.py", "git": _git(), "python": platform.python_version(), "workbook_sha256": workbook_sha, "workbook": args.workbook.name,
        "v8_predictions": source, "cache_problems": problems, "engine_version": ENGINE_VERSION, "walk_forward": V8_WALK_FORWARD, "candidate_spec": SPEC, "candidates": {n: CANDIDATES.get(n, "legacy: Seoul/Gyeonggi 0.5") for n in names}, "periods_by_origin": PERIODS,
        "packages": {m: __import__(m).__version__ for m in ("numpy", "pandas", "sklearn", "scipy")}, "runtime_seconds": round(time.time() - t0, 1),
        "last_origin_in_data": str(kb.sale.index.max().date()),
    }
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(f"v8 predictions: {source}; {meta['runtime_seconds']} s; output {out}")


if __name__ == "__main__":
    main()
