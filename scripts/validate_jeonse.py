"""Jeonse-specific study (v9 PR C). Candidates, rules and adoption criteria: validation_runs/v9_jeonse/preregistration.json (committed before any fit).

    python scripts/validate_jeonse.py fit    WORKBOOK --candidate J2 --work-dir work/      # one engine fit (J0 J1 J2 J2D J3 J4 J8a J8b J8c ALPHA03 ALPHA3)
    python scripts/validate_jeonse.py post   WORKBOOK --work-dir work/                      # post-hoc candidates on J0: D0 D25 D75 J6 J7 and the interval variants I0-I4
    python scripts/validate_jeonse.py report WORKBOOK --work-dir work/ --out-dir validation_runs/v9_jeonse

Everything is jeonse only (target="jeonse" on the swap_target panel). Prediction frames stay in --work-dir; `report` writes the tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kbforecast.engine import fit_engine  # noqa: E402
from kbforecast.features import build_features, make_targets  # noqa: E402
from kbforecast.jeonse_features import column_sets, extra_features  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel, seoul_region_keys  # noqa: E402
from kbforecast.research import evaluate as ev  # noqa: E402
from kbforecast.research.jeonse_post import build_intervals, drift_variant, dynamic_drift, ensemble  # noqa: E402
from kbforecast.research.second_stage import second_stage  # noqa: E402
from kbforecast.research.sets import PHASES, SELECTION_END, region_sets  # noqa: E402
from kbforecast.runmeta import RunTimer, collect_metadata, write_metadata  # noqa: E402

HORIZONS = (13, 26, 52, 78, 104)
INTERVAL_HORIZONS = (52, 78, 104)
FIT_CANDIDATES = {  # name -> (column family or None, fit_engine options)
    "J0": (None, {}), "J1": ("own", {"model_kind": "ridge"}), "J2": ("own", {}), "J2D": ("relative", {}), "J3": ("sentiment", {}), "J4": ("cross_index", {}),
    "J8a": (None, {"half_life_weeks": 156.0}), "J8b": (None, {"half_life_weeks": 260.0}), "J8c": (None, {"train_window_weeks": 416}),
    "ALPHA03": (None, {"ridge_alpha_scale": 0.3}), "ALPHA3": (None, {"ridge_alpha_scale": 3.0}),
}
INTERVAL_VARIANTS = ("I0", "I1", "I2", "I3", "I4")
J9_ELIGIBLE = ("J1", "J2", "J2D", "J3", "J4", "J6", "J7", "J8a", "J8b", "J8c", "ALPHA03", "ALPHA3")  # as pre-registered; the drift-share variants D0/D25/D75 are not eligible


def _save(path: Path, obj: dict) -> None:
    path.write_bytes(pickle.dumps(obj))


def cmd_fit(args) -> None:
    timer = RunTimer()
    timer.__enter__()
    kb = parse_kb_panel(args.workbook.read_bytes()).swap_target()
    family, options = FIT_CANDIDATES[args.candidate]
    columns, extra = None, None
    if family:
        fs = build_features(kb)
        ex = extra_features(fs, kb.hierarchy)
        chosen = column_sets(fs, ex)[family]
        jx = [c for c in chosen if c.startswith("jx_")]
        columns = [c for c in chosen if not c.startswith("jx_")]
        extra = ex[jx] if jx else None
    timer.lap("prepare")
    fit = fit_engine(kb, anchors=HORIZONS, target="jeonse", refit_every=args.refit_every, columns=columns, extra_features=extra,
                     extra_transform={"candidate": args.candidate, "family": family} if extra is not None else None, **options)
    timer.lap("fit")
    timer.__exit__()
    tag = f"{args.candidate}_r{args.refit_every}"
    _save(args.work_dir / f"{tag}.pkl", {"predictions": fit.predictions, "baselines": fit.baselines, "settings": fit.settings, "columns": fit.columns})
    meta = collect_metadata(script="scripts/validate_jeonse.py fit", workbook_sha256=kb.fingerprint, model_settings={"candidate": args.candidate, "family": family, **{k: v for k, v in fit.settings.items() if k != "anchors"}},
                            feature_columns=list(fit.columns), first_origin="2014-01-06", refit_every=args.refit_every, eval_step=2,
                            sample_counts={f"h{h}_rows": int(fit.predictions[h]["y"].notna().sum()) for h in HORIZONS}, timer=timer, extra={"candidate": args.candidate})
    write_metadata(args.work_dir, meta, f"{tag}.meta.json")
    print(f"{tag}: done in {meta['runtime_seconds']} s")


def _national_signals(kb) -> pd.DataFrame:
    """Signals of J6 from the swapped panel's *original* jeonse index and survey (past values only): jeonse supply 52-week z and 26-week jeonse return z."""
    dates = kb.sale.index
    supply = kb.sentiment["jeonse_supply"]["전국"].reindex(dates)
    z_supply = (supply - supply.rolling(52, min_periods=26).mean()) / supply.rolling(52, min_periods=26).std()
    r26 = np.log(kb.sale["전국"].where(kb.sale["전국"] > 0)).diff(26)  # kb is the swapped panel: its 'sale' frame is the jeonse index
    z_r26 = (r26 - r26.expanding(52).mean()) / r26.expanding(52).std()
    return pd.DataFrame({"z_supply": z_supply, "z_r26": z_r26}, index=dates)


def cmd_post(args) -> None:
    kb = parse_kb_panel(args.workbook.read_bytes()).swap_target()
    dates = kb.sale.index
    seoul = seoul_region_keys(kb.hierarchy) & set(kb.sale.columns)
    j0 = pickle.loads((args.work_dir / f"J0_r{args.refit_every}.pkl").read_bytes())
    fs = build_features(kb)
    vol = 0.5 * fs.X["vol52"] + 0.5 * fs.X["vol13"]
    signals = _national_signals(kb)
    non_seoul = set(kb.sale.columns) - seoul
    out: dict[str, dict] = {}
    for name in ("D0", "D25", "D75", "J6", "J7"):
        preds = {}
        for h in HORIZONS:
            frame = j0["predictions"][h].copy()
            hm = j0["baselines"][h]["hist_mean"]
            if name in ("D0", "D25", "D75"):
                w = {"D0": 0.0, "D25": 0.25, "D75": 0.75}[name]
                preds[h] = drift_variant(frame, hm, w, seoul) if h >= 26 else frame
            elif name == "J7":
                preds[h] = dynamic_drift(frame, hm, h, dates, seoul)[0] if h >= 26 else frame
            else:
                preds[h], _ = second_stage(frame[["y", "pred", "lo", "hi"]], signals, h, dates, "전국", non_seoul, 1.0, None)
        out[name] = {"predictions": preds, "baselines": j0["baselines"]}
        _save(args.work_dir / f"{name}_r{args.refit_every}.pkl", out[name])
        print(name, "done")
    intervals = {}
    for h in INTERVAL_HORIZONS:
        y = make_targets(fs.log_price, h, kb.observed["sale"])
        frame = j0["predictions"][h][["y", "pred"]]
        intervals[h] = {v: build_intervals(frame, vol, y, dates, h, v)[["y", "pred", "lo", "hi"]] for v in INTERVAL_VARIANTS}
        print("intervals", h, "done")
    _save(args.work_dir / f"intervals_r{args.refit_every}.pkl", intervals)


def _load(work: Path, refit: int) -> dict[str, dict]:
    return {p.stem.rsplit("_r", 1)[0]: pickle.loads(p.read_bytes()) for p in sorted(work.glob(f"*_r{refit}.pkl")) if not p.stem.startswith("intervals")}


def _verdict(table: pd.DataFrame, cand: str) -> dict:
    t = table[table.candidate == cand]
    g = lambda h, s, p="all": (lambda x: float(x["improve_vs_baseline_pct"].iloc[0]) if len(x) else np.nan)(t[(t.horizon == h) & (t.set == s) & (t.period == p)])  # noqa: E731
    nat = {h: g(h, "전국 전체") for h in (26, 52)}
    best_h = max(nat, key=lambda h: nat[h] if nat[h] == nat[h] else -1e9)
    res = {"candidate": cand, "national_26w_improve_pct": nat[26], "national_52w_improve_pct": nat[52], "best_horizon": best_h}
    res["c1_national_ge_5pct_at_26_or_52"] = bool(max(nat.values()) >= 5.0)
    res["c2_non_seoul_regions_improve_same_horizon"] = bool(g(best_h, "서울 제외 개별 지역") > 0)
    seoul = {h: g(h, "서울 28개 전체") for h in (26, 52, 104)}
    res.update({f"seoul28_{h}w_improve_pct": v for h, v in seoul.items()})
    res["c3_seoul_not_worse_than_2pct"] = bool(min(seoul.values()) >= -2.0)
    surge, decline = g(best_h, "전국 전체", "2020-2021"), g(best_h, "전국 전체", "2022-2023")
    res.update({"phase_2020_2021_surge_improve_pct": surge, "phase_2022_2023_decline_improve_pct": decline})
    res["c4_no_phase_worse_than_5pct"] = bool(surge > -5.0 and decline > -5.0)
    n104 = t[(t.horizon == 104) & (t.set == "전국 전체") & (t.period == "all")]
    res["at104_national_MAE"] = float(n104["MAE"].iloc[0]) if len(n104) else np.nan
    res["at104_no_change_MAE"] = float(n104["no_change_MAE"].iloc[0]) if len(n104) else np.nan
    res["at104_beats_no_change"] = bool(res["at104_national_MAE"] < res["at104_no_change_MAE"])
    keys = [k for k in res if k[0] == "c" and k[1].isdigit()]
    res["meets_all_criteria"] = bool(all(res[k] for k in keys))
    return res


def _phase_diagnostics(swapped, cands: dict, sets: dict) -> pd.DataFrame:
    """Why does J0 err in the 2020-21 surge and the 2022-23 decline? Bias split into the model's own part and the drift correction, and the features
    that correlate most with the residual (pooled rank correlation over non-Seoul regions; a diagnostic of what the forecast failed to see, not a causal claim)."""
    fs = build_features(swapped)
    seoul = sets["서울 28개 전체"]
    rows = []
    for h in (26, 52):
        f = cands["J0"]["predictions"][h].join(cands["J0"]["baselines"][h][["hist_mean"]])
        f = f.dropna(subset=["y", "pred", "pred_model", "hist_mean"])
        f = f[~f.index.get_level_values("region").isin(seoul) & f.index.get_level_values("region").isin(sets["집계 제외 개별 지역"])]
        dates = f.index.get_level_values("date")
        for phase, (a, b) in {"2014-2019": ("2014-01-01", "2019-12-31"), "2020-2021": ("2020-01-01", "2021-12-31"), "2022-2023": ("2022-01-01", "2023-12-31"), "2024+": ("2024-01-01", "2100-01-01")}.items():
            g = f[np.asarray((dates >= a) & (dates <= b))]
            if g.empty:
                continue
            model_bias = float((g["pred_model"] - g["y"]).mean() * 100)
            drift_adj = float((g["pred"] - g["pred_model"]).mean() * 100)
            resid = (g["y"] - g["pred"])
            X = fs.X.reindex(g.index)
            corr = X.apply(lambda c: c.rank().corr(resid.rank()) if c.notna().sum() > 500 else np.nan).dropna()
            top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(4)
            rows.append({"horizon": h, "phase": phase, "rows": len(g), "mean_outcome_pp": float(g["y"].mean() * 100), "bias_model_before_correction_pp": model_bias, "drift_correction_pp": drift_adj,
                         "bias_after_correction_pp": model_bias + drift_adj, "top_residual_correlates": "; ".join(f"{k} ({v:+.2f})" for k, v in top.items())})
    return pd.DataFrame(rows)


def cmd_report(args) -> None:
    timer = RunTimer()
    timer.__enter__()
    kb = parse_kb_panel(args.workbook.read_bytes())
    swapped = kb.swap_target()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    sets = region_sets(kb.hierarchy, list(kb.sale.columns))
    cands = _load(args.work_dir, args.refit_every)
    point, sig, internal = [], [], []
    for h in HORIZONS:
        frames = {n: d["predictions"][h][["y", "pred"]] for n, d in cands.items() if h in d["predictions"]}
        # J9: the candidate with the lowest national MAE on origins up to 2017 (fixed rule), averaged 50:50 with J0
        idx = ev.common_rows(frames)
        early = idx[np.asarray(idx.get_level_values("date") <= SELECTION_END)]
        mae = {n: float((f.loc[early, "pred"] - f.loc[early, "y"]).abs().mean() * 100) for n, f in frames.items()}
        for n, v in mae.items():
            internal.append({"horizon": h, "candidate": n, "origins_until": SELECTION_END, "national_MAE_pp": v})
        pick = min((n for n in J9_ELIGIBLE if n in frames), key=lambda n: mae[n])
        frames["J9"] = ensemble([frames["J0"], frames[pick]])
        internal.append({"horizon": h, "candidate": "J9", "origins_until": SELECTION_END, "national_MAE_pp": np.nan, "ensemble_with": pick})
        base_extra = {"hist_mean": cands["J0"]["baselines"][h]["hist_mean"], "drift26": cands["J0"]["baselines"][h]["drift26"]}
        point.append(ev.evaluate(frames, "J0", h, sets, extra_baselines=base_extra))
        sig.append(ev.significance(frames, "J0", h, sets["전국 전체"]))
    point_df, sig_df, internal_df = pd.concat(point, ignore_index=True), pd.concat(sig, ignore_index=True), pd.DataFrame(internal)
    verdicts = pd.DataFrame([_verdict(point_df, c) for c in point_df.candidate.unique() if c != "J0"])
    s = sig_df[(sig_df.period == "all") & (sig_df.horizon.isin([26, 52]))].pivot_table(index="candidate", columns="horizon", values=["MAE_diff_pp", "DM_p", "DM_p_holm"])
    s.columns = [f"{a}_{b}w" for a, b in s.columns]
    verdicts = verdicts.merge(s.reset_index(), on="candidate", how="left")
    iv_rows, iv_verdicts = [], []
    intervals = pickle.loads((args.work_dir / f"intervals_r{args.refit_every}.pkl").read_bytes()) if (args.work_dir / f"intervals_r{args.refit_every}.pkl").exists() else {}
    j0 = cands["J0"]
    for h, variants in intervals.items():
        engine_lo = j0["predictions"][h]["lo"]
        check = float((variants["I0"]["lo"] - engine_lo.reindex(variants["I0"].index)).abs().max()) if engine_lo.notna().any() else np.nan
        iv_verdicts.append({"horizon": h, "I0_matches_engine_max_abs_diff": check})
        iv_rows.append(ev.interval_table(variants, {"전국 전체": sets["전국 전체"], "서울 28개 전체": sets["서울 28개 전체"], "서울 제외 개별 지역": sets["서울 제외 개별 지역"]}, h))
    interval_df = pd.concat(iv_rows, ignore_index=True) if iv_rows else pd.DataFrame()
    adopt_i = []
    if not interval_df.empty:
        nat = interval_df[(interval_df.set == "전국 전체")]
        for cand in INTERVAL_VARIANTS[1:]:
            row = {"candidate": cand}
            ok = []
            for h in INTERVAL_HORIZONS:
                a = nat[(nat.candidate == cand) & (nat.horizon == h) & (nat.period == "all")].iloc[0]
                b = nat[(nat.candidate == "I0") & (nat.horizon == h) & (nat.period == "all")].iloc[0]
                row.update({f"coverage_{h}w": a.coverage, f"score_change_{h}w_pct": (a.score90_pp / b.score90_pp - 1) * 100, f"width_change_{h}w_pct": (a.width_pp / b.width_pp - 1) * 100, f"worst_phase_coverage_{h}w": a.worst_phase_coverage})
                ok.append((0.87 <= a.coverage <= 0.93, a.score90_pp <= 0.95 * b.score90_pp, a.width_pp <= b.width_pp * 1.0001, a.worst_phase_coverage >= 0.80))
            row.update({"c1_coverage_87_93": all(o[0] for o in ok), "c2_score_5pct_better": all(o[1] for o in ok), "c3_not_wider": all(o[2] for o in ok), "c4_every_phase_ge_80": all(o[3] for o in ok)})
            row["meets_all_criteria"] = bool(row["c1_coverage_87_93"] and row["c2_score_5pct_better"] and row["c3_not_wider"] and row["c4_every_phase_ge_80"])
            adopt_i.append(row)
    adopt_i = pd.DataFrame(adopt_i)
    # nested yearly selection among the point candidates (national MAE)
    nested = []
    for h in (26, 52):
        frames = {n: d["predictions"][h][["y", "pred"]] for n, d in cands.items() if h in d["predictions"]}
        idx = ev.common_rows(frames)
        dts = idx.get_level_values("date")
        for year in range(2018, 2027):
            start = pd.Timestamp(f"{year}-01-01")
            closed = idx[np.asarray(dts + pd.Timedelta(weeks=h) <= start)]
            now = idx[np.asarray((dts >= start) & (dts < start + pd.DateOffset(years=1)))]
            if len(closed) < 2000 or len(now) == 0:
                continue
            maes = {n: float((f.loc[closed, "pred"] - f.loc[closed, "y"]).abs().mean()) for n, f in frames.items()}
            pick = min(maes, key=maes.get)
            nested.append({"horizon": h, "year": year, "selected": pick, "selected_MAE_pp": float((frames[pick].loc[now, "pred"] - frames[pick].loc[now, "y"]).abs().mean() * 100), "J0_MAE_pp": float((frames["J0"].loc[now, "pred"] - frames["J0"].loc[now, "y"]).abs().mean() * 100)})
    diag = _phase_diagnostics(swapped, cands, sets)
    diag.to_csv(out / "phase_diagnostics.csv", index=False, float_format="%.5f")
    for df, name in ((point_df, "point_metrics.csv"), (sig_df, "significance.csv"), (verdicts, "adoption_point.csv"), (internal_df, "selection_internal_until_2017.csv"), (interval_df, "interval_metrics.csv"),
                     (adopt_i, "adoption_intervals.csv"), (pd.DataFrame(iv_verdicts), "interval_I0_engine_check.csv"), (pd.DataFrame(nested), "nested_sequential_selection.csv")):
        df.to_csv(out / name, index=False, float_format="%.5f")
    timer.__exit__()
    metas = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.work_dir.glob("*.meta.json"))}
    meta = collect_metadata(script="scripts/validate_jeonse.py report", workbook_sha256=kb.fingerprint, model_settings={"horizons": list(HORIZONS), "selection_end": SELECTION_END},
                            first_origin="2014-01-06", refit_every=args.refit_every, eval_step=2, sample_counts={"candidates": sorted(cands)}, timer=timer,
                            extra={"fit_runs": {k: {"git": v["git"], "runtime_seconds": v["runtime_seconds"], "feature_count": len(v["feature_columns"]), "workbook_sha256": v["workbook_sha256"]} for k, v in metas.items()}})
    write_metadata(out, meta)
    pd.set_option("display.width", 220)
    print(verdicts[["candidate", "national_26w_improve_pct", "national_52w_improve_pct", "c1_national_ge_5pct_at_26_or_52", "c2_non_seoul_regions_improve_same_horizon", "c3_seoul_not_worse_than_2pct", "c4_no_phase_worse_than_5pct", "meets_all_criteria"]].round(2).to_string(index=False))
    if len(adopt_i):
        print(adopt_i.round(2).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "post", "report"):
        p = sub.add_parser(name)
        p.add_argument("workbook", type=Path)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--refit-every", type=int, default=39)
        if name == "fit":
            p.add_argument("--candidate", choices=list(FIT_CANDIDATES), required=True)
        if name == "report":
            p.add_argument("--out-dir", type=Path, default=ROOT / "validation_runs" / "v9_jeonse")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    {"fit": cmd_fit, "post": cmd_post, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
