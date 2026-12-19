"""K-HAI study for the Seoul sale forecasts (v9 PR B). The candidates, rules and adoption criteria are in validation_runs/v9_khai/preregistration.json,
which was committed before any candidate was fitted.

    python scripts/validate_khai.py fit    WORKBOOK --candidate K1a --lag 120 --work-dir work/      # one pooled-model fit (K0, K1a, K1b, K2, K6)
    python scripts/validate_khai.py stage2 WORKBOOK --lag 120 --work-dir work/                       # second-stage candidates K3-K5 on top of K0
    python scripts/validate_khai.py report WORKBOOK --work-dir work/ --out-dir validation_runs/v9_khai

`fit` runs are independent and can run in parallel (one thread each). The prediction frames stay in --work-dir (not committed); `report` writes the
tables, the adoption verdicts and the run metadata.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kbforecast.engine import fit_engine  # noqa: E402
from kbforecast.external import khai as khai_mod  # noqa: E402
from kbforecast.external.khai_features import build_extra_features, khai_residual_features, price_and_rate_quarterly, to_kb_panel_index, weekly_from_features, weekly_khai  # noqa: E402
from kbforecast.features import build_features  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel, seoul_region_keys  # noqa: E402
from kbforecast.overlay import load_base_rate, load_cd91, rate_signal_weekly  # noqa: E402
from kbforecast.research import evaluate as ev  # noqa: E402
from kbforecast.research.second_stage import second_stage  # noqa: E402
from kbforecast.research.sets import FREEZE_START, PHASES, SELECTION_END, region_sets  # noqa: E402
from kbforecast.runmeta import RunTimer, collect_metadata, describe_file, write_metadata  # noqa: E402

HORIZONS = (13, 26, 52, 78, 104)
KHAI_CSV = ROOT / "data" / "external" / "khai_regional_qy.csv"
POOLED = {"K1a": ["khai_level"], "K1b": ["khai_yoy"], "K2": ["khai_gap_national", "khai_dev20q"], "K6": ["khai_resid"]}
STAGE2 = {  # name -> (signal columns, per-coefficient upper bounds)
    "K3": (["z"], None), "K3s": (["z"], [0.0]), "K4": (["z", "z_x_rate"], None), "K4s": (["z", "z_x_rate"], [0.0, 0.0]),
    "K5a": (["z", "z_x_buyer13"], None), "K5b": (["z", "z_x_jsupply"], None),
}
LAMBDA = 1.0  # pre-registered ridge penalty of the second stage


def load_khai() -> pd.DataFrame:
    return pd.read_csv(KHAI_CSV, parse_dates=["observation_date", "published_at", "available_at"])


def _save(path: Path, obj: dict) -> None:
    path.write_bytes(pickle.dumps(obj))


def cmd_fit(args) -> None:
    timer = RunTimer()
    timer.__enter__()
    kb = parse_kb_panel(args.workbook.read_bytes())
    rate, cd = load_base_rate(None), load_cd91(None)
    extra, transform = None, None
    if args.candidate != "K0":
        khai_long = load_khai()
        fs = build_features(kb)
        names = POOLED[args.candidate]
        if args.candidate == "K6":
            price_q, rate_q = price_and_rate_quarterly(kb, rate)
            resid = khai_residual_features(khai_long, price_q, rate_q)
            weekly = weekly_from_features({"khai_resid": resid}, khai_long, kb.sale.index, ["khai_resid"], args.lag)
            extra = to_kb_panel_index(weekly, kb.hierarchy, fs.X.index, ["khai_resid"], prefix="ext_")
        else:
            extra = build_extra_features(kb, khai_long, fs.X.index, names, args.lag, prefix="ext_")
        transform = {"candidate": args.candidate, "features": names, "availability_lag_days": args.lag, "khai_sha256": describe_file(KHAI_CSV)["sha256"], "prefix": "ext_"}
    timer.lap("prepare")
    fit = fit_engine(kb, rate=rate, cd=cd, anchors=HORIZONS, target="sale", refit_every=args.refit_every, extra_features=extra, extra_transform=transform)
    timer.lap("fit")
    timer.__exit__()
    tag = f"{args.candidate}_lag{args.lag if args.candidate != 'K0' else 0}_r{args.refit_every}"
    _save(args.work_dir / f"{tag}.pkl", {"predictions": fit.predictions, "baselines": fit.baselines, "settings": fit.settings, "columns": fit.columns, "hierarchy": fit.hierarchy,
                                         "log_price_columns": list(fit.log_price.columns), "last_date": fit.last_date})
    meta = collect_metadata(
        script="scripts/validate_khai.py fit", workbook_sha256=kb.fingerprint,
        external_files={"khai_regional_qy.csv": describe_file(KHAI_CSV, note="HOUSTAT K-HAI latest vintage"), "base_rate.csv": describe_file(ROOT / "kbforecast/data/base_rate.csv"), "cd91.csv": describe_file(ROOT / "kbforecast/data/cd91.csv")},
        model_settings={"candidate": args.candidate, "lag_days": args.lag, **{k: v for k, v in fit.settings.items() if k != "anchors"}}, feature_columns=list(fit.columns), first_origin="2014-01-06",
        refit_every=args.refit_every, eval_step=2, sample_counts={f"h{h}_rows": int(fit.predictions[h]["y"].notna().sum()) for h in HORIZONS}, timer=timer,
        extra={"candidate": args.candidate, "availability_lag_days": args.lag},
    )
    write_metadata(args.work_dir, meta, f"{tag}.meta.json")
    print(f"{tag}: done in {meta['runtime_seconds']} s")


def _signals(kb, khai_long: pd.DataFrame, lag: int, rate, cd) -> pd.DataFrame:
    dates = kb.sale.index
    z = weekly_khai(khai_long, dates, ["khai_z20q"], lag)["서울"]["khai_z20q"].reindex(dates)
    rate_z = rate_signal_weekly(rate, cd, dates)
    buyer = kb.sentiment["buyer"]["서울특별시"].reindex(dates)
    d13 = buyer - buyer.shift(13)
    d13_std = (d13 - d13.expanding(52).mean()) / d13.expanding(52).std()
    js = kb.sentiment["jeonse_supply"]["서울특별시"].reindex(dates)
    js_dev = (js - js.rolling(156, min_periods=52).mean()) / js.rolling(156, min_periods=52).std()
    return pd.DataFrame({"z": z, "z_x_rate": z * rate_z, "z_x_buyer13": z * d13_std, "z_x_jsupply": z * js_dev}, index=dates)


def cmd_stage2(args) -> None:
    kb = parse_kb_panel(args.workbook.read_bytes())
    rate, cd = load_base_rate(None), load_cd91(None)
    khai_long = load_khai()
    base_path = args.work_dir / f"K0_lag0_r{args.refit_every}.pkl"
    base = pickle.loads(base_path.read_bytes())
    signals = _signals(kb, khai_long, args.lag, rate, cd)
    seoul = seoul_region_keys(kb.hierarchy) & set(kb.sale.columns)
    dates = kb.sale.index
    for name, (cols, upper) in STAGE2.items():
        preds, coefs = {}, {}
        for h in HORIZONS:
            out, c = second_stage(base["predictions"][h][["y", "pred", "pred_raw", "lo", "hi"] if "pred_raw" in base["predictions"][h] else ["y", "pred", "lo", "hi"]], signals[cols], h, dates, "서울특별시", seoul, LAMBDA, upper)
            preds[h], coefs[h] = out, c
        _save(args.work_dir / f"{name}_lag{args.lag}_r{args.refit_every}.pkl", {"predictions": preds, "baselines": base["baselines"], "coefficients": coefs, "settings": {"stage2": name, "signals": cols, "lambda": LAMBDA, "upper": upper}})
        print(name, "done")


def _load_all(work: Path, refit: int, lag: int) -> dict[str, dict]:
    frames: dict[str, dict] = {}
    for path in sorted(work.glob(f"*_r{refit}.pkl")):
        name, lag_part, _ = path.stem.rsplit("_", 2)
        file_lag = int(lag_part.replace("lag", ""))
        if name != "K0" and file_lag != lag:
            continue
        frames[name] = pickle.loads(path.read_bytes())
    return frames


def _verdict(table: pd.DataFrame, cand: str, seoul_name: str = "서울 28개 전체", all_name: str = "전국 전체") -> dict:
    t = table[table.candidate == cand]
    g = lambda h, s, p: t[(t.horizon == h) & (t.set == s) & (t.period == p)]["improve_vs_baseline_pct"].iloc[0] if len(t[(t.horizon == h) & (t.set == s) & (t.period == p)]) else np.nan  # noqa: E731
    res = {"candidate": cand, "seoul28_52w_improve_pct": g(52, seoul_name, "all"), "seoul28_26w_improve_pct": g(26, seoul_name, "all"), "seoul28_104w_improve_pct": g(104, seoul_name, "all"),
           "seoul28_52w_2020plus_improve_pct": g(52, seoul_name, "2020+")}
    res["c1_primary_52w_ge_3pct"] = bool(res["seoul28_52w_improve_pct"] >= 3.0)
    res["c2_direction_26_or_104"] = bool(res["seoul28_26w_improve_pct"] > 0 or res["seoul28_104w_improve_pct"] > 0)
    worst_all = min(g(h, all_name, "all") for h in HORIZONS)
    res["all_regions_worst_horizon_improve_pct"] = worst_all
    res["c3_all_regions_not_worse_than_1pct"] = bool(worst_all >= -1.0)
    res["c4_post2020_not_worse"] = bool(res["seoul28_52w_2020plus_improve_pct"] >= 0)
    phase = {p: g(52, seoul_name, p) for p in PHASES}
    res.update({f"phase_{p}": v for p, v in phase.items()})
    res["c5_at_least_3_of_4_phases_ok"] = bool(sum(v >= -1.0 for v in phase.values()) >= 3)
    res["c6_no_phase_worse_than_5pct"] = bool(all(v > -5.0 for v in phase.values()))
    keys = [k for k in res if k.startswith("c") and k[1].isdigit()]
    res["meets_all_criteria"] = bool(all(res[k] for k in keys))
    return res


def cmd_report(args) -> None:
    timer = RunTimer()
    timer.__enter__()
    kb = parse_kb_panel(args.workbook.read_bytes())
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    frames_by_name = _load_all(args.work_dir, args.refit_every, args.lag)
    sets = region_sets(kb.hierarchy, list(kb.sale.columns))
    seoul28 = sets["서울 28개 전체"]
    point, sig, intervals, internal = [], [], [], []
    for h in HORIZONS:
        frames = {n: d["predictions"][h][["y", "pred"] + [c for c in ("lo", "hi") if c in d["predictions"][h]]] for n, d in frames_by_name.items() if h in d["predictions"]}
        if "K0" not in frames:
            raise SystemExit("K0 predictions are missing; run `fit --candidate K0` first")
        base_extra = {"hist_mean": frames_by_name["K0"]["baselines"][h]["hist_mean"], "drift26": frames_by_name["K0"]["baselines"][h]["drift26"]}
        point.append(ev.evaluate(frames, "K0", h, sets, extra_baselines=base_extra))
        sig.append(ev.significance(frames, "K0", h, seoul28))
        intervals.append(ev.interval_table(frames, {"서울 28개 전체": seoul28, "전국 전체": sets["전국 전체"]}, h))
        idx = ev.common_rows(frames)
        early = idx[np.asarray(idx.get_level_values("date") <= SELECTION_END)]
        in_seoul = early[np.asarray(early.get_level_values("region").isin(seoul28))]
        for name, f in frames.items():
            e = (f.loc[in_seoul, "pred"] - f.loc[in_seoul, "y"]).abs()
            internal.append({"horizon": h, "candidate": name, "origins_until": SELECTION_END, "rows": len(in_seoul), "seoul28_MAE_pp": float(e.mean() * 100)})
    point_df, sig_df, int_df, internal_df = pd.concat(point, ignore_index=True), pd.concat(sig, ignore_index=True), pd.concat(intervals, ignore_index=True), pd.DataFrame(internal)
    internal_df["rank_within_horizon"] = internal_df.groupby("horizon")["seoul28_MAE_pp"].rank()
    verdicts = pd.DataFrame([_verdict(point_df, c) for c in point_df.candidate.unique() if c != "K0"])
    # statistical context for the primary comparison
    s52 = sig_df[(sig_df.horizon == 52) & (sig_df.period == "all")][["candidate", "MAE_diff_pp", "ci95_low", "ci95_high", "DM_p", "DM_p_holm", "origins"]].rename(columns={"origins": "origins_52w"})
    verdicts = verdicts.merge(s52, on="candidate", how="left")
    # nested sequential selection: each January choose the best candidate on labels closed before it, then score it on that year
    nested = []
    for h in HORIZONS:
        frames = {n: d["predictions"][h][["y", "pred"]] for n, d in frames_by_name.items() if h in d["predictions"]}
        idx = ev.common_rows(frames)
        idx = idx[np.asarray(idx.get_level_values("region").isin(seoul28))]
        dts = idx.get_level_values("date")
        for year in range(2018, 2027):
            start = pd.Timestamp(f"{year}-01-01")
            closed = idx[np.asarray(dts + pd.Timedelta(weeks=h) <= start)]
            now = idx[np.asarray((dts >= start) & (dts < start + pd.DateOffset(years=1)))]
            if len(closed) < 500 or len(now) == 0:
                continue
            maes = {n: float((f.loc[closed, "pred"] - f.loc[closed, "y"]).abs().mean()) for n, f in frames.items()}
            pick = min(maes, key=maes.get)
            nested.append({"horizon": h, "year": year, "selected": pick, "rows": len(now), "selected_MAE_pp": float((frames[pick].loc[now, "pred"] - frames[pick].loc[now, "y"]).abs().mean() * 100),
                           "K0_MAE_pp": float((frames["K0"].loc[now, "pred"] - frames["K0"].loc[now, "y"]).abs().mean() * 100)})
    nested_df = pd.DataFrame(nested)
    # availability-lag sensitivity for the pooled candidates
    lag_rows = []
    for lag in (90, 120, 150):
        other = _load_all(args.work_dir, args.refit_every, lag)
        for name in (*POOLED, *STAGE2):
            if name not in other or "K0" not in frames_by_name:
                continue
            for h in (26, 52, 104):
                frames = {"K0": frames_by_name["K0"]["predictions"][h][["y", "pred"]], name: other[name]["predictions"][h][["y", "pred"]]}
                idx = ev.common_rows(frames)
                m = np.asarray(idx.get_level_values("region").isin(seoul28))
                a, b = [(f.loc[idx[m], "pred"] - f.loc[idx[m], "y"]).abs().mean() * 100 for f in (frames["K0"], frames[name])]
                lag_rows.append({"candidate": name, "lag_days": lag, "horizon": h, "seoul28_K0_MAE": float(a), "seoul28_MAE": float(b), "improve_pct": float((1 - b / a) * 100)})
    lag_df = pd.DataFrame(lag_rows)
    for df, name in ((point_df, "point_metrics.csv"), (sig_df, "significance.csv"), (int_df, "interval_metrics.csv"), (internal_df, "selection_internal_until_2017.csv"), (verdicts, "adoption.csv"),
                     (nested_df, "nested_sequential_selection.csv"), (lag_df, "availability_lag_sensitivity.csv")):
        df.to_csv(out / name, index=False, float_format="%.5f")
    coef_rows = []
    for name, d in frames_by_name.items():
        for h, c in (d.get("coefficients") or {}).items():
            tail = c.iloc[-1].to_dict()
            coef_rows.append({"candidate": name, "horizon": h, "last_origin": str(c.index[-1].date()), **{k: float(v) for k, v in tail.items()}})
    pd.DataFrame(coef_rows).to_csv(out / "second_stage_last_coefficients.csv", index=False, float_format="%.6f")
    timer.__exit__()
    metas = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.work_dir.glob("*.meta.json"))}
    meta = collect_metadata(
        script="scripts/validate_khai.py report", workbook_sha256=kb.fingerprint,
        external_files={"khai_regional_qy.csv": describe_file(KHAI_CSV)}, model_settings={"horizons": list(HORIZONS), "second_stage_lambda": LAMBDA, "primary_lag_days": args.lag, "selection_end": SELECTION_END, "freeze_start": FREEZE_START},
        first_origin="2014-01-06", refit_every=args.refit_every, eval_step=2, sample_counts={"candidates": sorted(frames_by_name)}, timer=timer,
        extra={"fit_runs": {k: {"git": v["git"], "runtime_seconds": v["runtime_seconds"], "feature_columns": v["feature_columns"], "workbook_sha256": v["workbook_sha256"]} for k, v in metas.items()}},
    )
    write_metadata(out, meta)
    pd.set_option("display.width", 220)
    print(verdicts.round(2).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "stage2", "report"):
        p = sub.add_parser(name)
        p.add_argument("workbook", type=Path)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--lag", type=int, default=120)
        p.add_argument("--refit-every", type=int, default=39)
        if name == "fit":
            p.add_argument("--candidate", choices=["K0", *POOLED], required=True)
        if name == "report":
            p.add_argument("--out-dir", type=Path, default=ROOT / "validation_runs" / "v9_khai")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    {"fit": cmd_fit, "stage2": cmd_stage2, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
