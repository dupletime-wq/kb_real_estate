"""Backtest of the forecast corrections added in engine v8: jeonse drift correction and long-horizon prediction intervals.

    python scripts/validate_calibration.py path/to/KB_주간시계열.xlsx [--out-dir validation_runs]

For sale and jeonse the engine is fitted twice on the same workbook, exactly as the app does (Seoul rate overlay for sale only, refit every 39
weeks, observed-only labels): once with the corrections switched off (`drift_shrink=0`, `robust_intervals=False`) and once with the defaults.
Every comparison uses identical rows (an origin / region counts only if both versions have the outcome, and for intervals both an interval).

  * point forecasts: MAE and mean error (forecast - outcome) in percentage points of cumulative log return, plus the no-change forecast
  * intervals: share of outcomes inside the 90% interval, mean width (pp) and the 90% interval (Winkler) score (lower is better)
  * sets: all regions, the 28 Seoul series; periods: all (from 2014), 2014-19, 2020+, and the 2020-21 / 2022-23 / 2024+ regimes

The corrections were chosen on this same history (see README, "Backtest of v8 corrections"): treat the numbers as exploratory. The only evidence
free of that selection is the forward log (scripts/forecast_log.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast import engine as E  # noqa: E402
from kbforecast.forecastlog import git_commit  # noqa: E402
from kbforecast.intervals import interval_score  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel, seoul_region_keys  # noqa: E402
from kbforecast.overlay import load_base_rate, load_cd91  # noqa: E402

HORIZONS = (13, 26, 39, 52, 78, 104)
PERIODS = {
    "all": ("2014-01-01", "2100-01-01"), "2014-19": ("2014-01-01", "2019-12-31"), "2020+": ("2020-01-01", "2100-01-01"),
    "2020-21": ("2020-01-01", "2021-12-31"), "2022-23": ("2022-01-01", "2023-12-31"), "2024+": ("2024-01-01", "2100-01-01"),
}
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)


def select(df: pd.DataFrame, period: str, regions: str, seoul: set[str]) -> pd.DataFrame:
    dates = df.index.get_level_values("date")
    a, b = PERIODS[period]
    keep = np.asarray((dates >= a) & (dates <= b))
    if regions == "Seoul 28":
        keep &= np.asarray(df.index.get_level_values("region").isin(seoul))
    return df[keep]


def interval_row(d: pd.DataFrame) -> dict:
    return {
        "n": len(d), "coverage": float(((d["y"] >= d["lo"]) & (d["y"] <= d["hi"])).mean() * 100),
        "width": float((d["hi"] - d["lo"]).mean() * 100), "score90": float(interval_score(d["y"], d["lo"], d["hi"]).mean() * 100),
    }


def compare(target: str, old: E.EngineFit, new: E.EngineFit) -> tuple[pd.DataFrame, pd.DataFrame]:
    seoul = seoul_region_keys(new.hierarchy) & set(new.log_price.columns)
    point, interval = [], []
    for h in HORIZONS:
        po, pn = old.predictions[h], new.predictions[h]
        rows = po.dropna(subset=["y", "pred"]).index.intersection(pn.dropna(subset=["y", "pred"]).index)
        ivrows = po.dropna(subset=["y", "lo", "hi"]).index.intersection(pn.dropna(subset=["y", "lo", "hi"]).index)
        for period in PERIODS:
            for regions in ("all", "Seoul 28"):
                a, b = select(po.loc[rows], period, regions, seoul), select(pn.loc[rows], period, regions, seoul)
                if len(a):
                    point.append({
                        "target": target, "horizon": h, "period": period, "regions": regions, "n": len(a),
                        "MAE_before": float((a["pred"] - a["y"]).abs().mean() * 100), "MAE_after": float((b["pred"] - b["y"]).abs().mean() * 100),
                        "bias_before": float((a["pred"] - a["y"]).mean() * 100), "bias_after": float((b["pred"] - b["y"]).mean() * 100),
                        "no_change_MAE": float(a["y"].abs().mean() * 100),
                    })
                a, b = select(po.loc[ivrows], period, regions, seoul), select(pn.loc[ivrows], period, regions, seoul)
                if len(a):
                    ia, ib = interval_row(a), interval_row(b)
                    interval.append({
                        "target": target, "horizon": h, "period": period, "regions": regions, "n": ia["n"],
                        "coverage_before": ia["coverage"], "coverage_after": ib["coverage"], "width_before": ia["width"], "width_after": ib["width"],
                        "score_before": ia["score90"], "score_after": ib["score90"],
                    })
    point_df, interval_df = pd.DataFrame(point), pd.DataFrame(interval)
    point_df["MAE_change_pct"] = (point_df["MAE_after"] / point_df["MAE_before"] - 1) * 100
    interval_df["score_change_pct"] = (interval_df["score_after"] / interval_df["score_before"] - 1) * 100
    return point_df, interval_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("validation_runs"))
    args = parser.parse_args()

    kb = parse_kb_panel(args.workbook.read_bytes())
    run_dir = args.out_dir / f"calibration_{kb.last_date:%Y%m%d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "script": "scripts/validate_calibration.py", "git_commit": git_commit(Path(__file__).resolve().parents[1]), "data_fingerprint": kb.fingerprint,
        "last_date": str(kb.last_date.date()), "engine_version": E.ENGINE_VERSION, "drift_shrink": E.DRIFT_SHRINK, "drift_from_horizon": E.DRIFT_FROM_HORIZON,
        "robust_interval_from": E.ROBUST_INTERVAL_FROM, "interval_vol_buffer": E.INTERVAL_VOL_BUFFER, "interval_floor": E.INTERVAL_FLOOR, "interval_floor_centered": E.INTERVAL_FLOOR_CENTERED,
        "refit_every": 39, "eval_step": 2, "first_origin": "2014-01-06", "labels": "observed only",
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    points, intervals = [], []
    for target in ("sale", "jeonse"):
        model_kb = kb if target == "sale" else kb.swap_target()
        rate, cd = (load_base_rate(None), load_cd91(None)) if target == "sale" else (None, None)  # the app's overlay is sale-only
        print(f"[{target}] fitting without the corrections ...", flush=True)
        old = E.fit_engine(model_kb, rate=rate, cd=cd, target=target, drift_shrink=0.0, robust_intervals=False)
        print(f"[{target}] fitting with the corrections ...", flush=True)
        new = E.fit_engine(model_kb, rate=rate, cd=cd, target=target)
        p, i = compare(target, old, new)
        points.append(p)
        intervals.append(i)
    point, interval = pd.concat(points), pd.concat(intervals)
    point.to_csv(run_dir / "summary_point.csv", index=False, float_format="%.4f")
    interval.to_csv(run_dir / "summary_interval.csv", index=False, float_format="%.4f")
    for target in ("sale", "jeonse"):
        for regions in ("all", "Seoul 28"):
            sub = point[(point["target"] == target) & (point["regions"] == regions) & (point["period"] == "all")]
            print(f"\n[{target} / {regions}] point forecast, all origins from 2014: MAE and mean error (pp)")
            print(sub[["horizon", "n", "MAE_before", "MAE_after", "MAE_change_pct", "bias_before", "bias_after", "no_change_MAE"]].round(3).to_string(index=False))
            sub = interval[(interval["target"] == target) & (interval["regions"] == regions) & (interval["period"] == "all")]
            print(f"[{target} / {regions}] 90% intervals, all origins from 2014")
            print(sub[["horizon", "n", "coverage_before", "coverage_after", "width_before", "width_after", "score_before", "score_after", "score_change_pct"]].round(2).to_string(index=False))
    print(f"\nsaved to {run_dir}")


if __name__ == "__main__":
    main()
