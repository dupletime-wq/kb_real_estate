"""Magnitude study: how far will the index still fall / rise over the next 26 / 52 weeks, and do the sentiment indices help say so?

Fixed in validation_runs/magnitude_20261221/preregistration.json before any result. Usage:

    python scripts/research_magnitude.py WORKBOOK.xlsx --output-dir DIR

Nothing here changes a forecast of the app.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.evaluation import holm_adjust, nonoverlapping_positions, sign_flip_test  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel  # noqa: E402
from kbforecast.overlay import load_base_rate, rate_change_weekly  # noqa: E402

HORIZONS = (26, 52)
QUANTILES = (0.1, 0.5, 0.9)
STEP, REFIT = 4, 52
SENTIMENT = ("buyer", "sale_txn", "jeonse_supply", "jeonse_txn")
PRICE = ["r4", "r13", "r26", "r52", "accel", "gap52", "dd52", "ru52", "vol13"]
SENT = [f"{k}_{s}" for k in SENTIMENT for s in ("lvl", "d13", "d26", "pct")]
MORE = ["j13", "j26", "spread26", "rate_d26", "seoul_r26", "nation_r26"]
SETS = {"price": PRICE, "price_sentiment": PRICE + SENT, "all": PRICE + SENT + MORE}
SHOW = ["서울특별시", "경기도", "광명시", "강남구", "노원구", "수원시", "영통구", "분당구", "과천시", "해운대구"]


def observed_log(frame: pd.DataFrame, mask: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    price = frame[cols].where(frame[cols] > 0)
    return np.log(price.where(mask[cols].reindex(price.index).fillna(False).astype(bool)))


def panel(kb, cols: list[str]):
    logp = observed_log(kb.sale, kb.observed["sale"], cols)
    logj = observed_log(kb.jeonse, kb.observed["jeonse"], cols)
    ref = observed_log(kb.sale, kb.observed["sale"], ["서울특별시", "전국"])
    index = logp.index
    scope = kb.hierarchy["sentiment_scope"].reindex(cols)
    r = {w: logp - logp.shift(w) for w in (4, 13, 26, 52)}
    peak = logp.rolling(52, min_periods=26).max()
    trough = logp.rolling(52, min_periods=26).min()
    feats = {"r4": r[4], "r13": r[13], "r26": r[26], "r52": r[52], "accel": r[13] - r[26] / 2, "gap52": logp - logp.rolling(52, min_periods=40).mean(),
             "dd52": logp - peak, "ru52": logp - trough, "vol13": logp.diff().rolling(13, min_periods=10).std()}
    for key in SENTIMENT:
        frame = kb.sentiment[key]  # from 2003: levels and percentiles need history before the price series starts
        lvl = frame
        derived = {"lvl": lvl, "d13": lvl - lvl.shift(13), "d26": lvl - lvl.shift(26), "pct": lvl.rolling(156, min_periods=104).rank(pct=True)}
        for name, wide in derived.items():
            wide = wide.reindex(index)
            feats[f"{key}_{name}"] = pd.DataFrame({c: wide[s] if s in wide else np.nan for c, s in scope.items()}, index=index)

    def spread_of(series):
        return pd.DataFrame(np.repeat(series.to_numpy()[:, None], len(cols), axis=1), index=index, columns=cols)

    j26 = logj - logj.shift(26)
    feats.update({"j13": logj - logj.shift(13), "j26": j26, "spread26": r[26] - j26,
                  "rate_d26": spread_of(rate_change_weekly(load_base_rate(None), index, 26)),
                  "seoul_r26": spread_of(ref["서울특별시"] - ref["서울특별시"].shift(26)), "nation_r26": spread_of(ref["전국"] - ref["전국"].shift(26))})
    return logp, feats


def forward_extremes(logp: pd.DataFrame, h: int):
    """Lowest (<=0) and highest (>=0) cumulative log return over the next h weeks; NaN unless the origin and at least 90% of the path were observed."""
    base = logp.to_numpy()
    low, high = np.zeros(base.shape), np.zeros(base.shape)
    seen = np.zeros(base.shape)
    for k in range(1, h + 1):
        later = np.full(base.shape, np.nan)
        later[:-k] = base[k:]
        step = later - base
        ok = np.isfinite(step)
        seen += ok
        low = np.where(ok, np.minimum(low, step), low)
        high = np.where(ok, np.maximum(high, step), high)
    usable = np.isfinite(base) & (seen >= 0.9 * h)
    usable[len(base) - h:] = False  # the window is not complete yet
    return (pd.DataFrame(np.where(usable, x, np.nan), index=logp.index, columns=logp.columns) for x in (low, high))


def stack(frames: dict, positions: np.ndarray) -> pd.DataFrame:
    out = pd.concat({k: v.iloc[positions].stack(future_stack=True) for k, v in frames.items()}, axis=1)
    out.index.names = ["date", "region"]
    out["pos"] = np.repeat(positions, frames[next(iter(frames))].shape[1])
    return out


def fit_quantiles(train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = []
    for q in QUANTILES:
        model = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=120, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=400, early_stopping=False, random_state=0)
        out.append(model.fit(train[cols], y).predict(test[cols]))
    return np.sort(np.column_stack(out), axis=1)  # no crossed quantiles


def pinball(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    d = y[:, None] - pred
    q = np.array(QUANTILES)
    return np.maximum(q * d, (q - 1) * d).mean(axis=1)


def lead_lag(kb) -> dict:
    """Weeks by which the buying-pressure / activity index turned before the price did (hindsight labels of 3% zigzag turns, scope-level regions)."""
    out = {}
    for key in ("buyer", "sale_txn"):
        leads = []
        for scope in [c for c in kb.sentiment[key].columns if c in kb.sale.columns]:
            price = kb.sale[scope].where(kb.sale[scope] > 0).where(kb.observed["sale"][scope].astype(bool)).dropna()
            logp = np.log(price)
            turns, direction, ext = [], 0, logp.index[0]
            for t, v in logp.items():
                if direction >= 0 and v > logp[ext] and direction == 1:
                    ext = t
                if direction == -1 and v < logp[ext]:
                    ext = t
                if direction == 0:
                    if v - logp.iloc[0] >= 0.03:
                        direction, ext = 1, t
                    elif logp.iloc[0] - v >= 0.03:
                        direction, ext = -1, t
                elif direction == 1 and logp[ext] - v >= 0.03:
                    turns.append((ext, "peak"))
                    direction, ext = -1, t
                elif direction == -1 and v - logp[ext] >= 0.03:
                    turns.append((ext, "trough"))
                    direction, ext = 1, t
            smooth = kb.sentiment[key][scope].rolling(4, min_periods=3).mean()
            for t, kind in turns:
                window = smooth.loc[t - pd.Timedelta(weeks=52):t + pd.Timedelta(weeks=26)].dropna()
                if len(window) < 40:
                    continue
                ext_date = window.idxmax() if kind == "peak" else window.idxmin()
                leads.append({"scope": scope, "turn": t.date().isoformat(), "kind": kind, "lead_weeks": int((t - ext_date).days // 7)})
        out[key] = leads
    return out


def diagnostics(kb, rows: dict, leads: dict) -> dict:
    """Post-hoc checks added after the first results (descriptive only, no test or rule depends on them)."""
    test, preds, truth = rows["test"], rows["preds"], rows["truth"]
    dates = test.index.get_level_values("date")
    city = test.index.get_level_values("region").isin(rows["cities"])
    out = {"note": "added after seeing the first results; descriptive only"}
    onset = {}
    for start, end in (("2021-07-01", "2021-12-31"), ("2022-01-01", "2022-06-30"), ("2022-07-01", "2022-12-31"), ("2023-01-01", "2023-06-30")):
        where = city & (dates >= start) & (dates <= end) & np.isfinite(truth[(52, "down")])
        y = np.expm1(truth[(52, "down")][where]) * 100
        entry = {"realised_mean_pct": float(y.mean())}
        for name in SETS:
            p = np.expm1(preds[(52, "down")][name][where]) * 100
            entry[name] = {"median_mean_pct": float(p[:, 1].mean()), "low10_mean_pct": float(p[:, 0].mean()), "worse_than_low10_pct": float((y < p[:, 0]).mean() * 100)}
        onset[f"{start[:7]}..{end[:7]}"] = entry
    out["downturn_2022_52w_further_fall"] = onset
    lead = {}
    for key, items in leads.items():
        records = []
        for x in items:
            price = np.log(kb.sale[x["scope"]].where(kb.sale[x["scope"]] > 0))
            turn = pd.Timestamp(x["turn"])
            record = {"kind": x["kind"], "sentiment": x["lead_weeks"]}
            for w in (4, 13):
                speed = price.diff(w).loc[turn - pd.Timedelta(weeks=52):turn + pd.Timedelta(weeks=26)].dropna()
                record[f"price_speed{w}"] = (turn - (speed.idxmax() if x["kind"] == "peak" else speed.idxmin())).days // 7
            records.append(record)
        table = pd.DataFrame(records)
        lead[key] = {kind: {"turns": int(len(g)), "median_lead_sentiment": float(g.sentiment.median()), "median_lead_price_speed4": float(g.price_speed4.median()),
                            "median_lead_price_speed13": float(g.price_speed13.median()), "sentiment_earlier_than_speed4_pct": float((g.sentiment > g.price_speed4).mean() * 100)}
                     for kind, g in table.groupby("kind")}
    out["lead_vs_price_momentum"] = lead
    return out


def analogs(logp: pd.DataFrame, feats: dict) -> dict:
    """Post-hoc, in-sample count (overlapping, co-moving regions): what followed rising prices at different buying-pressure levels."""
    down, up = forward_extremes(logp, 52)
    positions = np.arange(int(logp.index.searchsorted(pd.Timestamp("2009-06-01"))), len(logp), STEP)
    f = stack({"r26": feats["r26"], "buyer": feats["buyer_lvl"], "down": down, "up": up, "end": logp.shift(-52) - logp}, positions)
    bands = ((0, 45), (45, 60), (60, 80), (80, np.inf))
    now = pd.DataFrame({"r26": feats["r26"].iloc[-1], "buyer": feats["buyer_lvl"].iloc[-1]})
    out = {"note": "added after seeing the first results; descriptive, in-sample, overlapping windows"}
    for rise in (0.04, 0.08):
        g = f[(f.r26 > np.log1p(rise)) & f.down.notna() & f.buyer.notna()]
        rows = {}
        for lo, hi in bands:
            x = g[(g.buyer >= lo) & (g.buyer < hi)]
            if not len(x):
                continue
            years = x.index.get_level_values("date").year.value_counts().sort_index()
            rows[f"buyer_{lo}_{hi}"] = {"rows": int(len(x)), "fell_more_than_5pct_pct": float((x.down < np.log(0.95)).mean() * 100), "negative_after_52w_pct": float((x.end < 0).mean() * 100),
                                        "median_further_fall_pct": float(np.expm1(x.down).median() * 100), "median_further_rise_pct": float(np.expm1(x.up).median() * 100),
                                        "rows_by_year": {int(k): int(v) for k, v in years.items()}}
        hot = now[now.r26 > np.log1p(rise)]
        out[f"rose_more_than_{int(rise * 100)}pct_in_26w"] = {"history": rows, "regions_now": int(len(hot)), "regions_now_buyer_below_45": int((hot.buyer < 45).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--dump", type=Path, help="also pickle the row-level predictions and outcomes (for diagnostics)")
    args = ap.parse_args()
    data = args.workbook.read_bytes()
    kb = parse_kb_panel(data)
    cities = [c for c in dict.fromkeys(kb.hierarchy.index[kb.hierarchy["level"].isin(["city", "gu"])]) if c in kb.sale.columns]
    extra = [c for c in SHOW if c in kb.sale.columns and c not in cities]
    cols = cities + extra
    logp, feats = panel(kb, cols)
    dates = logp.index
    start = int(dates.searchsorted(pd.Timestamp("2014-01-06")))
    train_grid = np.arange(int(dates.searchsorted(pd.Timestamp("2009-06-01"))), len(dates), STEP)
    origins = np.arange(start, len(dates), STEP)
    test_positions = np.unique(np.append(origins, len(dates) - 1))
    test = stack(feats, test_positions)
    city_mask = test.index.get_level_values("region").isin(cities)
    preds, scores, summary = {}, {}, {}
    for h in HORIZONS:
        down, up = forward_extremes(logp, h)
        for target, wide in (("down", down), ("up", up)):
            y_train_frame = wide[cities]
            rows = stack(feats | {}, train_grid)
            rows = rows[rows.index.get_level_values("region").isin(cities)]
            rows["y"] = y_train_frame.iloc[train_grid].stack(future_stack=True).to_numpy()
            test_y = wide.iloc[test_positions].stack(future_stack=True).to_numpy()
            out = {name: np.full((len(test), 3), np.nan) for name in ["baseline", *SETS]}
            for block in range(origins[0], len(dates), REFIT):
                closed = rows[(rows["pos"] + h <= block) & rows["y"].notna()]
                where = ((test["pos"] >= block) & (test["pos"] < block + REFIT)).to_numpy()
                if len(closed) < 2000 or not where.any():
                    continue
                out["baseline"][where] = np.quantile(closed["y"], QUANTILES)
                for name, columns in SETS.items():
                    out[name][where] = fit_quantiles(closed, closed["y"].to_numpy(), test.loc[where], columns)
            preds[(h, target)] = out
            evaluate = city_mask & np.isfinite(test_y) & (test["pos"].isin(origins)).to_numpy()
            y = test_y[evaluate]
            frame = test.loc[evaluate, ["dd52", "ru52"]]
            falling = (frame["dd52"] <= -0.03).to_numpy()
            rebounding = ((frame["ru52"] >= 0.03) & (frame["dd52"] > -0.03)).to_numpy()
            table, per_date = {}, {}
            for name in out:
                p = out[name][evaluate]
                loss = pinball(y, p)
                per_date[name] = pd.Series(loss, index=frame.index).groupby(level="date").mean()
                row = {}
                for label, mask in (("all", np.ones(len(y), bool)), ("falling", falling), ("rebounding", rebounding)):
                    row[label] = {"rows": int(mask.sum()), "pinball_pct": float(loss[mask].mean() * 100), "median_mae_pp": float(np.abs(y[mask] - p[mask, 1]).mean() * 100),
                                  "coverage_10_90_pct": float(((y[mask] >= p[mask, 0]) & (y[mask] <= p[mask, 2])).mean() * 100)}
                table[name] = row
            scores[(h, target)] = per_date
            summary[(h, target)] = table
    tests = []
    for h in HORIZONS:
        for target in ("down", "up"):
            for name, base in (("price_sentiment", "price"), ("all", "baseline")):
                diff = (scores[(h, target)][name] - scores[(h, target)][base]).dropna()
                pos = nonoverlapping_positions(diff.index, h)
                flip = sign_flip_test(diff.to_numpy()[pos])
                base_loss = scores[(h, target)][base].loc[diff.index].to_numpy()[pos]
                tests.append({"horizon": h, "target": target, "comparison": f"{name} vs {base}", "improvement_pct": float(-diff.to_numpy()[pos].mean() / base_loss.mean() * 100),
                              "improvement_all_dates_pct": float(-diff.mean() / scores[(h, target)][base].loc[diff.index].mean() * 100), "test_dates": int(len(pos)), "p_raw": flip["p"]})
    for row, p in zip(tests, holm_adjust([t["p_raw"] for t in tests])):
        row["p_holm"] = p
    # the latest origin: what each model expects from here (city models; province rows are predicted with them too)
    truth = {(h, t): wide.iloc[test_positions].stack(future_stack=True).to_numpy() for h in HORIZONS for t, wide in zip(("down", "up"), forward_extremes(logp, h))}
    rows_out = {"test": test, "preds": preds, "truth": truth, "cities": cities}
    if args.dump:
        pd.to_pickle(rows_out, args.dump)
    last = dates[-1]
    current = []
    for region in SHOW:
        key = (last, region)
        if key not in test.index:
            continue
        i = test.index.get_loc(key)
        row = {"region": region, "dd52_pct": float(np.expm1(test.iloc[i]["dd52"]) * 100), "r26_pct": float(np.expm1(test.iloc[i]["r26"]) * 100)}
        for h in HORIZONS:
            for target in ("down", "up"):
                for name in ("price", "price_sentiment", "all"):
                    q = np.expm1(preds[(h, target)][name][i]) * 100
                    row[f"{target}{h}_{name}"] = [round(float(v), 1) for v in q]
        current.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    leads = lead_lag(kb)
    out = {"workbook_sha256": hashlib.sha256(data).hexdigest(), "origin": str(last.date()), "scores": {f"{h}_{t}": v for (h, t), v in summary.items()}, "tests": tests,
           "current": current, "lead_lag": leads}
    (args.output_dir / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    extra = diagnostics(kb, rows_out, leads) | {"analogs_52w": analogs(logp[cities], {k: v[cities] for k, v in feats.items()})}
    (args.output_dir / "diagnostics.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
