"""Timing study: can a causal signal call the direction of the next 26 / 52 weeks better than following the last 26 weeks, after switching costs?

Fixed in validation_runs/timing_20261221/preregistration.json before any result. Usage:

    python scripts/research_timing.py WORKBOOK.xlsx --fit FIT.pkl --output-dir DIR

FIT.pkl holds the v8 walk-forward predictions of the same workbook (for the `engine` signal). Nothing here changes a forecast.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.evaluation import holm_adjust, nonoverlapping_positions, sign_flip_test  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel  # noqa: E402
from kbforecast.overlay import load_base_rate, rate_change_weekly  # noqa: E402
from kbforecast.timing import turning_alerts  # noqa: E402

HORIZONS = (26, 52)
FIRST_ORIGIN = pd.Timestamp("2014-01-06")
STEP, REFIT = 4, 26
FEATURES = ["r4", "r13", "r26", "r52", "accel", "gap52", "buyer", "buyer_d13", "buyer_d26", "txn", "txn_d13", "j13", "j26", "spread26", "jsupply", "rate_d26", "seoul_r26", "nation_r26"]
SIGNALS = ["momentum26", "engine", "alert", "ma52", "buyer13", "jeonse26", "rate26", "logit", "hgb"]
COSTS = (0.0, 0.02, 0.04)


def panel(kb):
    """Wide weekly frames of every feature for the city / gu series (NaN where the inputs were not observed)."""
    cities = [c for c in dict.fromkeys(kb.hierarchy.index[kb.hierarchy["level"].isin(["city", "gu"])]) if c in kb.sale.columns]

    def log_observed(frame, mask, cols):
        price = frame[cols].where(frame[cols] > 0)
        return np.log(price.where(mask[cols].reindex(price.index).fillna(False).astype(bool)))

    obs = kb.observed
    logp = log_observed(kb.sale, obs["sale"], cities)
    logj = log_observed(kb.jeonse, obs["jeonse"], cities)
    ref = log_observed(kb.sale, obs["sale"], ["서울특별시", "전국"])
    index = logp.index
    scope = kb.hierarchy["sentiment_scope"].reindex(cities)

    def sentiment(key):
        frame = kb.sentiment[key].reindex(index)
        return pd.DataFrame({c: frame[s] if s in frame else np.nan for c, s in scope.items()}, index=index)

    buyer, txn, jsupply = sentiment("buyer"), sentiment("sale_txn"), sentiment("jeonse_supply")
    rate = rate_change_weekly(load_base_rate(None), index, 26)
    r = {w: logp - logp.shift(w) for w in (4, 13, 26, 52)}
    j26 = logj - logj.shift(26)

    def spread_of(series):
        return pd.DataFrame(np.repeat(series.to_numpy()[:, None], len(cities), axis=1), index=index, columns=cities)

    values = {
        "r4": r[4], "r13": r[13], "r26": r[26], "r52": r[52], "accel": r[13] - r[26] / 2, "gap52": logp - logp.rolling(52, min_periods=40).mean(),
        "buyer": buyer, "buyer_d13": buyer - buyer.shift(13), "buyer_d26": buyer - buyer.shift(26), "txn": txn, "txn_d13": txn - txn.shift(13),
        "j13": logj - logj.shift(13), "j26": j26, "spread26": r[26] - j26, "jsupply": jsupply, "rate_d26": spread_of(rate),
        "seoul_r26": spread_of(ref["서울특별시"] - ref["서울특별시"].shift(26)), "nation_r26": spread_of(ref["전국"] - ref["전국"].shift(26)),
    }
    return cities, logp, values


def long(values, index_positions, cities, dates):
    frame = pd.concat({k: v.iloc[index_positions].stack(future_stack=True) for k, v in values.items()}, axis=1)
    frame.index.names = ["date", "region"]
    return frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    data = args.workbook.read_bytes()
    kb = parse_kb_panel(data)
    cities, logp, values = panel(kb)
    dates = logp.index
    fit = pickle.loads(args.fit.read_bytes())
    alerts = turning_alerts(np.exp(logp))  # +1 = sell, -1 = buy, 0 = none, per week
    state = alerts.replace(0, np.nan).ffill()  # last alert; NaN before the first one

    start = int(dates.searchsorted(FIRST_ORIGIN))
    train_grid = np.arange(int(dates.searchsorted(pd.Timestamp("2009-06-01"))), len(dates), STEP)
    origins = np.arange(start, len(dates), STEP)
    # the economic rule decides every h weeks: those dates are scored too, even where they fall between the 4-week grid points
    decision_grid = {h: np.arange(start, len(dates), h) for h in HORIZONS}
    all_positions = np.unique(np.concatenate([origins, *decision_grid.values()]))
    results, detail = {}, {}
    for h in HORIZONS:
        future = (logp.shift(-h) - logp)
        rows = long(values, train_grid, cities, dates)
        rows["y"] = future.iloc[train_grid].stack(future_stack=True).to_numpy()
        rows["pos"] = np.repeat(train_grid, len(cities))
        test = long(values, all_positions, cities, dates)
        test["y"] = future.iloc[all_positions].stack(future_stack=True).to_numpy()
        test["pos"] = np.repeat(all_positions, len(cities))
        probs = {"logit": np.full(len(test), np.nan), "hgb": np.full(len(test), np.nan)}
        for block in range(all_positions[0], all_positions[-1] + 1, REFIT):
            closed = rows[(rows["pos"] + h <= block) & rows["y"].notna()]
            target = (closed["y"] > 0).astype(int).to_numpy()
            where = ((test["pos"] >= block) & (test["pos"] < block + REFIT)).to_numpy()
            if len(closed) < 2000 or len(np.unique(target)) < 2 or not where.any():
                continue
            x, z = closed[FEATURES], test.loc[where, FEATURES]
            median = x.median()
            xs, zs = x.fillna(median), z.fillna(median)
            mu, sd = xs.mean(), xs.std().replace(0, 1.0)
            logit = LogisticRegression(C=0.1, max_iter=2000).fit((xs - mu) / sd, target)
            probs["logit"][where] = logit.predict_proba((zs - mu) / sd)[:, 1]
            hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500, early_stopping=False, random_state=0).fit(x, target)
            probs["hgb"][where] = hgb.predict_proba(z)[:, 1]

        # direction of each signal at every test row (True = up, NaN = not available)
        r26 = test["r26"]
        sig = pd.DataFrame(index=test.index)
        sig["momentum26"] = (r26 > 0).where(r26.notna())
        # the engine's walk-forward origins are not on a fixed 2-week phase (the parity shifts at every 39-week refit), so the signal at t is the latest
        # forecast made at or before t, at most one week earlier: known at t, and no date is dropped from the comparison
        wide = fit["predictions"][h]["pred"].unstack("region").reindex(index=dates, columns=cities).ffill(limit=1)
        pred = wide.iloc[all_positions].stack(future_stack=True)
        pred.index.names = ["date", "region"]
        pred = pred.reindex(test.index)
        sig["engine"] = (pred > 0).where(pred.notna())
        last = state.iloc[all_positions].stack(future_stack=True)
        last.index.names = ["date", "region"]
        last = last.reindex(test.index)
        sig["alert"] = pd.Series(np.where(last.notna(), (last == -1).astype(float), sig["momentum26"].astype(float)), index=test.index).where(last.notna() | r26.notna())
        for name, value in (("ma52", test["gap52"]), ("buyer13", test["buyer_d13"]), ("jeonse26", test["j26"])):
            sig[name] = (value > 0).where(value.notna())
        sig["rate26"] = (test["rate_d26"] <= 0).where(test["rate_d26"].notna())
        for name in ("logit", "hgb"):
            p = pd.Series(probs[name], index=test.index)
            sig[name] = (p > 0.5).where(p.notna())
        # identical evaluation rows for every signal: label known and all signals available
        available = test["y"].notna() & sig[SIGNALS].notna().all(axis=1)
        keep = available & test["pos"].isin(origins)  # accuracy and tests: the pre-registered 4-week origins
        d = test.loc[keep, ["y", "r26", "pos"]].copy()
        s = sig.loc[keep, SIGNALS].astype(bool)
        actual = d["y"] > 0
        hit = s.eq(actual, axis=0)
        turn = (d["r26"] > 0) != actual
        per_date = hit.astype(float).groupby(level="date").mean()
        table, tests = {}, []
        for name in SIGNALS:
            diff = (per_date[name] - per_date["momentum26"]).dropna()
            pos = nonoverlapping_positions(diff.index, h)
            flip = sign_flip_test(diff.to_numpy()[pos]) if name != "momentum26" else {"p": np.nan, "effective": 0, "total": 0}
            table[name] = {
                "hit_pct": float(hit[name].mean() * 100), "hit_turn_pct": float(hit[name][turn].mean() * 100), "hit_continue_pct": float(hit[name][~turn].mean() * 100),
                "up_share_pct": float(s[name].mean() * 100), "diff_vs_momentum_pp": float(diff.mean() * 100), "diff_nonoverlap_pp": float(diff.to_numpy()[pos].mean() * 100),
                "test_dates": int(len(pos)), "p_raw": float(flip["p"]),
            }
            if name in ("logit", "hgb"):
                table[name]["auc"] = float(roc_auc_score(actual, probs[name][keep.to_numpy()]))
        # economic value on non-overlapping decision dates
        decision = dates[decision_grid[h]]
        econ = {}
        use = available & test["pos"].isin(decision_grid[h])
        s_dec, y_dec = sig.loc[use, SIGNALS].astype(bool), test.loc[use, "y"]
        for name in SIGNALS + ["buy_and_hold"]:
            pos_up = s_dec[name] if name != "buy_and_hold" else pd.Series(True, index=s_dec.index)
            y = y_dec
            wide_up, wide_y = pos_up.unstack("region"), y.unstack("region")
            changes = wide_up.astype(float).diff().abs().fillna(wide_up.astype(float).iloc[[0]].abs()).where(wide_y.notna())
            row = {}
            for c in COSTS:
                ret = wide_y * wide_up.astype(float) - c * changes
                row[f"ann_return_pct_cost_{int(c*100)}pct"] = float(ret.stack().mean() * (52 / h) * 100)
            row["switches_per_region"] = float(changes.sum().mean())
            econ[name] = row
        results[h] = {"rows": int(keep.sum()), "origins": int(per_date.shape[0]), "turn_share_pct": float(turn.mean() * 100), "actual_up_share_pct": float(actual.mean() * 100), "signals": table, "economic": econ, "decision_dates": int(len(decision)), "decision_rows": int(use.sum())}
        detail[h] = per_date
    names = [(h, n) for h in HORIZONS for n in SIGNALS if n != "momentum26"]
    adjusted = holm_adjust([results[h]["signals"][n]["p_raw"] for h, n in names])
    for (h, n), p in zip(names, adjusted):
        row = results[h]["signals"][n]
        row["p_holm"] = p
        row["useful"] = bool(p < 0.05 and row["diff_nonoverlap_pp"] > 0 and results[h]["economic"][n]["ann_return_pct_cost_2pct"] > results[h]["economic"]["buy_and_hold"]["ann_return_pct_cost_2pct"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = {"workbook_sha256": hashlib.sha256(data).hexdigest(), "family_size": len(names), "results": {str(h): results[h] for h in HORIZONS}}
    (args.output_dir / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for h in HORIZONS:
        r = results[h]
        print(f"\n=== {h}주 | 평가 행 {r['rows']:,}, 기준일 {r['origins']}, 실제 상승 {r['actual_up_share_pct']:.0f}%, 반전 사례 {r['turn_share_pct']:.0f}% ===")
        t = pd.DataFrame(r["signals"]).T
        e = pd.DataFrame(r["economic"]).T
        t = t.join(e[["ann_return_pct_cost_0pct", "ann_return_pct_cost_2pct", "ann_return_pct_cost_4pct", "switches_per_region"]], how="outer").reindex(SIGNALS + ["buy_and_hold"])
        print(t[["hit_pct", "hit_turn_pct", "hit_continue_pct", "diff_nonoverlap_pp", "test_dates", "p_raw", "p_holm", "auc", "ann_return_pct_cost_0pct", "ann_return_pct_cost_2pct", "ann_return_pct_cost_4pct", "switches_per_region"] if "auc" in t else []].astype(float).round(2).to_string())


if __name__ == "__main__":
    main()
