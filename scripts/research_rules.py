"""Buy / sell rules judged as trading rules: chosen on 2009-2018, scored once on 2019-2026.

Fixed in validation_runs/timing_rule_20261221/preregistration.json before any result. Usage:

    python scripts/research_rules.py WORKBOOK.xlsx --output-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.kb_panel import parse_kb_panel  # noqa: E402
from kbforecast.overlay import load_base_rate  # noqa: E402
from kbforecast.timing import turning_alerts  # noqa: E402

DESIGN = ("2009-04-06", "2018-12-31")
MODEL_DESIGN = ("2012-01-02", "2018-12-31")
HOLDOUT = ("2019-01-07", "2026-12-21")
LAG, COST = 4, 0.02


class Data:
    def __init__(self, kb):
        cities = [c for c in dict.fromkeys(kb.hierarchy.index[kb.hierarchy["level"].isin(["city", "gu"])]) if c in kb.sale.columns]
        price = kb.sale[cities].where(kb.observed["sale"][cities].astype(bool) & (kb.sale[cities] > 0))
        self.cities, self.dates = cities, price.index
        self.logp = np.log(price)
        self.filled = self.logp.ffill(limit=4)
        # weekly log return of each region; zero where it was not observed
        self.ret = self.filled.diff().fillna(0.0).to_numpy()
        self.seen = self.logp.notna().to_numpy()
        scope = kb.hierarchy["sentiment_scope"].reindex(cities)
        self.index = {}
        for key in ("buyer", "sale_txn"):
            frame = kb.sentiment[key].rolling(4, min_periods=3).mean().reindex(self.dates)
            self.index[key] = np.column_stack([frame[s] if s in frame else np.full(len(self.dates), np.nan) for s in scope])
            self.index[key + "_raw"] = kb.sentiment[key]
        self.change = {w: (self.filled - self.filled.shift(w)).to_numpy() for w in (4, 13, 26)}
        jeonse = kb.jeonse[cities].where(kb.observed["jeonse"][cities].astype(bool) & (kb.jeonse[cities] > 0))
        self.kb, self.jeonse26 = kb, (np.log(jeonse) - np.log(jeonse).shift(26)).to_numpy()
        self.scope = scope

    def window(self, span):
        return (self.dates >= span[0]) & (self.dates <= span[1])


def rule_grid(d: Data):
    """Every rule of the two threshold families, as parameter arrays."""
    design = d.window(DESIGN)
    q = {k: d.index[k][design][np.isfinite(d.index[k][design])] for k in ("buyer", "sale_txn")}
    rules = []
    for w, a, b in itertools.product((4, 13, 26), (0, 0.002, 0.005, 0.01), (0, 0.002, 0.005, 0.01)):
        rules.append({"family": "price_only", "w": w, "a": a, "b": b, "index": "buyer", "s_sell": np.inf, "s_buy": -np.inf, "floor": -np.inf, "ceil": np.inf})
        for key in ("buyer", "sale_txn"):
            level = lambda x: float(np.quantile(q[key], x))
            for ss, sb, fl, ce in itertools.product((0.25, 0.5, 0.75, None), (None, 0.25, 0.5, 0.75), (None, 0.10), (None, 0.90)):
                if ss is None and sb is None and fl is None and ce is None:
                    continue  # that is the price-only rule
                rules.append({"family": "price_sentiment", "w": w, "a": a, "b": b, "index": key,
                              "s_sell": np.inf if ss is None else level(ss), "s_buy": -np.inf if sb is None else level(sb),
                              "floor": -np.inf if fl is None else level(fl), "ceil": np.inf if ce is None else level(ce)})
    return rules


def signals(d: Data, rules: list[dict], t: int):
    """(sell, buy) of week t for every rule and region; a missing input never fires."""
    col = lambda name: np.array([r[name] for r in rules])[:, None]
    change = np.stack([d.change[w][t] for w in (4, 13, 26)])[np.searchsorted((4, 13, 26), [r["w"] for r in rules])]
    s = np.stack([d.index["buyer"][t], d.index["sale_txn"][t]])[[0 if r["index"] == "buyer" else 1 for r in rules]]
    s_sell, s_buy = col("s_sell"), col("s_buy")
    with np.errstate(invalid="ignore"):
        sell = ((change < -col("a")) & ((s < s_sell) | np.isinf(s_sell))) | (s < col("floor"))
        buy = ((change > col("b")) & ((s > s_buy) | np.isinf(s_buy))) | (s > col("ceil"))
    return sell, buy & ~sell


def positions(sell: np.ndarray, buy: np.ndarray) -> np.ndarray:
    """(T, R) boolean: invested after the signals of week t. Starts invested; sell wins a tie."""
    state = np.ones(sell.shape[1:], dtype=bool)
    out = np.empty(sell.shape, dtype=bool)
    for t in range(len(sell)):
        state = np.where(sell[t], False, np.where(buy[t], True, state))
        out[t] = state
    return out


def held(state: np.ndarray, lag: int) -> np.ndarray:
    """Position that earns the return of week t: decided by the signals of week t-1-lag or earlier."""
    out = np.ones_like(state)
    out[lag + 1:] = state[: len(state) - lag - 1]
    return out


def design_scores(d: Data, rules: list[dict]) -> np.ndarray:
    """Mean annual net return of every rule over the design window (one pass, no position history kept)."""
    design = d.window(DESIGN)
    k, r = len(rules), len(d.cities)
    state = np.ones((k, r), dtype=bool)
    queue = [np.ones((k, r), dtype=bool)] * (LAG + 1)
    previous = queue[0]
    total, switches = np.zeros(k), np.zeros(k)
    stop = int(np.flatnonzero(design)[-1])
    for t in range(stop + 1):
        position = queue.pop(0)  # decided LAG + 1 weeks ago
        if design[t]:
            moved = (position != previous) & d.seen[t]
            total += (position * d.ret[t]).sum(axis=1) - COST * moved.sum(axis=1)
            switches += moved.sum(axis=1)
        previous = position
        sell, buy = signals(d, rules, t)
        state = np.where(sell, False, np.where(buy, True, state))
        queue.append(state)
    weeks = d.seen[design].sum()
    return total / weeks * 52 - 1e-12 * switches


def model_probabilities(d: Data) -> dict:
    """Walk-forward P(index higher 26 weeks later), refit every 26 weeks on closed labels only."""
    T, r, h = len(d.dates), len(d.cities), 26
    buyer, txn = d.index["buyer"], d.index["sale_txn"]
    lag13 = lambda x: x - np.vstack([np.full((13, r), np.nan), x[:-13]])
    features = np.stack([d.change[4], d.change[13], d.change[26], (d.filled - d.filled.shift(52)).to_numpy(), buyer, lag13(buyer), txn, lag13(txn), d.jeonse26], axis=2)
    future = (d.logp.shift(-h) - d.logp).to_numpy()
    first = int(d.dates.searchsorted(pd.Timestamp(MODEL_DESIGN[0])))
    out = {"logit": np.full((T, r), np.nan), "hgb": np.full((T, r), np.nan)}
    for block in range(first, T, 26):
        rows = np.arange(int(d.dates.searchsorted(pd.Timestamp("2009-04-06"))), block - h + 1, 2)
        x, y = features[rows].reshape(-1, features.shape[2]), future[rows].reshape(-1)
        keep = np.isfinite(y) & np.isfinite(x[:, :3]).all(axis=1)
        x, target = x[keep], (y[keep] > 0).astype(int)
        test = features[block: block + 26]
        z = test.reshape(-1, features.shape[2])
        median = np.nanmedian(x, axis=0)
        xs, zs = np.where(np.isfinite(x), x, median), np.where(np.isfinite(z), z, median)
        mu, sd = xs.mean(axis=0), xs.std(axis=0)
        sd[sd == 0] = 1.0
        logit = LogisticRegression(C=0.1, max_iter=2000).fit((xs - mu) / sd, target)
        hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500, early_stopping=False, random_state=0).fit(x, target)
        ok = np.isfinite(z[:, :3]).all(axis=1)
        for name, p in (("logit", logit.predict_proba((zs - mu) / sd)[:, 1]), ("hgb", hgb.predict_proba(z)[:, 1])):
            out[name][block: block + 26] = np.where(ok, p, np.nan).reshape(len(test), r)
    return out


def evaluate(d: Data, state: np.ndarray, span, lag=LAG, cost=COST, cash=None) -> dict:
    """Weekly net return series (averaged over observed regions) and summary of a position history."""
    pos = held(state, lag)
    w = d.window(span)
    moved = np.vstack([np.zeros((1, pos.shape[1]), bool), pos[1:] != pos[:-1]]) & d.seen
    ret = pos * d.ret - cost * moved
    if cash is not None:
        ret = ret + (~pos) * cash[:, None]
    count = np.maximum(d.seen[w].sum(axis=1), 1)
    weekly = (ret[w] * d.seen[w]).sum(axis=1) / count
    equity = np.cumsum(np.where(d.seen[w], ret[w], 0.0), axis=0)
    drawdown = (np.maximum.accumulate(np.vstack([np.zeros((1, equity.shape[1])), equity]), axis=0)[1:] - equity).max(axis=0)
    years = w.sum() / 52
    return {"weekly": weekly, "annual_pct": float((ret[w] * d.seen[w]).sum() / d.seen[w].sum() * 52 * 100), "max_drawdown_pct": float(-np.expm1(-drawdown[d.seen[w].any(axis=0)]).mean() * 100),
            "switches_per_region_year": float(moved[w].sum() / len(d.cities) / years), "time_out_pct": float(((~pos[w]) & d.seen[w]).sum() / d.seen[w].sum() * 100)}


def bootstrap(diff: np.ndarray, block: int, reps: int = 5000) -> list[float]:
    """95% interval (annual %) of the mean weekly difference, circular block bootstrap."""
    rng = np.random.default_rng(20261221)
    n = len(diff)
    starts = rng.integers(n, size=(reps, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    return [float(x) for x in np.percentile(diff[idx].mean(axis=1) * 52 * 100, [2.5, 97.5])]


def zigzag(logp: pd.Series, size: float = np.log(1.10)):
    """Hindsight turning points: a peak / trough is confirmed by a 10% move the other way."""
    s = logp.dropna()
    turns, direction, lo, hi = [], 0, s.index[0], s.index[0]
    for t, v in s.items():
        if direction >= 0 and v > s[hi]:
            hi = t
        if direction <= 0 and v < s[lo]:
            lo = t
        if direction >= 0 and s[hi] - v >= size:
            turns.append((hi, "peak"))
            direction, lo = -1, t
        elif direction <= 0 and v - s[lo] >= size:
            turns.append((lo, "trough"))
            direction, hi = 1, t
    return turns


def turn_report(d: Data, state: np.ndarray) -> dict:
    """For each 10% turn in the holdout: when did the position actually change, and at what price?"""
    pos = held(state, LAG)
    out = {"peak": [], "trough": []}
    for j, city in enumerate(d.cities):
        s = d.filled[city]
        turns = zigzag(d.logp[city])
        for k, (t, kind) in enumerate(turns):
            if not (pd.Timestamp(HOLDOUT[0]) <= t <= pd.Timestamp(HOLDOUT[1])):
                continue
            i = d.dates.get_loc(t)
            end = d.dates.get_loc(turns[k + 1][0]) if k + 1 < len(turns) else len(d.dates) - 1
            want = kind == "trough"
            change = next((u for u in range(i + 1, end + 1) if pos[u, j] == want and pos[u - 1, j] != want), None)
            already = bool(pos[i, j] == want)
            move = s.iloc[end] - s.iloc[i]
            row = {"region": city, "turn": t.date().isoformat(), "already": already, "weeks": None, "price_move_at_signal_pct": None, "share_of_move_left_pct": None}
            if already:
                row.update(weeks=0, price_move_at_signal_pct=0.0, share_of_move_left_pct=100.0)
            elif change is not None:
                row.update(weeks=int(change - i), price_move_at_signal_pct=float(np.expm1(s.iloc[change - 1] - s.iloc[i]) * 100),
                           share_of_move_left_pct=float(np.clip((s.iloc[end] - s.iloc[change - 1]) / move, 0, 1) * 100) if move != 0 else None)
            out[kind].append(row)
    summary = {}
    for kind, rows in out.items():
        frame = pd.DataFrame(rows)
        hit = frame[frame.weeks.notna()]
        summary[kind] = {"turns": int(len(frame)), "signalled_pct": float(len(hit) / len(frame) * 100) if len(frame) else None,
                         "median_weeks": float(hit.weeks.median()) if len(hit) else None, "median_price_move_pct": float(hit.price_move_at_signal_pct.median()) if len(hit) else None,
                         "median_share_of_move_left_pct": float(hit.share_of_move_left_pct.median()) if len(hit) else None}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    data = args.workbook.read_bytes()
    d = Data(parse_kb_panel(data))
    rules = rule_grid(d)
    score = design_scores(d, rules)
    chosen, states = {}, {}
    for family in ("price_only", "price_sentiment"):
        ids = [i for i, r in enumerate(rules) if r["family"] == family]
        best = ids[int(np.argmax(score[ids]))]
        chosen[family] = dict(rules[best], design_annual_pct=float(score[best] * 100), candidates=len(ids))
        sell, buy = zip(*(signals(d, [rules[best]], t) for t in range(len(d.dates))))
        states[family] = positions(np.concatenate(sell), np.concatenate(buy))
    probs = model_probabilities(d)
    trials = []
    for name, p in probs.items():
        for lo, hi in itertools.product((0.2, 0.3, 0.4, 0.5), (0.5, 0.6, 0.7, 0.8)):
            with np.errstate(invalid="ignore"):
                state = positions(p < lo, (p > hi) & ~(p < lo))
            trials.append((evaluate(d, state, MODEL_DESIGN), name, lo, hi, state))
    best = max(trials, key=lambda x: (x[0]["annual_pct"], -x[0]["switches_per_region_year"]))
    chosen["model"] = {"model": best[1], "lo": best[2], "hi": best[3], "design_annual_pct": best[0]["annual_pct"], "candidates": len(trials)}
    states["model"] = best[4]
    # references, not tuned
    states["always_hold"] = np.ones((len(d.dates), len(d.cities)), bool)
    alerts = turning_alerts(np.exp(d.logp)).to_numpy()
    states["app_alert"] = positions(alerts == 1, alerts == -1)

    rate = load_base_rate(None).frame
    cash = pd.merge_asof(pd.DataFrame({"date": d.dates}), rate.sort_values("date"), on="date").iloc[:, -1].to_numpy() / 100 / 52
    holdout = {name: evaluate(d, s, HOLDOUT) for name, s in states.items()}
    result = {}
    for name, value in holdout.items():
        row = {k: v for k, v in value.items() if k != "weekly"}
        row["design_annual_pct"] = evaluate(d, states[name], MODEL_DESIGN if name == "model" else DESIGN)["annual_pct"]
        for ref in ("always_hold", "price_only"):
            diff = value["weekly"] - holdout[ref]["weekly"]
            row[f"excess_vs_{ref}_pct"] = float(diff.mean() * 52 * 100)
            for block in (26, 52):
                row[f"ci{block}_vs_{ref}"] = bootstrap(diff, block)
        row["sensitivity"] = {"lag0": evaluate(d, states[name], HOLDOUT, lag=0)["annual_pct"], "lag13": evaluate(d, states[name], HOLDOUT, lag=13)["annual_pct"],
                              "cost0": evaluate(d, states[name], HOLDOUT, cost=0.0)["annual_pct"], "cost4": evaluate(d, states[name], HOLDOUT, cost=0.04)["annual_pct"],
                              "cash_policy_rate": evaluate(d, states[name], HOLDOUT, cash=cash)["annual_pct"]}
        if name != "always_hold":
            row["turns"] = turn_report(d, states[name])
        row["by_year_excess_pct"] = {int(y): float(v.sum() * 100) for y, v in pd.Series(value["weekly"] - holdout["always_hold"]["weekly"], index=d.dates[d.window(HOLDOUT)]).groupby(lambda t: t.year)}
        result[name] = row
    now = {}
    for name in ("price_only", "price_sentiment", "model"):
        s = states[name]
        rows = []
        for j, city in enumerate(d.cities):
            changes = np.flatnonzero(s[1:, j] != s[:-1, j]) + 1
            rows.append({"region": city, "state": "BUY/HOLD" if s[-1, j] else "SELL/OUT", "since": d.dates[changes[-1]].date().isoformat() if len(changes) else None})
        now[name] = rows
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = {"workbook_sha256": hashlib.sha256(data).hexdigest(), "rules_searched": len(rules), "chosen": chosen, "holdout": result, "signals_now": now}
    (args.output_dir / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(chosen, ensure_ascii=False, indent=1))
    table = pd.DataFrame({k: {c: v[c] for c in ("design_annual_pct", "annual_pct", "excess_vs_always_hold_pct", "excess_vs_price_only_pct", "max_drawdown_pct", "switches_per_region_year", "time_out_pct")} for k, v in result.items()}).T
    print(table.round(2).to_string())
    for k, v in result.items():
        print(k, "| vs hold ci26", np.round(v["ci26_vs_always_hold"], 2), "ci52", np.round(v["ci52_vs_always_hold"], 2), "| sens", {a: round(b, 2) for a, b in v["sensitivity"].items()})
        if "turns" in v:
            print("    turns", {a: {c: (round(x, 1) if isinstance(x, float) else x) for c, x in b.items()} for a, b in v["turns"].items()})
    for name, rows in now.items():
        f = pd.DataFrame(rows)
        print(name, "지금:", f.state.value_counts().to_dict(), "| 서울 등 예:", {r: (f[f.region == r].state.iloc[0], f[f.region == r].since.iloc[0]) for r in ("광명시", "강남구", "노원구", "영통구", "분당구") if r in set(f.region)})


if __name__ == "__main__":
    main()
