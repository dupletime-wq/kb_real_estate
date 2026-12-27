"""Technical indicators as buy / sell rules on the weekly KB index: chosen on 2009-2018, scored on 2019-2026.

Fixed in validation_runs/indicators_20261221/preregistration.json before any result. Usage:

    python scripts/research_indicators.py WORKBOOK.xlsx --output-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
from kbforecast.timing import turning_alerts  # noqa: E402

_spec = importlib.util.spec_from_file_location("research_rules", Path(__file__).with_name("research_rules.py"))
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)


def states(sell: np.ndarray, buy: np.ndarray) -> np.ndarray:
    """Vectorised two-state machine: hold until a sell, stay out until a buy; a sell wins a tie; starts holding."""
    code = np.where(sell, 0, np.where(buy, 1, -1)).astype(np.int8)
    index = np.where(code >= 0, np.arange(len(code))[:, None], -1)
    last = np.maximum.accumulate(index, axis=0)
    taken = np.take_along_axis(code, np.maximum(last, 0), axis=0)
    return np.where(last < 0, True, taken == 1)


def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def band(diff: pd.DataFrame, b: float):
    v = diff.to_numpy()
    return v < -b, v > b


def families(d) -> dict:
    """name -> list of (parameters, sell, buy). Inputs of week t use data up to week t."""
    p = d.filled  # log index, gaps of up to 4 weeks carried over
    delta = p.diff()
    cache: dict = {}

    def memo(key, make):
        if key not in cache:
            cache[key] = make()
        return cache[key]

    sma = lambda n: memo(("sma", n), lambda: p.rolling(n, min_periods=n).mean())
    std = lambda n: memo(("std", n), lambda: p.rolling(n, min_periods=n).std())
    em = lambda n: memo(("ema", n), lambda: ema(p, n))
    hi = lambda n: memo(("max", n), lambda: p.rolling(n, min_periods=n).max())
    lo = lambda n: memo(("min", n), lambda: p.rolling(n, min_periods=n).min())
    out: dict = {}

    def add(name, params, sell, buy):
        with np.errstate(invalid="ignore"):
            out.setdefault(name, []).append((params, sell & d.seen, buy & d.seen & ~sell))

    for n, b in itertools.product((4, 8, 13, 26, 52), (0, 0.002, 0.005, 0.01)):
        add("sma_price", {"n": n, "band": b}, *band(p - sma(n), b))
    for s, l, b in itertools.product((4, 8, 13), (26, 52), (0, 0.002, 0.005)):
        add("sma_cross", {"short": s, "long": l, "band": b}, *band(sma(s) - sma(l), b))
        add("ema_cross", {"short": s, "long": l, "band": b}, *band(em(s) - em(l), b))
    for f, s, g in ((6, 13, 5), (12, 26, 9), (19, 39, 9), (26, 52, 9)):
        macd = em(f) - em(s)
        for b in (0, 0.0005, 0.001):
            add("macd_signal", {"fast": f, "slow": s, "signal": g, "band": b}, *band(macd - ema(macd, g), b))
        for b in (0, 0.002, 0.005):
            add("macd_zero", {"fast": f, "slow": s, "band": b}, *band(macd, b))
    for n in (4, 6, 9, 12, 15, 18, 26):
        trix = ema(ema(em(n), n), n).diff()
        for b in (0, 0.0002, 0.0005, 0.001):
            add("trix_zero", {"n": n, "band": b}, *band(trix, b))
        for g, b in itertools.product((4, 9, 13), (0, 0.0001, 0.0003)):
            add("trix_signal", {"n": n, "signal": g, "band": b}, *band(trix - ema(trix, g), b))
    for n in (6, 14, 26):
        up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
        down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
        rsi = (100 * up / (up + down).replace(0, np.nan)).to_numpy()
        with np.errstate(invalid="ignore"):
            for a, z in itertools.product((20, 30, 40, 50), (50, 60, 70, 80)):
                add("rsi_trend", {"n": n, "sell_below": a, "buy_above": z}, rsi < a, rsi > z)
            for z, a in itertools.product((60, 70, 80), (20, 30, 40)):
                add("rsi_reversal", {"n": n, "sell_above": z, "buy_below": a}, rsi > z, rsi < a)
    for n, k in itertools.product((13, 20, 26, 52), (1.0, 1.5, 2.0)):
        upper, lower = sma(n) + k * std(n), sma(n) - k * std(n)
        with np.errstate(invalid="ignore"):
            add("bollinger_breakout", {"n": n, "k": k}, (p < lower).to_numpy(), (p > upper).to_numpy())
            add("bollinger_reversal", {"n": n, "k": k}, (p > upper).to_numpy(), (p < lower).to_numpy())
    for n in (4, 8, 13, 26, 52):
        add("donchian", {"n": n}, (p < lo(n).shift(1)).to_numpy(), (p > hi(n).shift(1)).to_numpy())
    for n in (9, 14, 26, 52):
        k = (100 * (p - lo(n)) / (hi(n) - lo(n)).replace(0, np.nan)).to_numpy()
        with np.errstate(invalid="ignore"):
            for a, z in itertools.product((20, 30, 50), (50, 70, 80)):
                add("stochastic", {"n": n, "sell_below": a, "buy_above": z}, k < a, k > z)
    for t, kj, sb in ((9, 26, 52), (13, 26, 52), (4, 13, 26)):
        tenkan, kijun = (hi(t) + lo(t)) / 2, (hi(kj) + lo(kj)) / 2
        a, b = (tenkan + kijun) / 2, (hi(sb) + lo(sb)) / 2
        top, bottom = np.maximum(a, b), np.minimum(a, b)
        add("ichimoku", {"tenkan": t, "kijun": kj, "span": sb}, ((p < bottom) & (tenkan < kijun)).to_numpy(), ((p > top) & (tenkan > kijun)).to_numpy())
    for n, a, b in itertools.product((4, 8, 13, 26, 52), (0, 0.002, 0.005, 0.01), (0, 0.002, 0.005, 0.01)):
        change = (p - p.shift(n)).to_numpy()
        with np.errstate(invalid="ignore"):
            add("momentum", {"n": n, "sell_fall": a, "buy_rise": b}, change < -a, change > b)
    alerts = turning_alerts(np.exp(d.logp)).to_numpy()
    add("weekly_turn_alert", {}, alerts == 1, alerts == -1)
    # the 7-week reversal of kbforecast/sale_signals.reversal_state, vectorised
    scaled = d.logp.ffill(limit=1) * 100
    for level in (0.05, 0.10, 0.20):
        fired = {}
        for sign in (1, -1):
            signed = sign * scaled
            peak = signed.rolling(7, min_periods=7).max()
            qualifying = (signed.diff(13) >= 0.3) & d.logp.notna()
            fired[sign] = (((peak - signed) >= level) & (signed.where(qualifying).rolling(7, min_periods=1).max() == peak)).to_numpy()
        add("reversal_7w", {"level": level}, fired[1], fired[-1])
    return out


def model_probabilities(d, columns: np.ndarray) -> dict:
    """Walk-forward P(higher in 26 weeks) from indicator states (T, R, k) plus price changes, refit every 26 weeks on closed labels."""
    T, r, h = len(d.dates), len(d.cities), 26
    features = np.concatenate([columns, np.stack([d.change[4], d.change[13], d.change[26]], axis=2)], axis=2)
    future = (d.logp.shift(-h) - d.logp).to_numpy()
    out = {"logit": np.full((T, r), np.nan), "hgb": np.full((T, r), np.nan)}
    for block in range(int(d.dates.searchsorted(pd.Timestamp(rr.MODEL_DESIGN[0]))), T, 26):
        rows = np.arange(int(d.dates.searchsorted(pd.Timestamp("2009-04-06"))), block - h + 1, 2)
        x, y = features[rows].reshape(-1, features.shape[2]), future[rows].reshape(-1)
        keep = np.isfinite(y) & np.isfinite(x).all(axis=1)
        x, target = x[keep], (y[keep] > 0).astype(int)
        test = features[block: block + 26]
        z = test.reshape(-1, features.shape[2])
        ok = np.isfinite(z).all(axis=1)
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd[sd == 0] = 1.0
        logit = LogisticRegression(C=0.1, max_iter=2000).fit((x - mu) / sd, target)
        hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500, early_stopping=False, random_state=0).fit(x, target)
        z = np.where(np.isfinite(z), z, mu)
        for name, p in (("logit", logit.predict_proba((z - mu) / sd)[:, 1]), ("hgb", hgb.predict_proba(z)[:, 1])):
            out[name][block: block + 26] = np.where(ok, p, np.nan).reshape(len(test), r)
    return out


def record(d, state: np.ndarray, reference: np.ndarray, span_design) -> dict:
    """Design and holdout performance, round trips and turn timing of a position history."""
    value = rr.evaluate(d, state, rr.HOLDOUT)
    row = {k: v for k, v in value.items() if k != "weekly"}
    row["design_annual_pct"] = rr.evaluate(d, state, span_design)["annual_pct"]
    diff = value["weekly"] - rr.evaluate(d, reference, rr.HOLDOUT)["weekly"]
    row["excess_vs_price_rule_pct"] = float(diff.mean() * 52 * 100)
    row["ci52_vs_price_rule"] = rr.bootstrap(diff, 52, reps=2000)
    row["cost0_annual_pct"] = rr.evaluate(d, state, rr.HOLDOUT, cost=0.0)["annual_pct"]
    pos, saved = rr.held(state, rr.LAG), []
    first = int(d.dates.searchsorted(pd.Timestamp(rr.HOLDOUT[0])))
    for j in range(pos.shape[1]):
        price = d.filled.iloc[:, j].to_numpy()
        sells = np.flatnonzero(pos[:-1, j] & ~pos[1:, j]) + 1
        buys = np.flatnonzero(~pos[:-1, j] & pos[1:, j]) + 1
        for t in sells[sells >= first]:
            later = buys[buys > t]
            if len(later) and np.isfinite(price[t - 1]) and np.isfinite(price[later[0] - 1]):
                saved.append(np.expm1(price[t - 1] - price[later[0] - 1]) * 100)
    row["round_trips"] = len(saved)
    row["rebought_cheaper_pct"] = float(np.mean(np.array(saved) > 0) * 100) if saved else None
    row["turns"] = rr.turn_report(d, state)
    return row


# Usual chart settings, added after the first results (descriptive only: nothing is chosen from them)
STANDARD = {"SMA26": ("sma_price", {"n": 26, "band": 0}), "SMA13/52": ("sma_cross", {"short": 13, "long": 52, "band": 0}),
            "MACD12-26-9": ("macd_signal", {"fast": 12, "slow": 26, "signal": 9, "band": 0}), "MACD12-26-zero": ("macd_zero", {"fast": 12, "slow": 26, "band": 0}),
            "TRIX12/9": ("trix_signal", {"n": 12, "signal": 9, "band": 0}), "TRIX12-zero": ("trix_zero", {"n": 12, "band": 0}),
            "RSI14-trend30/70": ("rsi_trend", {"n": 14, "sell_below": 30, "buy_above": 70}), "RSI14-overbought-sell70/30": ("rsi_reversal", {"n": 14, "sell_above": 70, "buy_below": 30}),
            "Bollinger20-2-breakout": ("bollinger_breakout", {"n": 20, "k": 2.0}), "Bollinger20-2-overbought-sell": ("bollinger_reversal", {"n": 20, "k": 2.0}),
            "Ichimoku9-26-52": ("ichimoku", {"tenkan": 9, "kijun": 26, "span": 52})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    data = args.workbook.read_bytes()
    d = rr.Data(parse_kb_panel(data))
    grid = families(d)
    chosen, best_state = {}, {}
    for name, rules in grid.items():
        scored = []
        for params, sell, buy in rules:
            s = states(sell, buy)
            scored.append((rr.evaluate(d, s, rr.DESIGN), params, s))
        top = max(scored, key=lambda x: (x[0]["annual_pct"], -x[0]["switches_per_region_year"]))
        chosen[name] = {"params": top[1], "candidates": len(rules)}
        best_state[name] = top[2]
    rule = {"w": 4, "a": 0.01, "b": 0.005, "index": "buyer", "s_sell": np.inf, "s_buy": -np.inf, "floor": -np.inf, "ceil": np.inf}
    change = d.change[4]
    with np.errstate(invalid="ignore"):
        price_rule = states(change < -rule["a"], (change > rule["b"]) & ~(change < -rule["a"]))
    stack = np.stack([best_state[n] for n in grid], axis=2)
    vote = stack.sum(axis=2) * 2 > stack.shape[2]
    probs = model_probabilities(d, stack.astype(float))
    trials = []
    for name, p in probs.items():
        for lo, hi in itertools.product((0.2, 0.3, 0.4, 0.5), (0.5, 0.6, 0.7, 0.8)):
            with np.errstate(invalid="ignore"):
                s = states(p < lo, (p > hi) & ~(p < lo))
            trials.append((rr.evaluate(d, s, rr.MODEL_DESIGN), name, lo, hi, s))
    best = max(trials, key=lambda x: (x[0]["annual_pct"], -x[0]["switches_per_region_year"]))
    chosen["indicator_model"] = {"params": {"model": best[1], "lo": best[2], "hi": best[3]}, "candidates": len(trials)}

    old = rr.model_probabilities(d)["logit"]
    with np.errstate(invalid="ignore"):
        model_rule = states(old < 0.2, (old > 0.8) & ~(old < 0.2))
    everything = {**best_state, "vote_of_17": vote, "indicator_model": best[4], "current_model_rule": model_rule, "current_price_rule": price_rule,
                  "always_hold": np.ones_like(vote)}
    results = {name: record(d, s, price_rule, rr.MODEL_DESIGN if "model" in name else rr.DESIGN) for name, s in everything.items()}
    now = {name: {"hold_cities": int(s[-1].sum()), "regions": {r: bool(s[-1, d.cities.index(r)]) for r in ("광명시", "강남구", "송파구", "서초구", "노원구", "영통구", "분당구") if r in d.cities}}
           for name, s in everything.items()}
    standard = {}
    for label, (family, params) in STANDARD.items():
        sell, buy = next((a, b) for q, a, b in grid[family] if q == params)
        row = record(d, states(sell, buy), price_rule, rr.DESIGN)
        standard[label] = {k: row[k] for k in ("design_annual_pct", "annual_pct", "cost0_annual_pct", "max_drawdown_pct", "switches_per_region_year", "rebought_cheaper_pct")}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = {"workbook_sha256": hashlib.sha256(data).hexdigest(), "rules_searched": int(sum(len(v) for v in grid.values())), "chosen": chosen, "results": results, "standard_settings_posthoc": standard, "signals_now": now}
    (args.output_dir / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    table = pd.DataFrame({k: {c: v[c] for c in ("design_annual_pct", "annual_pct", "excess_vs_price_rule_pct", "max_drawdown_pct", "switches_per_region_year", "cost0_annual_pct", "round_trips", "rebought_cheaper_pct")}
                          for k, v in results.items()}).T.astype(float)
    table["peak_weeks"] = [results[k]["turns"]["peak"]["median_weeks"] for k in table.index]
    table["peak_px"] = [results[k]["turns"]["peak"]["median_price_move_pct"] for k in table.index]
    table["trough_weeks"] = [results[k]["turns"]["trough"]["median_weeks"] for k in table.index]
    table["ci_low"] = [results[k]["ci52_vs_price_rule"][0] for k in table.index]
    table["ci_high"] = [results[k]["ci52_vs_price_rule"][1] for k in table.index]
    print("rules", out["rules_searched"])
    print(table.sort_values("annual_pct", ascending=False).round(2).to_string())
    print(json.dumps({k: v["params"] for k, v in chosen.items()}, ensure_ascii=False))
    print("지금(hold=True):", json.dumps({k: v["regions"] for k, v in now.items() if k in ("vote_of_17", "indicator_model", "macd_signal", "trix_signal", "trix_zero")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
