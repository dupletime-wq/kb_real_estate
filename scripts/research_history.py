"""Long-history check (from 1986, monthly): do the signal rules hold on a period never used to choose them, and can they be improved?

Fixed in validation_runs/history_1986/preregistration.json before any result. Usage:

    python scripts/fetch_monthly.py kb_monthly.pkl
    python scripts/research_history.py kb_monthly.pkl --output-dir validation_runs/history_1986
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

MARKETS = ("1A0000", "1B0000", "2600000000", "2700000000", "2800000000", "290000", "3000000000", "3100000000")
LEADER = "1B0000"  # Gangnam 11 districts
LAG, COST = 1, 0.02
DEV = ("1987-01-01", "2008-12-01")
MODEL_DEV = ("1991-01-01", "2008-12-01")
EARLY_CITY = ("2004-01-01", "2008-03-01")
CONFIRM = ("2009-01-01", "2026-11-01")


class Panel:
    def __init__(self, raw: dict, codes: list[str]):
        price = raw["sale"].reindex(columns=codes)
        self.logp = np.log(price.where(price > 0))
        jeonse = raw["jeonse"].reindex(columns=codes)
        self.logj = np.log(jeonse.where(jeonse > 0))
        leader = np.log(raw["sale"][LEADER].where(raw["sale"][LEADER] > 0))
        self.codes, self.dates = codes, self.logp.index
        self.seen = self.logp.notna().to_numpy()
        self.ret = self.logp.diff().fillna(0.0).to_numpy()
        change = lambda frame, n: (frame - frame.shift(n)).to_numpy()
        self.r = {n: change(self.logp, n) for n in (1, 2, 3, 6, 12)}
        self.j = {n: change(self.logj, n) for n in (3, 6, 12)}
        r3 = self.logp - self.logp.shift(3)
        falling = (r3 < 0).astype(float).where(r3.notna())
        self.breadth = np.repeat(falling.mean(axis=1).to_numpy()[:, None], len(codes), axis=1)  # share of regions down over 3 months
        self.leader = {n: np.repeat((leader - leader.shift(n)).to_numpy()[:, None], len(codes), axis=1) for n in (3, 6)}

    def window(self, span):
        return (self.dates >= span[0]) & (self.dates <= span[1])


def states(p: Panel, sell, buy) -> np.ndarray:
    sell = np.asarray(sell) & p.seen
    buy = np.asarray(buy) & p.seen & ~sell
    code = np.where(sell, 0, np.where(buy, 1, -1))
    last = np.maximum.accumulate(np.where(code >= 0, np.arange(len(code))[:, None], -1), axis=0)
    taken = np.take_along_axis(code, np.maximum(last, 0), axis=0)
    return np.where(last < 0, True, taken == 1)


def evaluate(p: Panel, state: np.ndarray, span, cost=COST) -> dict:
    pos = np.ones_like(state)
    pos[LAG + 1:] = state[: len(state) - LAG - 1]
    moved = np.vstack([np.zeros((1, pos.shape[1]), bool), pos[1:] != pos[:-1]]) & p.seen
    ret = np.where(p.seen, pos * p.ret - cost * moved, 0.0)
    w = p.window(span) & p.seen.any(axis=1)
    monthly = ret[w].sum(axis=1) / p.seen[w].sum(axis=1)
    equity = np.cumsum(ret[w], axis=0)
    down = (np.maximum.accumulate(np.vstack([np.zeros((1, equity.shape[1])), equity]), axis=0)[1:] - equity).max(axis=0)
    active = p.seen[w].sum(axis=0) >= 24
    return {"monthly": monthly, "annual_pct": float(monthly.mean() * 1200), "max_drawdown_pct": float(-np.expm1(-down[active]).mean() * 100),
            "switches_per_region_year": float((moved[w] / 1).sum() / p.seen[w].sum() * 12), "time_out_pct": float(((~pos[w]) & p.seen[w]).sum() / p.seen[w].sum() * 100)}


def bootstrap(diff: np.ndarray, block: int = 12, reps: int = 5000) -> list[float]:
    rng = np.random.default_rng(20261227)
    n = len(diff)
    starts = rng.integers(n, size=(reps, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    return [float(x) for x in np.percentile(diff[idx].mean(axis=1) * 1200, [2.5, 97.5])]


def rule(p: Panel, family: str, q: dict):
    """(sell, buy) of one parameter set."""
    if family == "sma":
        diff = (p.logp - p.logp.rolling(q["n"], min_periods=q["n"]).mean()).to_numpy()
        return diff < -q["band"], diff > q["band"]
    if family == "sma_cross":
        diff = (p.logp.rolling(q["short"], min_periods=q["short"]).mean() - p.logp.rolling(q["long"], min_periods=q["long"]).mean()).to_numpy()
        return diff < -q["band"], diff > q["band"]
    change = p.r[q["n"]]
    sell, buy = change < -q["a"], change > q["b"]
    if family == "jeonse_confirm":
        sell = sell & (p.j[q["k"]] < 0)
    elif family == "breadth":
        if q["mode"] == "and":
            sell = sell & (p.breadth > q["x"])
        else:
            sell, buy = sell | (p.breadth > q["x"]), buy & (p.breadth <= q["x"])
    elif family == "leader_gangnam":
        lead = p.leader[q["k"]]
        if q["mode"] == "and":
            sell = sell & (lead < 0)
        else:
            sell, buy = sell | (lead < -q["x"]), buy & (lead >= -q["x"])
    return sell, buy


def grids() -> dict:
    g = {
        "momentum": [dict(n=n, a=a, b=b) for n, a, b in itertools.product((1, 2, 3, 6, 12), (0, 0.005, 0.01, 0.02, 0.03), (0, 0.005, 0.01, 0.02))],
        "sma": [dict(n=n, band=b) for n, b in itertools.product((3, 6, 9, 12, 24), (0, 0.005, 0.01, 0.02))],
        "jeonse_confirm": [dict(n=n, a=a, b=b, k=k) for n, a, b, k in itertools.product((1, 3, 6), (0, 0.01, 0.02), (0, 0.01), (3, 6, 12))],
        "breadth": [dict(n=n, a=a, b=b, x=x, mode=m) for n, a, b, x, m in itertools.product((1, 3), (0, 0.01), (0, 0.01), (0.25, 0.5, 0.75), ("and", "or"))],
        "leader_gangnam": [dict(n=n, a=a, b=b, k=k, mode="and") for n, a, b, k in itertools.product((1, 3), (0, 0.01), (0, 0.01), (3, 6))]
        + [dict(n=n, a=a, b=b, k=k, x=x, mode="or") for n, a, b, k, x in itertools.product((1, 3), (0, 0.01), (0, 0.01), (3, 6), (0.01, 0.03))],
    }
    return g


def model_scores(p: Panel, train: Panel, extended: bool) -> np.ndarray:
    """Walk-forward P(index higher in 6 months), refit every 6 months; trained on `train` (the market series), predicted for `p`."""
    def features(panel):
        base = [panel.r[1], panel.r[3], panel.r[6], panel.r[12], panel.j[6]]
        if extended:
            base += [panel.j[3], panel.j[12], panel.breadth, panel.leader[6], panel.r[6] - panel.j[6]]
        return np.stack(base, axis=2)

    x_train, x_test = features(train), features(p)
    future = (train.logp.shift(-6) - train.logp).to_numpy()
    out = np.full(p.seen.shape, np.nan)
    for block in range(int(p.dates.searchsorted(pd.Timestamp(MODEL_DEV[0]))), len(p.dates), 6):
        rows = slice(0, block - 6 + 1)  # labels closed by `block`
        x, y = x_train[rows].reshape(-1, x_train.shape[2]), future[rows].reshape(-1)
        keep = np.isfinite(y) & np.isfinite(x[:, :4]).all(axis=1)
        x, target = x[keep], (y[keep] > 0).astype(int)
        if len(np.unique(target)) < 2:
            continue
        median = np.nan_to_num(np.nanmedian(x, axis=0))
        xs = np.where(np.isfinite(x), x, median)
        mu, sd = xs.mean(axis=0), xs.std(axis=0)
        sd[sd == 0] = 1.0
        model = LogisticRegression(C=0.1, max_iter=2000).fit((xs - mu) / sd, target)
        test = x_test[block: block + 6]
        z = test.reshape(-1, test.shape[2])
        prob = model.predict_proba((np.where(np.isfinite(z), z, median) - mu) / sd)[:, 1]
        out[block: block + 6] = np.where(np.isfinite(z[:, :4]).all(axis=1), prob, np.nan).reshape(test.shape[:2])
    return out


def model_state(p: Panel, scores: np.ndarray, lo: float, hi: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return states(p, scores < lo, scores > hi)


FROZEN = {"price_rule": ("momentum", dict(n=1, a=0.01, b=0.005)), "sma6": ("sma", dict(n=6, band=0.005)), "sma_cross_1_6": ("sma_cross", dict(short=1, long=6, band=0.005))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    raw = pd.read_pickle(args.cache)
    city = [c for c in raw["sale"].columns if len(c) == 10 and not c.endswith("00000000") and raw["sale"][c].notna().any()]
    panels = {"markets": Panel(raw, list(MARKETS)), "city_gu": Panel(raw, city)}
    scores = {(u, ext): model_scores(panels[u], panels["markets"], ext) for u in panels for ext in (False, True)}

    with np.errstate(invalid="ignore"):
        chosen = {}
        markets = panels["markets"]
        for family, grid in grids().items():
            scored = [(evaluate(markets, states(markets, *rule(markets, family, q)), DEV), q) for q in grid]
            best = max(scored, key=lambda x: (x[0]["annual_pct"], -x[0]["switches_per_region_year"]))
            chosen[family] = {"params": best[1], "dev_annual_pct": best[0]["annual_pct"], "candidates": len(grid)}
        for name, ext in (("model_base", False), ("model_extended", True)):
            scored = [(evaluate(markets, model_state(markets, scores[("markets", ext)], lo, hi), MODEL_DEV), lo, hi)
                      for lo, hi in itertools.product((0.2, 0.3, 0.4, 0.5), (0.5, 0.6, 0.7, 0.8))]
            best = max(scored, key=lambda x: (x[0]["annual_pct"], -x[0]["switches_per_region_year"]))
            chosen[name] = {"params": {"lo": best[1], "hi": best[2]}, "dev_annual_pct": best[0]["annual_pct"], "candidates": len(scored)}

        periods = {"markets 1987-2008": ("markets", DEV), "markets 1991-2008": ("markets", MODEL_DEV), "city_gu 2004-2008": ("city_gu", EARLY_CITY),
                   "markets 2009-2026": ("markets", CONFIRM), "city_gu 2009-2026": ("city_gu", CONFIRM)}
        results = {}
        for label, (universe, span) in periods.items():
            p = panels[universe]
            all_states = {"always_hold": np.ones(p.seen.shape, bool)}
            all_states.update({f"frozen_{n}": states(p, *rule(p, fam, q)) for n, (fam, q) in FROZEN.items()})
            all_states["frozen_model"] = model_state(p, scores[(universe, False)], 0.2, 0.8)
            for family, c in chosen.items():
                if family.startswith("model"):
                    all_states[f"new_{family}"] = model_state(p, scores[(universe, family == "model_extended")], c["params"]["lo"], c["params"]["hi"])
                else:
                    all_states[f"new_{family}"] = states(p, *rule(p, family, c["params"]))
            value = {n: evaluate(p, s, span) for n, s in all_states.items()}
            table = {}
            for n, v in value.items():
                row = {k: x for k, x in v.items() if k != "monthly"}
                row["cost0_annual_pct"] = evaluate(p, all_states[n], span, cost=0.0)["annual_pct"]
                for ref in ("always_hold", "frozen_price_rule", "frozen_model"):
                    row[f"ci_vs_{ref}"] = bootstrap(v["monthly"] - value[ref]["monthly"])
                table[n] = row
            results[label] = table
    args.output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.cache.read_bytes()).hexdigest()
    (args.output_dir / "results.json").write_text(json.dumps({"cache_sha256": digest, "chosen": chosen, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: (v["params"], round(v["dev_annual_pct"], 2)) for k, v in chosen.items()}, ensure_ascii=False))
    for label, table in results.items():
        t = pd.DataFrame(table).T
        print(f"\n=== {label} ===")
        show = t[["annual_pct", "max_drawdown_pct", "switches_per_region_year", "time_out_pct", "cost0_annual_pct"]].astype(float).round(2)
        for ref in ("always_hold", "frozen_price_rule"):
            show[f"ci_{ref.split('_')[-1]}"] = t[f"ci_vs_{ref}"].map(lambda c: f"[{c[0]:+.2f},{c[1]:+.2f}]")
        print(show.to_string())


if __name__ == "__main__":
    main()
