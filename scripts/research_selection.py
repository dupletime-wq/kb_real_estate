"""Which regions to buy: does a simple ranking pick regions that beat the average over the next 12 months?

Fixed in validation_runs/history_1986/preregistration_selection.json before any result. Usage:

    python scripts/research_selection.py kb_monthly.pkl --output-dir validation_runs/history_1986
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MARKETS = ("1A0000", "1B0000", "2600000000", "2700000000", "2800000000", "290000", "3000000000", "3100000000")
HOLD, ENTRY = 12, 1
SELECT = ("1987-01-01", "2008-12-01")
CONFIRM = ("2009-01-01", "2025-10-01")
SIGNALS = {"momentum": (3, 6, 12, 24), "reversal": (36, 60), "jeonse_momentum": (3, 6, 12, 24), "jeonse_gap": (12, 24, 36)}


def signal(logp: pd.DataFrame, logj: pd.DataFrame, name: str, k: int) -> pd.DataFrame:
    sale, jeonse = logp - logp.shift(k), logj - logj.shift(k)
    return {"momentum": sale, "reversal": -sale, "jeonse_momentum": jeonse, "jeonse_gap": jeonse - sale}[name]


def study(logp: pd.DataFrame, score: pd.DataFrame, share: float, span) -> dict:
    forward = logp.shift(-(HOLD + ENTRY)) - logp.shift(-ENTRY)
    valid = score.where(forward.notna())
    rank = valid.rank(axis=1, pct=True)
    top, bottom = rank > 1 - share, rank <= share
    enough = valid.notna().sum(axis=1) >= 6
    window = enough & (logp.index >= span[0]) & (logp.index <= span[1])
    base = forward.where(valid.notna()).mean(axis=1)[window]
    excess = forward.where(top).mean(axis=1)[window] - base
    worst = forward.where(bottom).mean(axis=1)[window] - base
    keep = excess.notna()
    excess, worst, base = excess[keep], worst[keep], base[keep]
    yearly = [d for d in excess.index if d.month == 1]  # non-overlapping decisions
    sets = [set(top.columns[top.loc[d]]) for d in yearly]
    turnover = float(np.mean([1 - len(a & b) / len(b) for a, b in zip(sets, sets[1:]) if b])) if len(sets) > 1 else 0.0
    rng = np.random.default_rng(20261227)
    n, block = len(excess), 24
    starts = rng.integers(n, size=(5000, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(5000, -1)[:, :n]
    interval = np.percentile(excess.to_numpy()[idx].mean(axis=1) * 100, [2.5, 97.5])
    return {"excess_pct_per_year": float(excess.mean() * 100), "ci24": [float(x) for x in interval], "bottom_excess_pct": float(worst.mean() * 100),
            "average_region_pct": float(base.mean() * 100), "top_beats_average_pct": float((excess > 0).mean() * 100),
            "years_top_beats_average": f"{int((excess[yearly] > 0).sum())}/{len(yearly)}", "turnover_pct": turnover * 100, "switching_cost_pct": turnover * 4.0, "months": int(n)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    raw = pd.read_pickle(args.cache)
    city = [c for c in raw["sale"].columns if len(c) == 10 and not c.endswith("00000000") and raw["sale"][c].notna().any()]
    universes = {}
    for name, codes, share in (("markets", list(MARKETS), 0.25), ("city_gu", city, 0.20)):
        sale, jeonse = raw["sale"][codes], raw["jeonse"].reindex(columns=codes)
        universes[name] = (np.log(sale.where(sale > 0)), np.log(jeonse.where(jeonse > 0)), share)
    chosen, results = {}, {}
    for name, ks in SIGNALS.items():
        logp, logj, share = universes["markets"]
        scored = {k: study(logp, signal(logp, logj, name, k), share, SELECT) for k in ks}
        k = max(scored, key=lambda x: scored[x]["excess_pct_per_year"])
        chosen[name] = k
        results[name] = {"k_months": k, "select markets 1987-2008": scored[k]}
        for universe in ("markets", "city_gu"):
            logp, logj, share = universes[universe]
            results[name][f"confirm {universe} 2009-2026"] = study(logp, signal(logp, logj, name, k), share, CONFIRM)
    logp, logj, share = universes["city_gu"]
    last = logp.index[-1]
    names = raw["sale_names"]
    now = {}
    for name, k in chosen.items():
        row = signal(logp, logj, name, k).loc[last].dropna().sort_values(ascending=False)
        now[name] = [{"region": f"{names[names[c][1]][0] if names[c][1] in names else ''} {names[c][0]}".strip(), "value_pct": float(np.expm1(v) * 100)} for c, v in row.head(15).items()]
    out = {"chosen_k": chosen, "results": results, "top_now": {"as_of": str(last.date()), "city_gu": now}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, v in results.items():
        print(f"\n== {name} (k={v['k_months']}개월)")
        for label, r in v.items():
            if label != "k_months":
                print(f"  {label:28s} 초과 {r['excess_pct_per_year']:+.2f}%p/년 CI [{r['ci24'][0]:+.2f},{r['ci24'][1]:+.2f}] | 하위군 {r['bottom_excess_pct']:+.2f} | 이긴 달 {r['top_beats_average_pct']:.0f}% | 연도 {r['years_top_beats_average']} | 평균지역 {r['average_region_pct']:.2f}% | 교체 {r['turnover_pct']:.0f}% 비용 {r['switching_cost_pct']:.1f}%p")
    print("\n지금 상위:", {k: [x["region"] for x in v[:8]] for k, v in now.items()})


if __name__ == "__main__":
    main()
