"""Which regions to buy: does a simple ranking pick regions that beat the average over the next 12 months?

Fixed in validation_runs/history_1986/preregistration_selection.json before any result. Usage:

    python scripts/research_selection.py kb_monthly.pkl --output-dir validation_runs/history_1986
"""
from __future__ import annotations

import argparse
import json
import sys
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


def study(logp: pd.DataFrame, score: pd.DataFrame, share: float, span, hold: int = HOLD, entry: int = ENTRY) -> dict:
    forward = logp.shift(-(hold + entry)) - logp.shift(-entry)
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


CAPITAL = ("11", "28", "41")  # Seoul, Incheon, Gyeonggi region codes


def robustness(logp: pd.DataFrame, logj: pd.DataFrame, chosen: dict) -> dict:
    """Added after the first results (descriptive only): within region groups, slower purchase, longer holding, sub-periods."""
    out = {}
    capital = [c for c in logp.columns if c[:2] in CAPITAL]
    groups = {"all": list(logp.columns), "capital_area_only": capital, "outside_capital_only": [c for c in logp.columns if c not in capital],
              "seoul_only": [c for c in logp.columns if c[:2] == "11"]}
    for name in ("momentum", "jeonse_momentum"):
        score = signal(logp, logj, name, chosen[name])
        pick = lambda r: {k: r[k] for k in ("excess_pct_per_year", "ci24", "years_top_beats_average", "turnover_pct", "months")}
        rows = {f"group {g}": pick(study(logp[cols], score[cols], 0.20, CONFIRM)) for g, cols in groups.items()}
        for entry in (3, 6):
            rows[f"entry {entry} months"] = pick(study(logp, score, 0.20, CONFIRM, entry=entry))
        for hold in (24, 36):
            r = pick(study(logp, score, 0.20, (CONFIRM[0], f"{2025 - hold // 12 + 1}-10-01"), hold=hold))
            r["excess_pct_per_year_annualised"] = r["excess_pct_per_year"] / (hold / 12)
            rows[f"hold {hold} months"] = r
        for span in (("2009-01-01", "2013-12-01"), ("2014-01-01", "2019-12-01"), ("2020-01-01", "2025-10-01")):
            rows[f"period {span[0][:4]}-{span[1][:4]}"] = pick(study(logp, score, 0.20, span))
        out[name] = rows
    return out


def weekly_translation(workbook: Path) -> dict:
    """The same ranking on the app's weekly file (26 weeks, bought 4 weeks later, held 52), and what the price signal adds (post-hoc)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kbforecast import signals
    from kbforecast.kb_panel import parse_kb_panel

    kb = parse_kb_panel(workbook.read_bytes())
    cities = signals.training_regions(kb)
    price = kb.sale[cities].where(kb.observed["sale"][cities].astype(bool) & (kb.sale[cities] > 0))
    logp = np.log(price)
    score, forward = logp - logp.shift(26), logp.shift(-56) - logp.shift(-4)
    rank = score.where(forward.notna()).rank(axis=1, pct=True)
    dates = logp.index[(logp.index >= "2009-04-06") & (np.arange(len(logp)) % 4 == 0)]
    base = forward.where(rank.notna()).mean(axis=1)
    excess = (forward.where(rank > 0.8).mean(axis=1) - base).loc[dates].dropna()
    rng = np.random.default_rng(20261227)
    n, block = len(excess), 26
    idx = ((rng.integers(n, size=(5000, int(np.ceil(n / block))))[:, :, None] + np.arange(block)) % n).reshape(5000, -1)[:, :n]
    hold = signals.price_states(kb, cities)
    groups = {"top_hold": (rank > 0.8) & hold, "top_sell": (rank > 0.8) & ~hold, "all_hold": rank.notna() & hold, "all_sell": rank.notna() & ~hold}
    cells = {k: forward.where(mask).loc[dates].stack().dropna() for k, mask in groups.items()}
    return {"excess_pct_per_year": float(excess.mean() * 100), "ci26": [float(x) for x in np.percentile(excess.to_numpy()[idx].mean(axis=1) * 100, [2.5, 97.5])],
            "decisions": int(n), "top_beats_average_pct": float((excess > 0).mean() * 100),
            "with_price_signal_posthoc": {k: {"mean_return_pct": float(v.mean() * 100), "fell_pct": float((v < 0).mean() * 100), "n": int(len(v))} for k, v in cells.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--workbook", type=Path, help="weekly workbook, to repeat the ranking on the app's data")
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
    extra = robustness(universes["city_gu"][0], universes["city_gu"][1], chosen)
    out = {"chosen_k": chosen, "results": results, "robustness_posthoc_city_gu": extra, "top_now": {"as_of": str(last.date()), "city_gu": now}}
    if args.workbook:
        out["weekly_workbook"] = weekly_translation(args.workbook)
        print("\n[주간 파일]", json.dumps(out["weekly_workbook"], ensure_ascii=False))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, v in results.items():
        print(f"\n== {name} (k={v['k_months']}개월)")
        for label, r in v.items():
            if label != "k_months":
                print(f"  {label:28s} 초과 {r['excess_pct_per_year']:+.2f}%p/년 CI [{r['ci24'][0]:+.2f},{r['ci24'][1]:+.2f}] | 하위군 {r['bottom_excess_pct']:+.2f} | 이긴 달 {r['top_beats_average_pct']:.0f}% | 연도 {r['years_top_beats_average']} | 평균지역 {r['average_region_pct']:.2f}% | 교체 {r['turnover_pct']:.0f}% 비용 {r['switching_cost_pct']:.1f}%p")
    for name, rows in extra.items():
        print(f"\n[견고성 · {name}]")
        for label, r in rows.items():
            annual = f" (연환산 {r['excess_pct_per_year_annualised']:+.2f})" if "excess_pct_per_year_annualised" in r else ""
            print(f"  {label:28s} 초과 {r['excess_pct_per_year']:+.2f}%p{annual} CI [{r['ci24'][0]:+.2f},{r['ci24'][1]:+.2f}] 연도 {r['years_top_beats_average']}")
    print("\n지금 상위:", {k: [x["region"] for x in v[:8]] for k, v in now.items()})


if __name__ == "__main__":
    main()
