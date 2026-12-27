"""Pre-registered forward forecast log (see kbforecast/forecastlog.py).

    python scripts/forecast_log.py log   path/to/KB_주간시계열.xlsx [--hub] [--log-dir forecast_log] [--all-regions]
                                         [--targets sale,jeonse] [--variants current,off]
    python scripts/forecast_log.py score path/to/KB_주간시계열.xlsx [--hub] [--log-dir forecast_log]

`log` fits the production engine on the data up to the latest week for every target (sale and jeonse index) and variant, and stores the
live-origin forecasts of every anchor horizon with commit / data fingerprint / model configuration. Variants:
  current          the engine as it is (labelled with ENGINE_VERSION)
  off              the same engine with the v8 corrections switched off: no jeonse drift correction, plain volatility-scaled intervals
                   (labelled "<ENGINE_VERSION>-off"); logging both on every origin is what lets `score` compare them on identical rows
  diffusion        sale only, paired Gyeonggi 52-week baseline and diffusion candidate from one fit
  relative-momentum sale only, Seoul 28 series at 52 and 104 weeks: v8 + clipped slope x 104-week Seoul-vs-Gyeonggi momentum; paired baseline from one fit
  relative-momentum-interval  sale only: relative-momentum plus a 78-week forecast (mean of the 52- and 104-week candidates) and a 104-week interval (0.8 x the base half-widths around the candidate)
  short-momentum   sale only, non-Seoul city/gu series at 13 and 26 weeks: 0.85 * current + 0.15 * 4-week trend; paired baseline from one fit
  relative-price   candidate, sale only: Seoul 28 series at 78 and 104 weeks, v8 plus a correction from Seoul/Gyeonggi relative price
                   (labelled "<ENGINE_VERSION>-relative-price"; derived from the `current` fit, intervals unchanged)
  jeonse-centered  candidate, jeonse only: the 52+ week interval floor measured around the average return instead of around zero
                   (labelled "<ENGINE_VERSION>-jeonse-centered")
Run it each time new weeks arrive (the file name carries origin date, data id, target, variant and a configuration hash, so a repeat on the
same data does nothing, revised data or another model version never overwrites an earlier record). `score` compares matured entries with
prices that were actually observed, per target and variant, and pairs `current` with `off` on identical rows. Commit the log directory; do
not edit entries after the fact. A full `log` run fits the engine once per target and variant (about 2-3 minutes each).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.engine import ENGINE_VERSION, fit_engine, recommended_workers  # noqa: E402
from kbforecast.forecastlog import TARGETS, compare_variants, load_log, score_log, summarize, write_log  # noqa: E402
from kbforecast.hub import extend_kb_panel, fetch_hub  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel, seoul_region_keys  # noqa: E402
from kbforecast.sale_signals import DESTINATIONS, HORIZON, apply_diffusion  # noqa: E402
from kbforecast.relative_momentum import HORIZONS as RM_HORIZONS, apply_relative_momentum, apply_relative_momentum_interval  # noqa: E402
from kbforecast.short_momentum import HORIZONS as SM_HORIZONS, apply_short_momentum, scope as sm_scope  # noqa: E402
from kbforecast.relative_price import CANDIDATES, SPEC, apply_relative_price, live_summary  # noqa: E402
from kbforecast.overlay import load_base_rate, load_cd91  # noqa: E402

# name -> (variant label in the log, fit_engine overrides, targets it applies to)
# candidates logged next to a baseline of the same series from one fit: name -> (apply, regions(kb), horizons)
PAIRED = {"diffusion": (apply_diffusion, lambda kb: DESTINATIONS, {HORIZON}), "short-momentum": (apply_short_momentum, sm_scope, set(SM_HORIZONS)),
          "relative-momentum": (lambda fit, kb: apply_relative_momentum(fit, kb)[0], lambda kb: seoul_region_keys(kb.hierarchy), set(RM_HORIZONS)),
          "relative-momentum-interval": (lambda fit, kb: apply_relative_momentum_interval(fit, kb)[0], lambda kb: seoul_region_keys(kb.hierarchy), {*RM_HORIZONS, 78})}
RELATIVE = ("relative-price", *CANDIDATES)  # candidates derived from the `current` fit by relative_price.apply_relative_price
VARIANTS = {
    "current": (ENGINE_VERSION, {}, TARGETS),
    "off": (f"{ENGINE_VERSION}-off", {"drift_shrink": 0.0, "robust_intervals": False}, TARGETS),
    "jeonse-centered": (f"{ENGINE_VERSION}-jeonse-centered", {"interval_floor_centered": True}, ("jeonse",)),
    "diffusion": (f"{ENGINE_VERSION}-diffusion", {}, ("sale",)),
    "relative-momentum": (f"{ENGINE_VERSION}-relative-momentum", {}, ("sale",)),
    "relative-momentum-interval": (f"{ENGINE_VERSION}-relative-momentum-interval", {}, ("sale",)),  # + derived 78-week forecast and a candidate 104-week interval  # Seoul 52 and 104 weeks, from the `current` fit only
    "short-momentum": (f"{ENGINE_VERSION}-short-momentum", {}, ("sale",)),  # non-Seoul city/gu, 13 and 26 weeks
    "relative-price": (f"{ENGINE_VERSION}-relative-price", {}, ("sale",)),  # post-step on the `current` fit, no separate fit
    **{name: (f"{ENGINE_VERSION}-{name}", {}, ("sale",)) for name in CANDIDATES},  # relative-price-50 / -100 / relative-gangnam: same, with their own signals and weights
}


def load_panel(path: Path, use_hub: bool):
    kb = parse_kb_panel(path.read_bytes())
    if use_hub:
        kb, report = extend_kb_panel(kb, fetch_hub(kb.hierarchy))
        print(report.message)
    return kb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["log", "score"])
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--hub", action="store_true", help="extend the workbook with newer weeks from the KB data hub first")
    parser.add_argument("--log-dir", type=Path, default=Path("forecast_log"))
    parser.add_argument("--all-regions", action="store_true", help="log all 197 regions (default: Seoul series, national and the aggregates)")
    parser.add_argument("--targets", default=",".join(TARGETS), help="comma-separated: sale, jeonse")
    parser.add_argument("--variants", default="current,off", help=f"comma-separated, from {', '.join(VARIANTS)}")
    parser.add_argument("--note", default="")
    parser.add_argument("--workers", default="1", help="processes for the anchor fits: a number or 'auto' (CPUs and memory permitting); the predictions are identical, only faster")
    args = parser.parse_args()

    kb = load_panel(args.workbook, args.hub)
    workers = recommended_workers() if args.workers == "auto" else max(1, int(args.workers))
    if args.command == "log":
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
        unknown = [t for t in targets if t not in TARGETS] + [v for v in variants if v not in VARIANTS]
        if unknown:
            parser.error(f"unknown target or variant: {unknown}")
        regions = None if args.all_regions else seoul_region_keys(kb.hierarchy) | {"전국", "수도권", "6개광역시", "기타지방"}
        for target in targets:
            model_kb = kb if target == "sale" else kb.swap_target()
            rate, cd = (load_base_rate(None), load_cd91(None)) if target == "sale" else (None, None)  # the Seoul rate overlay is for the sale index only
            current_fit = None
            for name in sorted(variants, key=lambda v: v in RELATIVE or v in PAIRED):  # the candidate is derived from `current`, so that is fitted first
                label, overrides, applies_to = VARIANTS[name]
                if target not in applies_to:
                    continue
                if name in RELATIVE or name in PAIRED:
                    current_fit = current_fit or fit_engine(model_kb, rate=rate, cd=cd, target=target, workers=workers)
                if name in PAIRED:
                    # A separate baseline of the same series avoids collisions with other variants' snapshots.
                    apply, regions_of, horizons_of = PAIRED[name]
                    candidate = apply(current_fit, kb)
                    for version, result in [(label + "-base", current_fit), (label, candidate)]:
                        _, message = write_log(result, kb, args.log_dir, regions_of(kb), args.note,
                                               target=target, variant=version, horizons=horizons_of)
                        print(f"[{target} / {version}] {message}")
                    continue
                if name in RELATIVE:
                    fit, diagnostics = apply_relative_price(current_fit, kb, signals=CANDIDATES.get(name))
                    _, message = write_log(fit, kb, args.log_dir, seoul_region_keys(kb.hierarchy), args.note, target=target, variant=label,
                                           horizons=set(SPEC["horizons"]), extra_metadata={"relative_price": live_summary(diagnostics)})
                else:
                    fit = fit_engine(model_kb, rate=rate, cd=cd, target=target, workers=workers, **overrides)
                    current_fit = fit if name == "current" else current_fit
                    _, message = write_log(fit, kb, args.log_dir, regions, args.note, target=target, variant=label)
                print(f"[{target} / {label}] {message}")
        return
    log = load_log(args.log_dir)
    scored = score_log(log, kb)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    matured = int(scored["y"].notna().sum())
    print(f"기록 {len(log)}행 중 실현된 {matured}행 (데이터 마지막 주 {kb.sale.index.max().date()})")
    print(summarize(scored, kb).round(3).to_string(index=False))
    for name in ("off", "jeonse-centered", *PAIRED, *RELATIVE):
        base, new = VARIANTS["current"][0], VARIANTS[name][0]
        if name in PAIRED:
            base = new + "-base"
        if name == "off":
            base, new = new, base  # change = current (new) relative to corrections-off (base)
        paired = compare_variants(scored, kb, base, new)
        if not paired.empty:
            print(f"\n같은 원점·지역·기간에서 '{base}' → '{new}' 짝지어 비교 (변화율 음수 = 후자가 더 좋음)")
            print(paired.round(3).to_string(index=False))
    rp = scored[scored["variant"].isin([VARIANTS[n][0] for n in RELATIVE])]
    if not rp.empty:
        print("\n상대가격 후보: 기록된 서울 78·104주 행 중 보정이 실제로 적용된 건과 v8 값으로 대체된 건")
        print(rp.groupby(["variant", "horizon", "adjust_status"]).size().rename("rows").reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
