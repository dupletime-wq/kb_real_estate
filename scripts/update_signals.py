"""Weekly unattended run: read the newest KB data from the data hub, record signals and region ranking, report what changed.

    python scripts/update_signals.py --log-dir data/signal_log --history signal_log [--bundle data/bundle.npz] [--summary summary.md] [--dry-run]

Nothing is downloaded beyond one request when the newest week is already recorded (and the bundle, if asked for, is current). No workbook
or key is needed. Raw KB data is not saved. With --bundle the sale and jeonse engines are trained on the whole country and what the app
needs to draw its Seoul / Gyeonggi screen is written there (kbforecast/bundle.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast import bundle, downturn, hub, hub_panel, selection, signals  # noqa: E402
from kbforecast.engine import fit_engine, recommended_workers  # noqa: E402
from kbforecast.kb_panel import KBPanel, _monday  # noqa: E402
from kbforecast.overlay import load_base_rate, load_cd91  # noqa: E402
from kbforecast.stat_validation import forward_status, run_family  # noqa: E402

STALE_DAYS = 24


def latest_hub_week(get: hub.Getter) -> pd.Timestamp:
    dates = hub._price_call(get, hub.PRICE_KINDS["sale"], None)["날짜리스트"]
    return _monday(pd.to_datetime(dates[-1], format="%Y%m%d"))


def recorded(origin: pd.Timestamp, dirs: list[Path]) -> bool:
    return any(list(d.glob(f"{origin.date().isoformat()}_*.csv")) for d in dirs)


def changes(table: pd.DataFrame, previous: pd.DataFrame) -> pd.DataFrame:
    """Regions whose verdict differs from the previous record."""
    before = previous.set_index("region").apply(signals.verdict, axis=1)
    now = table.apply(signals.verdict, axis=1)
    both = pd.DataFrame({"before": before.reindex(now.index), "now": now}).dropna()
    return both[both["before"] != both["now"]]


def report(kb: KBPanel, table: pd.DataFrame, ranked: pd.DataFrame, dirs: list[Path]) -> str:
    origin = kb.sale.index.max()
    cities = signals.training_regions(kb)
    verdicts = table.loc[cities].apply(signals.verdict, axis=1)
    lines = [f"## KB 주간 신호 · 기준일 {origin.date()}", "", "시·구 " + " · ".join(f"{k} {v}곳" for k, v in verdicts.value_counts().items()), ""]
    log = signals.read_signal_logs(*dirs)
    earlier = log[log["origin"] < origin]
    if len(earlier):
        last = earlier["origin"].max()
        diff = changes(table.loc[cities], earlier[earlier["origin"] == last])
        lines += [f"### 판정이 바뀐 곳 ({last.date()} 기록 대비 {len(diff)}곳)"]
        lines += [f"- {region}: {row['before']} → **{row['now']}**" for region, row in diff.iterrows()] or ["- 없음"]
    else:
        lines += ["이전 기록이 없어 비교하지 않았습니다."]
    lines += ["", "### 최근 26주 상승률 상위 10곳"]
    lines += [f"- {region}: {row['sale_pct']:+.1f}% · {row['verdict']}" for region, row in ranked.head(10).iterrows()]
    scored = signals.score_signal_log(dirs[0], kb, signals.HORIZON, *dirs[1:])
    lines += ["", f"### 지난 신호의 {signals.HORIZON}주 성적"]
    lines += [f"- {r.verdict}: 평균 {r.mean_return_pct:+.1f}%, 하락 {r.fell_pct:.0f}% (기록 {r.origins}회)" for r in scored.itertuples()] or ["- 결과가 확정된 기록이 아직 없습니다."]
    return "\n".join(lines) + "\n"


def make_bundle(kb: KBPanel, table: pd.DataFrame, path: Path) -> None:
    fits = {"sale": fit_engine(kb, rate=load_base_rate(None), cd=load_cd91(None), workers=recommended_workers()),
            "jeonse": fit_engine(kb.swap_target(), target="jeonse", workers=recommended_workers())}
    family = {target: run_family(fit, kb, target) for target, fit in fits.items()}
    bundle.write(path, kb, fits, table, family, downturn.evaluate_flags(kb, downturn.downturn_flags(kb)),
                 forward_status(Path(__file__).resolve().parents[1] / "forecast_log", kb))


def main(argv: list[str] | None = None, get: hub.Getter | None = None, today: pd.Timestamp | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", type=Path, required=True, help="where new records are written")
    ap.add_argument("--history", type=Path, action="append", default=[], help="older records to compare with (read only)")
    ap.add_argument("--summary", type=Path, help="append the markdown report to this file")
    ap.add_argument("--bundle", type=Path, help="train the engines and write what the app's Seoul / Gyeonggi screen needs here")
    ap.add_argument("--dry-run", action="store_true", help="compute and report even if already recorded; write no record")
    args = ap.parse_args(argv)
    get = get or hub.http_getter()
    dirs = [args.log_dir, *args.history]
    week = latest_hub_week(get)
    today = today or pd.Timestamp.now().normalize()
    if (today - week).days > STALE_DAYS:
        print(f"::warning::KB 데이터허브의 최신 주가 {week.date()}로 오래됐습니다. API가 바뀌었는지 확인하세요.")
    fresh = args.bundle is None or bundle.is_current(args.bundle, week)
    if recorded(week, dirs) and fresh and not args.dry_run:
        text = f"## KB 주간 신호\n\n새 자료가 없습니다. {week.date()} 주는 이미 기록돼 있습니다.\n"
    else:
        kb = hub_panel.load_hub_panel(get)
        table = signals.signal_table(kb)
        ranked = selection.ranking(kb, table.loc[signals.training_regions(kb)])
        text = report(kb, table, ranked, dirs)
        if args.bundle:
            make_bundle(kb, table, args.bundle)
            text += f"\n앱에 보여 줄 서울·경기 결과를 만들었습니다 (기준일 {kb.sale.index.max().date()}).\n"
        if not args.dry_run:
            print(signals.write_signal_log(table, kb, args.log_dir)[1])
            print(selection.write_selection_log(ranked, kb, args.log_dir)[1])
    print(text)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
