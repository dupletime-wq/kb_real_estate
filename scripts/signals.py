"""Buy / sell signals: show them, record them for a later forward check, score the record.

    python scripts/signals.py show  WORKBOOK.xlsx [--region 광명시 ...]
    python scripts/signals.py log   WORKBOOK.xlsx [--log-dir signal_log]
    python scripts/signals.py score WORKBOOK.xlsx [--log-dir signal_log]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast import selection, signals  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("show", "log", "score"))
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--region", nargs="*", default=[])
    ap.add_argument("--log-dir", type=Path, default=Path("signal_log"))
    args = ap.parse_args()
    kb = parse_kb_panel(args.workbook.read_bytes())
    if args.command == "score":
        scored = signals.score_signal_log(args.log_dir, kb)
        print(scored.to_string(index=False) if len(scored) else "결과가 확정된 기록이 아직 없습니다(26주 필요).")
        return
    table = signals.signal_table(kb)
    if args.command == "log":
        print(signals.write_signal_log(table, kb, args.log_dir)[1])
        print(selection.write_selection_log(selection.ranking(kb, table), kb, args.log_dir)[1])
        return
    table["판정"] = table.apply(signals.verdict, axis=1)
    cities = signals.training_regions(kb)
    print(f"기준일 {kb.sale.index.max().date()} · 시·구 {table.loc[cities, '판정'].value_counts().to_dict()}")
    rows = table.loc[[r for r in args.region if r in table.index]] if args.region else table.loc[cities][lambda x: (x.model_weeks <= 8) | (x.price_weeks <= 8)]
    for region, row in rows.iterrows():
        side = lambda p: f"{'매수' if row[p + '_hold'] else '매도'}({'처음부터' if row[p + '_since'] is None or row[p + '_since'] != row[p + '_since'] else row[p + '_since'].date()})"
        print(f"{region}: {row['판정']} | 모델 {side('model')} · 가격 {side('price')}" + ("" if row.price_known else " | 이번 주 지수 미관측"))


if __name__ == "__main__":
    main()
