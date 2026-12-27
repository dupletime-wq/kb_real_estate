"""Downturn warning flags for the latest origin of a workbook: print them, append them to a forward log, and score the log later.

    python scripts/downturn_flags.py show  20261221_주간시계열.xlsx            # counts per level and the regions at levels 2 and 3
    python scripts/downturn_flags.py log   20261221_주간시계열.xlsx --log-dir downturn_log
    python scripts/downturn_flags.py score 20270621_주간시계열.xlsx --log-dir downturn_log

The flags never change a forecast. The rule is in kbforecast/downturn.py and fixed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast import downturn as dt  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["show", "log", "score"])
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--log-dir", type=Path, default=Path("downturn_log"))
    args = parser.parse_args()
    kb = parse_kb_panel(args.workbook.read_bytes())
    flags = dt.downturn_flags(kb)
    pd.set_option("display.width", 200)
    if args.command == "show":
        cur = dt.current_summary(flags)
        print(f"기준일 {flags.index.get_level_values('date').max().date()}: " + ", ".join(f"{dt.LEVELS[k]} {int((cur['level'] == k).sum())}개" for k in sorted(dt.LEVELS)))
        print(cur[cur["level"] >= 2].sort_values(["level", "r13"], ascending=[False, True])[["label", "r13"]].round(4).to_string())
    elif args.command == "log":
        print(dt.write_flag_log(flags, kb, args.log_dir)[1])
    else:
        print(dt.score_flag_log(args.log_dir, kb).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
