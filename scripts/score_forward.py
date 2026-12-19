"""Score the forward log against the prices observed so far and write the result files.

    python scripts/score_forward.py path/to/KB_주간시계열.xlsx [--hub] [--log-dir forecast_log] [--log-dir forward_log] [--out-dir forward_reports/latest]

Writes forward_summary.csv, forward_by_region.csv, forward_by_horizon.csv, forward_by_period.csv, forward_paired_comparison.csv,
forward_interval_summary.csv, forward_data_quality.json and forward_report.md. Read-only on the logs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.forecastlog import load_log, score_log  # noqa: E402
from kbforecast.forward_candidates import CANDIDATES  # noqa: E402
from kbforecast.forwardreport import build_forward_outputs, write_forward_outputs  # noqa: E402
from kbforecast.hub import extend_kb_panel, fetch_hub  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--hub", action="store_true")
    parser.add_argument("--log-dir", type=Path, action="append", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("forward_reports/latest"))
    args = parser.parse_args()
    kb = parse_kb_panel(args.workbook.read_bytes())
    if args.hub:
        kb, report = extend_kb_panel(kb, fetch_hub(kb.hierarchy))
        print(report.message)
    dirs = args.log_dir or [Path("forecast_log")]
    log = pd.concat([load_log(d) for d in dirs], ignore_index=True)
    scored = score_log(log, kb)
    labels = {name: label for name, (label, *_r) in CANDIDATES.items()}
    outputs = build_forward_outputs(scored, kb, dirs[0], compare=[(labels["off"], labels["current"]), (labels["current"], labels["jeonse-centered"])])
    for p in write_forward_outputs(outputs, args.out_dir):
        print("wrote", p)
    print(outputs["forward_report.md"])


if __name__ == "__main__":
    main()
