"""Re-render forward_report.md from the CSV/JSON files of an earlier `score_forward.py` or `run_weekly.py` run (no data, no model needed).

    python scripts/build_forward_report.py forward_reports/latest
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.forwardreport import _markdown  # noqa: E402


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "forward_reports/latest")
    results = {
        "forward_summary.csv": pd.read_csv(directory / "forward_summary.csv"),
        "forward_paired_comparison.csv": pd.read_csv(directory / "forward_paired_comparison.csv"),
    }
    quality = json.loads((directory / "forward_data_quality.json").read_text(encoding="utf-8"))
    (directory / "forward_report.md").write_text(_markdown(results, quality), encoding="utf-8")
    print("wrote", directory / "forward_report.md")


if __name__ == "__main__":
    main()
