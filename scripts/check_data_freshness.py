"""Check the freshness and consistency of the inputs without fitting anything.

    python scripts/check_data_freshness.py path/to/KB_주간시계열.xlsx [--hub] [--json out.json]

Reports the KB workbook (and hub) last week, the policy-rate and CD91 last dates (a stale series is reported as 'not collected', not as
'unchanged'), coverage of the latest week, gaps, non-positive prices. Exit code 1 if any check is an error.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.hub import HubError, extend_kb_panel, fetch_hub  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel  # noqa: E402
from kbforecast.rates_update import refresh_rates  # noqa: E402
from kbforecast.weekly import check_data  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--hub", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    kb = parse_kb_panel(args.workbook.read_bytes())
    code = None
    if args.hub:
        try:
            kb, report = extend_kb_panel(kb, fetch_hub(kb.hierarchy))
            code = report.code
            print(f"hub: {report.code} - {report.message}")
        except HubError as exc:
            code = "unavailable"
            print(f"hub: unavailable - {str(exc)[:200]}")
    rates = refresh_rates(os.environ.get("ECOS_API_KEY") or None, kb.sale.index.max())
    checks = check_data(kb, pd.Timestamp.today(), rates["status"], code)
    for c in checks:
        print(f"[{c['level']:5}] {c['check']}: {c['message']}")
    if args.json:
        args.json.write_text(json.dumps({"checks": checks, "rates": rates["status"], "hub": code}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 1 if any(c["level"] == "error" for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
