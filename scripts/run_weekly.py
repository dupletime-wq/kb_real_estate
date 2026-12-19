"""Weekly forward-validation run (see kbforecast/weekly.py and docs/weekly_automation.md).

    python scripts/run_weekly.py --workbook path/to/KB_주간시계열.xlsx            # a local file
    KB_WORKBOOK_URL=https://... python scripts/run_weekly.py                       # a download (optional KB_WORKBOOK_TOKEN)
    python scripts/run_weekly.py --dry-run                                         # compute and report, write nothing into any log directory

Environment: KB_WORKBOOK_PATH / KB_WORKBOOK_URL / KB_WORKBOOK_TOKEN (workbook source), ECOS_API_KEY (rate refresh). None of them is ever printed.
Exit code: 0 for ok / up_to_date / not_configured, 2 for partial_failure, 1 for failed.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.forward_candidates import CANDIDATES, TARGETS, enabled_candidates  # noqa: E402
from kbforecast.weekly import run_weekly, summary_markdown  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=os.environ.get("KB_WORKBOOK_PATH") or None)
    parser.add_argument("--log-dir", type=Path, default=Path("forward_log"), help="where new entries are written")
    parser.add_argument("--existing-log-dir", type=Path, action="append", default=[], help="read-only directories with earlier entries (duplicates are checked against them, they are scored too)")
    parser.add_argument("--report-dir", type=Path, default=Path("forward_reports/latest"))
    parser.add_argument("--no-hub", action="store_true", help="do not extend the workbook with newer weeks from the KB data hub")
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument("--candidates", default=None, help=f"comma-separated from {', '.join(CANDIDATES)} (default: forward_candidates.json)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-stale", action="store_true", help="continue although the data checks report an error (the run is then marked in its summary)")
    args = parser.parse_args()

    names = [c.strip() for c in args.candidates.split(",")] if args.candidates else enabled_candidates()
    summary = run_weekly(
        workbook=args.workbook, workbook_url=os.environ.get("KB_WORKBOOK_URL") or None, workbook_token=os.environ.get("KB_WORKBOOK_TOKEN") or None,
        log_dir=args.log_dir, existing_dirs=tuple(args.existing_log_dir), report_dir=args.report_dir, use_hub=not args.no_hub,
        ecos_key=os.environ.get("ECOS_API_KEY") or None, targets=tuple(t.strip() for t in args.targets.split(",")), candidate_names=names,
        dry_run=args.dry_run, allow_stale=args.allow_stale,
    )
    text = summary_markdown(summary)
    print(text)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    return {"ok": 0, "up_to_date": 0, "not_configured": 0, "partial_failure": 2}.get(summary["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
