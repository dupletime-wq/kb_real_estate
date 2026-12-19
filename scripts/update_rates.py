"""Refresh the policy rate and CD91 from ECOS into a *new* directory (the bundled snapshots are not touched).

    ECOS_API_KEY=... python scripts/update_rates.py --reference-date 2026-12-14 --out-dir rates_runs/2026-12-14

Writes base_rate.csv, cd91.csv and rates_status.json (source, last observation, last change, staleness, validation problems, content hashes).
Without a key it writes the status of the bundled snapshot and says that it is a snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.rates_update import refresh_rates  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-date", default=str(pd.Timestamp.today().date()))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = refresh_rates(os.environ.get("ECOS_API_KEY") or None, pd.Timestamp(args.reference_date))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result["rate"].frame.to_csv(args.out_dir / "base_rate.csv", index=False)
    result["cd"].frame.to_csv(args.out_dir / "cd91.csv", index=False)
    (args.out_dir / "rates_status.json").write_text(json.dumps(result["status"], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for name in ("base_rate", "cd91"):
        st = result["status"][name]
        print(f"{name}: {st['source']} through {st['known_through']} (last change {st['last_change']}), stale={st['stale']} - {st['message']}")


if __name__ == "__main__":
    main()
