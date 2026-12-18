"""Mutation check of the integrity and leakage guards: break the code on purpose and confirm that a test notices.

    python scripts/mutation_check.py [--only NAME]

Each mutation edits one source file in memory-safe fashion (the original is restored afterwards, even on error), runs the named tests and
requires them to FAIL. A mutation whose tests still pass means that guard is not actually protected. Exit code 1 if any survives.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

# (name, file, old text, new text, pytest selector that must fail)
MUTATIONS = [
    ("input hash ignored in the file name -> a revised snapshot is treated as already logged", "kbforecast/forecastlog.py",
     "stem = f\"{origin}_{_slug(target)}_{_slug(variant)}_{spec_hash[:8]}_{snap['input_snapshot_hash'][:8]}\"", "stem = f\"{origin}_{_slug(target)}_{_slug(variant)}_{spec_hash[:8]}\"",
     "tests/test_forecastlog.py -k 'changed_value or never_collide or double_counts'"),
    ("model spec includes the origin date -> the hash changes every week", "kbforecast/engine.py",
     "\"engine_version\": ENGINE_VERSION,\n        \"target\": s.get(\"target\", \"sale\"),", "\"engine_version\": ENGINE_VERSION, \"origin\": str(fit.last_date),\n        \"target\": s.get(\"target\", \"sale\"),",
     "tests/test_forecastlog.py -k spec_hash"),
    ("CSV checksum no longer checked -> an edited log is read", "kbforecast/forecastlog.py",
     "(meta.get(\"status\") != \"complete\" or (meta.get(\"csv_sha256\") and meta[\"csv_sha256\"] != _sha256_file(csv)))", "(meta.get(\"status\") != \"complete\")",
     "tests/test_forecastlog.py -k corrupted"),
    ("a CSV without its JSON is read as a legacy file", "kbforecast/forecastlog.py",
     "        if not sidecar.exists():  # a CSV without its metadata is an unfinished run, never data (legacy files always had a JSON)\n            continue\n        meta = json.loads(sidecar.read_text(encoding=\"utf-8\"))",
     "        meta = json.loads(sidecar.read_text(encoding=\"utf-8\")) if sidecar.exists() else {}", "tests/test_forecastlog.py -k interrupted"),
    ("rows logged after their target date count as forward", "kbforecast/forecastlog.py",
     "out[\"forward_valid\"] = (out[\"kind\"] == \"prospective\") & ((logged < out[\"target_date\"]) | logged.isna())", "out[\"forward_valid\"] = True",
     "tests/test_forecastlog.py -k 'forward_results or backfill'"),
    ("zero or negative prices are scored", "kbforecast/forecastlog.py", "price = {name: frame.where(frame > 0) for name, frame in frames.items()}", "price = {name: frame for name, frame in frames.items()}",
     "tests/test_forecastlog.py -k 'never_scored'"),
    ("jeonse rows scored against the sale index", "kbforecast/forecastlog.py", "p = price.get(row.target)", "p = price.get(\"sale\")", "tests/test_forecastlog.py -k jeonse_rows"),
    ("pairing ignores the common input snapshot", "kbforecast/forecastlog.py", "mismatch = ha.notna() & hb.notna() & (ha != hb)", "mismatch = ha.notna() & False", "tests/test_forecastlog.py -k 'input_snapshots'"),
    ("revisions are not resolved before pairing", "kbforecast/forecastlog.py",
     "    dup = ordered.duplicated(key, keep=\"first\")\n    return ordered[~dup], ordered[dup]", "    return ordered, ordered.iloc[0:0]", "tests/test_forecastlog.py -k 'input_snapshots or first_one'"),
    ("a rebased index is scored", "kbforecast/forecastlog.py", "is_rebase = np.isfinite(rebased) & (np.abs(rebased - 1.0) > REBASE_TOLERANCE)", "is_rebase = np.isfinite(rebased) & False", "tests/test_forecastlog.py -k rebase"),
    ("an already logged origin is logged again", "kbforecast/weekly.py", "        if existing:\n            summary[\"skipped\"].append", "        if False:\n            summary[\"skipped\"].append", "tests/test_weekly.py -k 'repeat_does_nothing or new_week'"),
    ("a dry run writes", "kbforecast/forecastlog.py", "    if dry_run:\n        return csv,", "    if False:\n        return csv,", "tests/test_forecastlog.py tests/test_weekly.py -k dry_run"),
    ("the ECOS key is not scrubbed from errors", "kbforecast/rates_update.py", "return text.replace(secret, \"***\") if secret else text", "return text", "tests/test_weekly.py -k scrubbed"),
    ("stale rates are not flagged", "kbforecast/rates_update.py", "stale = lag > STALE_AFTER_DAYS", "stale = False", "tests/test_weekly.py -k stale_series"),
    ("hub content hash left out of the fingerprint", "kbforecast/hub.py", "fingerprint=f\"{kb.fingerprint}+hub{new_dates[-1]:%Y%m%d}+{content[:10]}\"", "fingerprint=f\"{kb.fingerprint}+hub{new_dates[-1]:%Y%m%d}\"", "tests/test_hub.py -k same_date"),
    ("the dynamic drift share peeks at labels that have not closed", "kbforecast/research/jeonse_post.py", "closed = usable & (dpos + horizon <= o) & (dpos + horizon > o - window_weeks)", "closed = usable & (dpos <= o + 10**6) & (dpos + horizon > o - window_weeks)", "tests/test_jeonse_post.py -k dynamic"),
    ("the regional interval floor uses labels that have not closed", "kbforecast/research/jeonse_post.py", "block = arr[: i - horizon + 1]\n        vals = block[np.isfinite(block)]\n        if vals.size < min_rows:", "block = arr[: i + 1]\n        vals = block[np.isfinite(block)]\n        if vals.size < min_rows:", "tests/test_jeonse_post.py -k closed"),
    ("Seoul is adjusted by the drift variants", "kbforecast/research/jeonse_post.py", "skip = np.asarray(out.index.get_level_values(\"region\").isin(exempt))", "skip = np.zeros(len(out), bool)", "tests/test_jeonse_post.py -k drift_variants"),
    ("recency weights ignore the purge (train on rows after the refit origin)", "kbforecast/evaluation.py", "weights = None if cfg.half_life_weeks is None else np.power(0.5, (origin - row_date_pos[tr]) / float(cfg.half_life_weeks))", "weights = None", "tests/test_jeonse_features.py -k weights"),
    ("the causal rate hash looks past the origin", "kbforecast/hashing.py", "frame = s.frame if as_of is None else s.frame[pd.to_datetime(s.frame[\"date\"]) <= pd.Timestamp(as_of)]", "frame = s.frame", "tests/test_forecastlog.py -k rate_refresh"),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="substring of a mutation name")
    args = parser.parse_args()
    survivors, checked = [], 0
    for name, rel, old, new, selector in MUTATIONS:
        if args.only and args.only not in name:
            continue
        path = ROOT / rel
        original = path.read_text(encoding="utf-8")
        if original.count(old) != 1:
            print(f"[skip] {name}: the text to mutate was not found exactly once in {rel}")
            survivors.append(name + " (not applicable)")
            continue
        try:
            path.write_text(original.replace(old, new), encoding="utf-8")
            cmd = [sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", *selector.replace("'", "").split(" -k ")[0].split(), "-k", selector.split(" -k ")[1].strip("'") if " -k " in selector else ""]
            cmd = [c for c in cmd if c != ""]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
        finally:
            path.write_text(original, encoding="utf-8")
        checked += 1
        killed = result.returncode != 0
        print(f"[{'killed ' if killed else 'SURVIVED'}] {name}")
        if not killed:
            survivors.append(name)
    print(f"\n{checked - len([s for s in survivors if not s.endswith('(not applicable)')])}/{checked} mutations caught" + (f"; survivors: {survivors}" if survivors else ""))
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
