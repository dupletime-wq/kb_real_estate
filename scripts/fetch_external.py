"""Collect external indicators into data/external/ and record them in data_manifest.json.

    python scripts/fetch_external.py khai                              # one request to the HOUSTAT portal (low volume)
    python scripts/fetch_external.py khai --file path/to/download.csv  # an official CSV / XLSX download or a user-supplied file
    python scripts/fetch_external.py verify                            # check the manifest hashes against the files

The K-HAI series is committed with its source attribution (HOUSTAT terms, article 10: free use with author and source stated). Availability
dates in the output use the actual publication date where one is known (data/external/khai_release_evidence.csv) and otherwise an assumed
lag (`--lag-days`, default 120); the assumption is recorded in the manifest and in every row's `available_at_basis`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kbforecast.external import khai  # noqa: E402
from kbforecast.external.availability import DEFAULT_LAG_DAYS  # noqa: E402
from kbforecast.external.manifest import update_manifest, verify_manifest  # noqa: E402

OUT = ROOT / "data" / "external" / "khai_regional_qy.csv"
EVIDENCE = ROOT / "data" / "external" / "khai_release_evidence.csv"
MANIFEST = ROOT / "data_manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["khai", "verify"])
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--lag-days", type=int, default=DEFAULT_LAG_DAYS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.what == "verify":
        problems = verify_manifest(MANIFEST, ROOT)
        print("\n".join(problems) or "manifest ok")
        return 1 if problems else 0
    evidence = pd.read_csv(EVIDENCE, parse_dates=["published_at"]) if EVIDENCE.exists() else None
    df = khai.load_file(args.file, args.lag_days, evidence) if args.file else khai.fetch_portal(evidence, args.lag_days)
    problems = khai.validate(df)
    if problems:
        print("validation problems:", *problems, sep="\n  ")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, date_format="%Y-%m-%d")
    per = df.groupby("region")["observation_date"].agg(["min", "max", "count"])
    entry = {
        "series": "KHAI_REGIONAL_OD", "description": "주택구입부담지수(K-HAI) 지역별, 분기, 원자료 (높을수록 구입 부담이 큼)",
        "source": khai.SOURCE, "source_url": khai.THEME_PAGE, "endpoint": khai.DATA_ENDPOINT if not args.file else f"file: {args.file.name}",
        "terms": "HOUSTAT 서비스이용약관 제10조: 저작자 및 출처 표시 조건으로 자유이용 허락. 출처: 한국주택금융공사 주택금융통계시스템(HOUSTAT)",
        "documented_access": "Open API (인증키 발급 필요): https://houstat.hf.go.kr/research/portal/openapi/openApiIntroPage.do",
        "retrieved_at": str(df["retrieved_at"].iloc[0]), "vintage": str(df["vintage"].iloc[0]), "payload_sha256": str(df["data_hash"].iloc[0]),
        "rows": int(len(df)), "regions": int(df["region"].nunique()), "first_observation": str(df["observation_date"].min().date()), "last_observation": str(df["observation_date"].max().date()),
        "by_region": {r: {"first": str(v["min"].date()), "last": str(v["max"].date()), "quarters": int(v["count"])} for r, v in per.iterrows()},
        "availability": {"assumed_lag_days": args.lag_days, "published_dates_known": evidence["observation_period"].tolist() if evidence is not None else [], "evidence_file": "data/external/khai_release_evidence.csv"},
        "revision_status": khai.REVISION_STATUS, "validation_problems": problems,
        "caveat": "Latest vintage only. The series was re-based/re-estimated over time (e.g. changes of the house-price source around 2013 are documented by HF but not machine-readable here); treat early-sample values as revised, not as real-time.",
    }
    update_manifest(MANIFEST, "khai_regional_qy", entry, args.out)
    print(f"wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}: {len(df)} rows, {df['region'].nunique()} regions, {df['observation_date'].min().date()} .. {df['observation_date'].max().date()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
