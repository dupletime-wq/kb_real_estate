"""Rebuild kbforecast/hub_regions.json: which hub node is which workbook region, matched by values only (never by name).

    python scripts/build_hub_regions.py WORKBOOK.xlsx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast import hub, hub_panel  # noqa: E402
from kbforecast.kb_panel import parse_kb_panel  # noqa: E402

PROXY = hub.PROXY_BASE  # sentiment scopes the hub lacks fall back to Seoul (its two halves) or the nationwide series


def matches(values: pd.Series, nodes: pd.DataFrame, tol: float) -> list[str]:
    """Nodes that reproduce every week both have (at least 20, or all the region's weeks)."""
    s = values.dropna()
    common = nodes.reindex(s.index)
    diff = common.sub(s, axis=0).abs()
    enough = common.notna().sum() >= min(20, len(s))
    return [c for c in nodes.columns if enough[c] and diff[c].max() < tol]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workbook", type=Path)
    args = ap.parse_args()
    kb = parse_kb_panel(args.workbook.read_bytes())
    parent_of: dict[str, str | None] = {}
    raw = hub_panel.full_history(hub.http_getter())

    def get(endpoint, params):
        data = raw(endpoint, params)
        if endpoint.endswith("priceIndex"):
            for item in data["데이터리스트"]:
                parent_of.setdefault(item["지역코드"], params.get("지역코드"))
        return data

    data = hub.fetch_hub(kb.hierarchy, get=get, workers=8)
    found: dict[str, str] = {}
    for kind, frame in (("sale", kb.sale), ("jeonse", kb.jeonse)):
        nodes = pd.DataFrame(data.prices[kind]).rename(index=hub_panel._monday)
        observed = frame.where(kb.observed[kind])
        for key in frame.columns:
            candidates = matches(observed[key], nodes, 1e-6)
            top = [c for c in candidates if parent_of[c] is None]  # a province and its only district can carry the same values
            candidates = top or candidates
            if len(candidates) != 1:
                raise SystemExit(f"{kind} {key}: 일치하는 허브 노드가 {len(candidates)}개입니다 {candidates}")
            if found.setdefault(key, candidates[0]) != candidates[0]:
                raise SystemExit(f"{key}: 매매와 전세가 서로 다른 노드에 일치합니다")

    scopes = sorted(set().union(*[f.columns for f in kb.sentiment.values()]))
    codes: dict[str, str] = {}
    for scope in scopes:
        per_key = set()
        for key, frame in kb.sentiment.items():
            series = data.sentiment[key]
            nodes = pd.DataFrame(series).rename(index=hub_panel._monday)
            per_key.update(matches(frame[scope], nodes, 0.06) if len(series) else [])
        if len(per_key) == 1:
            codes[scope] = per_key.pop()
        elif len(per_key) > 1:
            raise SystemExit(f"심리지표 {scope}: 일치하는 코드가 여러 개입니다 {per_key}")
    proxy = {scope: PROXY.get(scope, "전국") for scope in scopes if scope not in codes}
    regions = []
    for key in kb.sale.columns:
        row = kb.hierarchy.loc[key]
        entry = {c: (None if pd.isna(row[c]) else row[c]) for c in ("key", "name", "level", "province", "parent", "sentiment_scope")}
        regions.append(entry | {"code": found[key], "via": parent_of[found[key]]})
    spec = {"built_from_week": kb.last_date.date().isoformat(), "regions": regions, "sentiment_codes": codes, "sentiment_proxy": proxy}
    hub_panel.REGIONS.write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"지역 {len(regions)}개, 심리지표 {len(codes)}개 범위 + 대체 {proxy}")


if __name__ == "__main__":
    main()
