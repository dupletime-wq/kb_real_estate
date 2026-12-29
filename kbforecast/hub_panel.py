"""Build the whole KB weekly panel from the KB data hub, without a workbook.

The hub has the same weekly series as the workbook (cell for cell where both have a value; checked when the region map was built), so only
the list of regions is kept here: `hub_regions.json` holds the workbook's region hierarchy and each region's hub code, no index values.
It is rebuilt with `scripts/build_hub_regions.py` when KB reorganises its regions.

Differences from the workbook, reported in the panel's warnings:
  * the hub has no weekly sentiment for some aggregate / former regions; Seoul (for the two halves of Seoul) or the nationwide series is
    used for them;
  * hub sentiment is rounded to 0.1.
The endpoint is unofficial, so any missing region or a short history raises `HubError` instead of returning a partial panel.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import pandas as pd

from .hub import PRICE_KINDS, SENTIMENT_ENDPOINTS, Getter, HubError, _price_call, _series, http_getter
from .kb_panel import KBPanel, _fill_short_gaps, _monday

REGIONS = Path(__file__).with_name("hub_regions.json")
FULL_HISTORY = "99"  # the hub's 기간 parameter; without it only about two years come back
MIN_WEEKS = 900
MIN_COVERAGE = 0.95  # share of the regions that must have the latest week


def full_history(get: Getter) -> Getter:
    return lambda endpoint, params: get(endpoint, dict(params, 기간=FULL_HISTORY))


def _weekly(columns: dict[str, pd.Series], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frame = pd.DataFrame(columns).reindex(pd.date_range(start, end, freq="W-MON"))
    frame.index.name = "date"
    return frame


def _fetch_kind(get: Getter, kind: str, regions: list[dict], workers: int) -> dict[str, pd.Series]:
    """hub code -> weekly series, asking only for the parent nodes the region map needs."""
    parents = [None] + sorted({r["via"] for r in regions if r["via"]})

    def one(code: str | None) -> dict[str, pd.Series]:
        data = _price_call(get, kind, code)
        dates = pd.DatetimeIndex(pd.to_datetime(data["날짜리스트"], format="%Y%m%d")).map(_monday)
        return {item["지역코드"]: _series(item["dataList"], dates) for item in data["데이터리스트"]}

    nodes: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(one, parents):
            nodes.update(part)
    return nodes


def _fetch_scope(get: Getter, key: str, code: str) -> pd.Series:
    endpoint, kind, field_name = SENTIMENT_ENDPOINTS[key]
    data = get(endpoint, {"월간주간구분코드": "02", "매매전세코드": kind, "법정동코드": code})
    rows = data.get("line", []) if isinstance(data, dict) else []
    if not rows:
        raise HubError(f"{endpoint}: {code} 심리지표가 비어 있습니다")
    series = pd.Series([r[field_name] for r in rows], index=pd.DatetimeIndex(pd.to_datetime([r["기준날짜"] for r in rows])).map(_monday), dtype=float)
    return series[~series.index.duplicated(keep="last")]


def load_hub_panel(get: Getter | None = None, spec: dict | None = None, workers: int = 10, min_weeks: int = MIN_WEEKS) -> KBPanel:
    spec = spec or json.loads(REGIONS.read_text(encoding="utf-8"))
    get = full_history(get or http_getter())
    regions = spec["regions"]
    codes = spec["sentiment_codes"]
    jobs = [(key, scope) for key in SENTIMENT_ENDPOINTS for scope in codes]
    # everything is asked for at once: one full-history price response takes over ten seconds
    with ThreadPoolExecutor(max_workers=len(PRICE_KINDS)) as outer, ThreadPoolExecutor(max_workers=workers) as pool:
        price_jobs = {name: outer.submit(_fetch_kind, get, kind, regions, workers) for name, kind in PRICE_KINDS.items()}
        fetched = dict(zip(jobs, pool.map(lambda job: _fetch_scope(get, job[0], codes[job[1]]), jobs)))
    frames, observed = {}, {}
    for name in PRICE_KINDS:
        nodes = price_jobs[name].result()
        missing = [r["key"] for r in regions if r["code"] not in nodes]
        if missing:
            raise HubError(f"허브에 없는 지역 {len(missing)}개({', '.join(missing[:5])}). 행정구역 개편이면 지역 매핑을 다시 만들어야 합니다.")
        columns = {r["key"]: nodes[r["code"]] for r in regions}
        values = pd.DataFrame(columns).dropna(how="all")
        if len(values) < min_weeks:
            raise HubError(f"허브의 주간 자료가 {len(values)}주뿐입니다")
        if name == "sale":
            start, end = values.index.min(), values.index.max()
        raw = _weekly(columns, start, end)
        observed[name] = raw.notna()
        frames[name] = _fill_short_gaps(raw)
    latest = observed["sale"].iloc[-1].mean()
    if latest < MIN_COVERAGE:
        raise HubError(f"마지막 주({end.date()}) 자료가 있는 지역이 {latest:.0%}뿐입니다")

    sentiment = {}
    for key in SENTIMENT_ENDPOINTS:
        columns = {scope: fetched[(key, scope)] for scope in codes}
        frame = _weekly(columns, min(s.index.min() for s in columns.values()), max(s.index.max() for s in columns.values()))
        for scope, base in spec["sentiment_proxy"].items():
            frame[scope] = frame[base]
        sentiment[key] = _fill_short_gaps(frame)

    hierarchy = pd.DataFrame(regions)[["name", "level", "province", "parent", "key", "sentiment_scope"]].set_index("key", drop=False)
    digest = hashlib.sha256()
    for name in ("sale", "jeonse"):
        digest.update(pd.util.hash_pandas_object(frames[name]).to_numpy().tobytes())
    for frame in sentiment.values():
        digest.update(pd.util.hash_pandas_object(frame).to_numpy().tobytes())
    proxies = sorted(spec["sentiment_proxy"])
    warnings = (f"KB 데이터허브 자료({start.date()} ~ {end.date()})입니다. 허브에 없는 심리지표 범위({', '.join(proxies)})는 서울 또는 전국 값을 대신 씁니다.",) if proxies else ()
    return KBPanel(frames["sale"], frames["jeonse"], sentiment, hierarchy, f"hub-{digest.hexdigest()}", warnings, observed)
