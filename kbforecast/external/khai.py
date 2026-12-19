"""K-HAI (주택구입부담지수), Korea Housing Finance Corporation (한국주택금융공사), regional quarterly series.

K-HAI is *not* the KB HAI that earlier experiments in the README rejected. K-HAI measures the burden of repaying a standard mortgage for the
median-income household buying a median-priced house in a region; **higher = a heavier burden**. KB's HAI (KB 주택구입력지수) is a different index
from a different publisher and reads the other way round (higher = more affordable). Do not mix them.

Source and terms: HOUSTAT (https://houstat.hf.go.kr), theme statistics "주택구입부담지수 (K-HAI)", stat table T186503126543136. The service terms
(제10조) allow free use of the data provided the author and source are stated ("한국주택금융공사, 주택금융통계시스템(HOUSTAT)"), so the small extracted series
is committed with that attribution. The documented route is the Open API (needs an issued authentication key); this module reads the same public
JSON the portal's own K-HAI page uses, at one request per run, and also accepts an official CSV / XLSX download or a user-supplied file. A
retrieval gives only the **latest vintage**: past values may have been revised, and the revisions cannot be recovered. The series is not a
real-time dataset.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from .availability import DEFAULT_LAG_DAYS, available_at, quarter_end

SOURCE = "한국주택금융공사, 주택금융통계시스템(HOUSTAT), 주택구입부담지수(K-HAI), 지역별 (통계표 T186503126543136)"
THEME_PAGE = "https://houstat.hf.go.kr/research/portal/theme/indexStatKHAIPage.do"
DATA_ENDPOINT = "https://houstat.hf.go.kr/research/portal/theme/themeStatPage.do"
STAT_ID = "T186503126543136"
REGION_CODES = {10001: "전국", 10002: "서울", 10003: "부산", 10004: "대구", 10005: "인천", 10006: "광주", 10007: "대전", 10008: "울산", 10009: "경기", 10010: "강원",
                10011: "충북", 10012: "충남", 10013: "전북", 10014: "전남", 10015: "경북", 10016: "경남", 10017: "제주", 10018: "세종"}
COLUMNS = ["series_id", "region", "observation_period", "observation_date", "published_at", "available_at", "available_at_basis", "value", "source", "retrieved_at", "vintage",
           "data_hash", "revision_status"]
REVISION_STATUS = "latest vintage only; earlier values may have been revised and real-time vintages are not available"
KB_PROVINCE_TO_KHAI = {
    "서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "(구)광주광역시": "광주", "대전광역시": "대전", "울산광역시": "울산",
    "세종특별자치시": "세종", "경기도": "경기", "강원특별자치도": "강원", "충청북도": "충북", "충청남도": "충남", "전북특별자치도": "전북", "(구)전라남도": "전남",
    "경상북도": "경북", "경상남도": "경남", "제주도": "제주",
}  # 전남광주통합특별시 (the 2026 merged province) has no K-HAI counterpart and stays unmapped


def kb_region_map(hierarchy: pd.DataFrame) -> dict[str, str | None]:
    """KB panel key -> K-HAI region name (the region's province); 전국 -> 전국; other aggregates and the merged 전남광주 -> None."""
    out: dict[str, str | None] = {}
    for key, row in hierarchy.iterrows():
        if key == "전국":
            out[key] = "전국"
        elif row["level"] == "agg":
            out[key] = None
        else:
            out[key] = KB_PROVINCE_TO_KHAI.get(row["province"])
    return out


def _quarter_label(wid: str) -> str:
    """HOUSTAT period id '202602' (year + quarter) -> '2026Q2'."""
    return f"{wid[:4]}Q{int(wid[4:6])}"


def _finish(rows: list[dict], retrieved_at: str, payload_hash: str, lag_days: int, release_evidence: pd.DataFrame | None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["observation_date"] = df["observation_period"].map(quarter_end)
    published = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if release_evidence is not None and len(release_evidence):
        ev = release_evidence.set_index("observation_period")["published_at"]
        published = pd.to_datetime(df["observation_period"].map(ev))
    df["published_at"] = published
    df["available_at"] = available_at(df["observation_date"], lag_days, df["published_at"]).to_numpy()
    df["available_at_basis"] = np.where(df["published_at"].notna(), "published_at (press-reported release date)", f"assumed: observation date + {lag_days} days")
    df["source"], df["retrieved_at"], df["vintage"], df["data_hash"], df["revision_status"] = SOURCE, retrieved_at, retrieved_at[:10], payload_hash, REVISION_STATUS
    return df.sort_values(["region", "observation_date"]).reset_index(drop=True)[COLUMNS]


def parse_portal_json(payload: dict, retrieved_at: str, lag_days: int = DEFAULT_LAG_DAYS, release_evidence: pd.DataFrame | None = None) -> pd.DataFrame:
    """The portal's `themeStatPage.do` response (CHART_DATA rows) -> the standard long frame; only the level series (원자료) is kept."""
    rows = []
    for r in payload["data"]["CHART_DATA"]:
        if r.get("DTADVS_CD") != "OD" or r.get("DTA_VAL") in (None, ""):
            continue
        rows.append({"series_id": "KHAI_REGIONAL_OD", "region": r["ITM_ITM_NM"], "observation_period": _quarter_label(str(r["WRTTIME_IDTFR_ID"])), "value": float(r["DTA_VAL"])})
    if not rows:
        raise ValueError("the response holds no K-HAI level rows")
    digest = hashlib.sha256(json.dumps(payload["data"]["CHART_DATA"], sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return _finish(rows, retrieved_at, digest, lag_days, release_evidence)


def fetch_portal(release_evidence: pd.DataFrame | None = None, lag_days: int = DEFAULT_LAG_DAYS, first_year: int = 2004, last_year: int | None = None,
                 retries: int = 4, sleep=time.sleep, timeout: int = 60) -> pd.DataFrame:
    """One request for every region and quarter. Retried with exponential backoff; raises RuntimeError after the last attempt."""
    import requests

    last_year = last_year or datetime.now(timezone.utc).year
    data = [("statblId", STAT_ID), ("dtadvsVal", "OD"), ("indexCall", "Y")] + [("chkItms", str(c)) for c in REGION_CODES] + [
        ("wrttimeType", "B"), ("wrttimeLastestVal", "1"), ("dtacycleCd", "QY"), ("wrttimeStartYear", str(first_year)), ("wrttimeEndYear", str(last_year)),
        ("wrttimeStartQt", "01"), ("wrttimeEndQt", "04"), ("wrttimeOrder", "A"), ("isSumavgYn", "true")]
    headers = {"User-Agent": "kb-real-estate-research/1.0 (low-volume, one request per run)", "Referer": THEME_PAGE, "X-Requested-With": "XMLHttpRequest"}
    error = ""
    for attempt in range(retries):
        try:
            session = requests.Session()
            session.headers.update(headers)
            session.get(THEME_PAGE, timeout=timeout)
            response = session.post(DATA_ENDPOINT, data=data, timeout=timeout)
            response.raise_for_status()
            return parse_portal_json(response.json(), datetime.now(timezone.utc).isoformat(timespec="seconds"), lag_days, release_evidence)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"[:200]
            if attempt < retries - 1:
                sleep(min(2.0 * 2**attempt, 30.0))
    raise RuntimeError(f"K-HAI download failed after {retries} attempts: {error}")


_PERIOD_PATTERNS = [(re.compile(r"^(\d{4})\s*[Qq]\s*([1-4])$"), lambda m: f"{m.group(1)}Q{m.group(2)}"), (re.compile(r"^(\d{4})\s*[./-]?\s*([1-4])\s*/\s*4$"), lambda m: f"{m.group(1)}Q{m.group(2)}"),
                    (re.compile(r"^(\d{4})0([1-4])$"), lambda m: f"{m.group(1)}Q{m.group(2)}"), (re.compile(r"^(\d{4})\s*[.\-년]\s*([1-4])\s*(?:분기|Q)?$"), lambda m: f"{m.group(1)}Q{m.group(2)}")]


def normalise_period(text: str) -> str:
    s = str(text).strip()
    for pattern, fn in _PERIOD_PATTERNS:
        m = pattern.match(s)
        if m:
            return fn(m)
    raise ValueError(f"unrecognised quarter label {text!r} (expected e.g. 2026Q2, 2026.2/4, 202602)")


def load_file(path: Path, lag_days: int = DEFAULT_LAG_DAYS, release_evidence: pd.DataFrame | None = None, retrieved_at: str | None = None) -> pd.DataFrame:
    """Adapter for an official CSV / XLSX download or a user-supplied file, in either shape:
    wide (first column = quarter, one column per region) or long (columns period / region / value). Region names must be the HOUSTAT ones."""
    path = Path(path)
    raw = path.read_bytes()
    frame = pd.read_excel(io.BytesIO(raw)) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    cols = [str(c).strip() for c in frame.columns]
    frame.columns = cols
    if {"region", "value"} <= set(cols) and any(c in cols for c in ("observation_period", "period", "분기")):
        pcol = next(c for c in ("observation_period", "period", "분기") if c in cols)
        long = frame.rename(columns={pcol: "period"})[["period", "region", "value"]]
    else:
        long = frame.rename(columns={cols[0]: "period"}).melt(id_vars="period", var_name="region", value_name="value")
    long = long.dropna(subset=["value"])
    long = long[long["region"].isin(REGION_CODES.values())]
    if long.empty:
        raise ValueError("no recognised K-HAI regions found in the file (expected names such as 서울, 전국, 경기)")
    rows = [{"series_id": "KHAI_REGIONAL_OD", "region": r.region, "observation_period": normalise_period(r.period), "value": float(r.value)} for r in long.itertuples()]
    return _finish(rows, retrieved_at or datetime.now(timezone.utc).isoformat(timespec="seconds"), hashlib.sha256(raw).hexdigest(), lag_days, release_evidence)


def validate(df: pd.DataFrame) -> list[str]:
    """Problems that make a K-HAI frame unusable: duplicates, impossible values, gaps inside a region's quarterly run."""
    problems = []
    if df.duplicated(["region", "observation_period"]).any():
        problems.append("duplicate (region, quarter) rows")
    if (df["value"] <= 0).any() or (df["value"] > 1000).any():
        problems.append("K-HAI values outside (0, 1000]")
    for region, part in df.groupby("region"):
        q = pd.PeriodIndex(part["observation_period"], freq="Q").sort_values()
        if len(q) > 1 and (q[1:] - q[:-1]).map(lambda d: d.n).max() > 1:
            problems.append(f"{region}: missing quarter(s) inside its history")
    unknown = set(df["region"]) - set(REGION_CODES.values())
    if unknown:
        problems.append(f"unknown regions {sorted(unknown)}")
    return problems


def wide_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Quarter x region matrix of levels, indexed by the observation period end date."""
    return df.pivot(index="observation_date", columns="region", values="value").sort_index()
