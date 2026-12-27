"""Fetch KB monthly apartment sale / jeonse indices (from 1986) from the KB data hub's public JSON API into a local cache.

    python scripts/fetch_monthly.py OUTPUT.pkl

The raw statistics belong to KB and are not committed to the repository; only this script and the results derived from them are.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbforecast.hub import http_getter  # noqa: E402


def call(get, kind: str, code: str | None) -> dict:
    params = {"월간주간구분코드": "01", "매매전세코드": kind, "기간": "99"}
    if code:
        params["지역코드"] = code
    return get("weekMnthlyHuseTrnd/priceIndex", params)


def month_index(values) -> pd.DatetimeIndex:
    return pd.to_datetime([str(v)[:6] for v in values], format="%Y%m")


def fetch(kind: str) -> tuple[dict, dict]:
    """(code -> monthly series, code -> (name, parent code)) for the nation, provinces, cities and districts."""
    get = http_getter()
    series, names = {}, {}

    def add(data, parent):
        dates = month_index(data["날짜리스트"])
        new = []
        for item in data["데이터리스트"]:
            code = item["지역코드"]
            if code == parent or code in series:
                continue
            series[code] = pd.Series(pd.to_numeric(pd.Series(item["dataList"][: len(dates)]), errors="coerce").to_numpy(), index=dates[: len(item["dataList"])])
            names[code] = (item["지역명"], parent)
            new.append(code)
        return new

    provinces = [c for c in add(call(get, kind, None), None) if c.endswith("00000000") and c != "0000000000"]
    # one request per province returns its cities and districts, including the districts of cities
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda c: (c, call(get, kind, c)), provinces))
    for code, data in results:
        add(data, code)
    return series, names


def main() -> None:
    out = {}
    for label, kind in (("sale", "01"), ("jeonse", "02")):
        series, names = fetch(kind)
        out[label], out[label + "_names"] = pd.DataFrame(series).sort_index(), names
        print(label, out[label].shape, out[label].index.min().date(), "~", out[label].index.max().date())
    pd.to_pickle(out, sys.argv[1])


if __name__ == "__main__":
    main()
