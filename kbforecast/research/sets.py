"""Region sets and sample periods used by every candidate evaluation (fixed in advance, shared by all studies)."""
from __future__ import annotations

import pandas as pd

from ..kb_panel import SEOUL_GROUPS, seoul_region_keys

PERIODS = {
    "2014-2019": ("2014-01-01", "2019-12-31"), "2020-2021": ("2020-01-01", "2021-12-31"), "2022-2023": ("2022-01-01", "2023-12-31"),
    "2024+": ("2024-01-01", "2100-01-01"), "2020+": ("2020-01-01", "2100-01-01"), "all": ("2014-01-01", "2100-01-01"),
}
PHASES = ("2014-2019", "2020-2021", "2022-2023", "2024+")  # the four regimes the adoption rules count
SELECTION_END = "2017-12-31"  # candidates are chosen on origins up to here (their labels close by the end of 2019 even at 104 weeks)
FREEZE_START = "2020-01-06"  # ... and evaluated unchanged from here


def region_sets(hierarchy: pd.DataFrame, columns: list[str]) -> dict[str, set[str]]:
    """{name: set of KB panel keys} for the evaluation tables."""
    h, cols = hierarchy, set(columns)
    seoul = seoul_region_keys(h) & cols
    city = {"서울특별시"} & cols
    groups = set(SEOUL_GROUPS) & cols
    gu = seoul - city - groups
    province = h["province"].fillna("")
    sub = lambda name: set(h.index[(province == name) & h["level"].isin(["gu", "city"])]) & cols  # noqa: E731
    metro = {"부산광역시", "대구광역시", "(구)광주광역시", "대전광역시", "울산광역시"}
    individual = set(h.index[h["level"] != "agg"]) & cols
    return {
        "서울시 단일 지수": city, "서울 25개 자치구": gu, "서울 28개 전체": seoul, "강남11개구": {k for k in gu if h.loc[k, "parent"] == "강남11개구"},
        "강북14개구": {k for k in gu if h.loc[k, "parent"] == "강북14개구"}, "경기도 지수": {"경기도"} & cols, "경기 하위 지역": sub("경기도"), "인천 지수": {"인천광역시"} & cols,
        "인천 하위 지역": sub("인천광역시"), "수도권 집계": {"수도권"} & cols, "지방 광역시(지수와 하위)": {k for k in individual if province[k] in metro or k in metro},
        "전국 전체": cols, "서울 제외 전체": cols - seoul, "집계 제외 개별 지역": individual, "서울 제외 개별 지역": individual - seoul,
    }


def period_mask(dates: pd.Series | pd.Index, name: str):
    a, b = PERIODS[name]
    d = pd.to_datetime(dates)
    return (d >= a) & (d <= b)
