import dataclasses

import numpy as np
import pandas as pd
import pytest

from kbforecast import selection as sel
from tests.synthetic import make_panel


@pytest.fixture(scope="module")
def kb():
    return make_panel(weeks=600, extra_cities=6)


def _ramp(kb, changes: dict):
    """Set the last 26 weeks of some regions to a steady ramp with the given total change."""
    sale = kb.sale.copy()
    for region, total in changes.items():
        base = sale[region].iloc[-27]
        sale.loc[sale.index[-26:], region] = base * np.exp(np.linspace(total / 26, total, 26))
    return dataclasses.replace(kb, sale=sale)


def test_ranking_is_the_26_week_change_best_first(kb):
    ranked = sel.ranking(_ramp(kb, {"수원시": 0.5, "성남시": -0.5}))
    assert ranked.index[0] == "수원시" and ranked.index[-1] == "성남시"
    assert ranked.at["수원시", "rank"] == 1 and bool(ranked.at["수원시", "top"]) and not ranked.at["성남시", "top"]
    assert ranked.at["수원시", "sale_pct"] == pytest.approx(np.expm1(0.5) * 100)
    assert ranked["top"].sum() == round(len(ranked) * sel.TOP_SHARE) or ranked["top"].sum() == int(len(ranked) * sel.TOP_SHARE) + 1
    assert set(ranked["verdict"]) <= {"매수·보유", "매도·관망", "엇갈림"}


def test_a_region_without_a_price_26_weeks_ago_is_left_out(kb):
    sale = kb.sale.copy()
    sale.loc[sale.index[-27], "수원시"] = np.nan
    assert "수원시" not in sel.ranking(dataclasses.replace(kb, sale=sale)).index


def test_areas_follow_the_hierarchy(kb):
    assert sel.area(kb, "강남구") == "서울" and sel.area(kb, "수원시") == "수도권"
    hierarchy = kb.hierarchy.copy()
    hierarchy.loc["가00시", "parent"] = "부산광역시"  # outside the capital area (the synthetic cities otherwise hang under 경기도)
    assert sel.area(dataclasses.replace(kb, hierarchy=hierarchy), "가00시") == "지방"


def test_selection_log_is_append_only(kb, tmp_path):
    ranked = sel.ranking(kb)
    path, _ = sel.write_selection_log(ranked, kb, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert sel.write_selection_log(ranked.head(1), kb, tmp_path)[0] is None and path.read_text(encoding="utf-8") == text
    assert list(pd.read_csv(path)["region"]) == list(ranked.index)


def test_the_record_shown_in_the_app_exists():
    monthly = sel.record()["results"]["momentum"]["confirm city_gu 2009-2026"]
    assert monthly["excess_pct_per_year"] > 0 and monthly["ci24"][0] > 0 and sel.record()["chosen_k"]["momentum"] == 6
