import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from kbforecast import indicator_signals as ind
from tests.synthetic import make_panel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def kb():
    return make_panel(weeks=600, extra_cities=4)


def _research():
    spec = importlib.util.spec_from_file_location("research_indicators", ROOT / "scripts" / "research_indicators.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_states_equal_the_validated_rules(kb):
    ri = _research()
    d = ri.rr.Data(dataclasses.replace(kb, observed={"sale": kb.sale.notna(), "jeonse": kb.jeonse.notna()}))
    grid = ri.families(d)
    chosen = json.loads(ind.RECORD.read_text(encoding="utf-8"))["chosen"]
    mine = ind.indicator_states(kb, d.cities)
    assert set(mine) == set(ind.LABELS)
    for name, states in mine.items():
        sell, buy = next((a, b) for params, a, b in grid[name] if params == chosen[name]["params"])
        np.testing.assert_array_equal(states.to_numpy(), ri.states(sell, buy), err_msg=name)


def test_states_use_only_data_up_to_the_week(kb):
    t = kb.sale.index[480]
    cut = dataclasses.replace(kb, sale=kb.sale.loc[:t], jeonse=kb.jeonse.loc[:t], sentiment={k: v.loc[:t] for k, v in kb.sentiment.items()})
    full, short = ind.indicator_states(kb, ["수원시", "서초구"]), ind.indicator_states(cut, ["수원시", "서초구"])
    for name in full:
        assert full[name].loc[:t].equals(short[name]), name


def test_region_table_shows_every_indicator_with_its_record(kb):
    table = ind.region_table(kb, "수원시")
    assert len(table) == len(ind.LABELS) and set(table["지금"]) <= {"매수·보유", "매도·관망"}
    assert table["검증 연수익(%)"].notna().all() and table["검증 연수익(%)"].is_monotonic_decreasing
    assert not any("과열" in label for label in table["지표"])
