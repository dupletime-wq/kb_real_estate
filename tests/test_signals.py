import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kbforecast import signals as sg
from tests.synthetic import make_panel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def kb():
    return make_panel(weeks=700, extra_cities=10)


def _cut(kb, t):
    return dataclasses.replace(kb, sale=kb.sale.loc[:t], jeonse=kb.jeonse.loc[:t], sentiment={k: v.loc[:t] for k, v in kb.sentiment.items()},
                               observed=None if kb.observed is None else {k: v.loc[:t] for k, v in kb.observed.items()})


def _path(kb, region, changes):
    """Flat index for `region`, then the given weekly log changes at the end."""
    sale = kb.sale.copy()
    logp = np.zeros(len(sale))
    logp[-len(changes):] = np.cumsum(changes)
    sale[region] = 100 * np.exp(logp)
    return dataclasses.replace(kb, sale=sale)


def test_a_sell_keeps_holding_off_until_a_buy():
    sell = np.array([[False], [True], [False], [False], [True]])
    buy = np.array([[False], [False], [False], [True], [True]])
    assert sg.states_from(sell, buy)[:, 0].tolist() == [True, False, False, True, False]  # starts holding, sell wins the tie


def test_price_rule_thresholds_and_hysteresis(kb):
    region = "수원시"
    fall = _path(kb, region, [-0.003] * 4)  # -1.2% over 4 weeks
    assert not sg.price_states(fall, [region]).iloc[-1, 0]
    shallow = _path(kb, region, [-0.002] * 4)  # -0.8% is not a sell
    assert sg.price_states(shallow, [region]).iloc[-1, 0]
    flat_after = _path(kb, region, [-0.003] * 4 + [0.0] * 8)  # nothing new: stays out
    assert not sg.price_states(flat_after, [region]).iloc[-1, 0]
    back = _path(kb, region, [-0.003] * 4 + [0.002] * 4)  # +0.8% over 4 weeks buys again
    assert sg.price_states(back, [region]).iloc[-1, 0]


def test_signals_use_only_data_up_to_the_week(kb):
    regions = ["수원시", "서울특별시"]
    full_model, full_price = sg.model_states(kb, regions), sg.price_states(kb, regions)
    t = kb.sale.index[560]
    assert sg.model_states(_cut(kb, t), regions).loc[t].tolist() == full_model.loc[t].tolist()
    assert sg.price_states(_cut(kb, t), regions).loc[t].tolist() == full_price.loc[t].tolist()
    p_full, p_cut = sg.probabilities(kb, regions), sg.probabilities(_cut(kb, t), regions)
    pd.testing.assert_frame_equal(p_cut, p_full.loc[:t])


def test_module_matches_the_research_rules(kb):
    spec = importlib.util.spec_from_file_location("research_rules", ROOT / "scripts" / "research_rules.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    d = rr.Data(dataclasses.replace(kb, observed={"sale": kb.sale.notna(), "jeonse": kb.jeonse.notna()}))
    p = rr.model_probabilities(d)["logit"]
    np.testing.assert_allclose(sg.probabilities(kb, d.cities).to_numpy(), p, atol=1e-9)
    rule = {"w": sg.PRICE_WEEKS, "a": sg.PRICE_SELL, "b": sg.PRICE_BUY, "index": "buyer", "s_sell": np.inf, "s_buy": -np.inf, "floor": -np.inf, "ceil": np.inf}
    sell, buy = zip(*(rr.signals(d, [rule], t) for t in range(len(d.dates))))
    np.testing.assert_array_equal(sg.price_states(kb, d.cities).to_numpy(), rr.positions(np.concatenate(sell), np.concatenate(buy)))


def test_current_reports_the_last_change():
    index = pd.date_range("2026-01-05", periods=5, freq="W-MON")
    states = pd.DataFrame({"a": [True, False, False, True, True], "b": [True] * 5}, index=index)
    out = sg.current(states)
    assert bool(out.at["a", "hold"]) and out.at["a", "since"] == index[3] and out.at["a", "weeks"] == 1
    assert out.at["b", "since"] is None or pd.isna(out.at["b", "since"])


def test_verdict_needs_both_rules():
    assert sg.verdict(pd.Series({"model_hold": True, "price_hold": True})) == "매수·보유"
    assert sg.verdict(pd.Series({"model_hold": False, "price_hold": False})) == "매도·관망"
    assert sg.verdict(pd.Series({"model_hold": True, "price_hold": False})) == "엇갈림"


def test_track_record_matches_the_validation_run():
    result = json.loads((ROOT / "validation_runs" / "timing_rule_20261221" / "results.json").read_text(encoding="utf-8"))
    for name, row in sg.TRACK.items():
        assert row["annual_pct"] == round(result["holdout"][name]["annual_pct"], 2)
        assert row["max_drawdown_pct"] == round(result["holdout"][name]["max_drawdown_pct"], 2)
    chosen = result["chosen"]
    assert (chosen["model"]["model"], chosen["model"]["lo"], chosen["model"]["hi"]) == ("logit", sg.MODEL_SELL, sg.MODEL_BUY)
    assert (chosen["price_only"]["w"], chosen["price_only"]["a"], chosen["price_only"]["b"]) == (sg.PRICE_WEEKS, sg.PRICE_SELL, sg.PRICE_BUY)


def test_signal_log_is_append_only_and_scores_only_known_outcomes(kb, tmp_path):
    early = _cut(kb, kb.sale.index[600])
    table = sg.signal_table(early, ["수원시", "성남시"])
    path, _ = sg.write_signal_log(table, early, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert sg.write_signal_log(table.iloc[:1], early, tmp_path)[0] is None and path.read_text(encoding="utf-8") == text
    assert sg.score_signal_log(tmp_path, early).empty  # nothing has happened yet
    scored = sg.score_signal_log(tmp_path, kb)
    assert scored["n"].sum() == 2 and scored["origins"].max() == 1


def test_the_forecast_modules_do_not_use_the_signals():
    for name in ("engine.py", "evaluation.py", "forecastlog.py"):
        assert "signals" not in (ROOT / "kbforecast" / name).read_text(encoding="utf-8").replace("sale_signals", "")
