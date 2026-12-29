"""The indicator charts draw the rules' own lines and turns (synthetic data)."""
import numpy as np
import pandas as pd

from kbforecast import charts, indicator_signals
from tests.synthetic import make_panel


def test_triangles_mark_exactly_the_weeks_the_rule_changed_its_verdict():
    kb = make_panel(weeks=600)
    price, lines, states = charts.indicator_data(kb, "강남구")
    assert set(states) == set(indicator_signals.indicator_states(kb, ["강남구"]))
    np.testing.assert_allclose(price.to_numpy(), kb.sale["강남구"].to_numpy())
    fig = charts.trend_figure(price, lines, states, weeks=260)
    drawn = {}
    for trace in fig.data:
        if trace.name in ("매수 전환", "매도 전환") and trace.yaxis == "y":  # the price panel: moving-average cross
            drawn[trace.name] = list(pd.DatetimeIndex(trace.x))
    turned = states["sma_cross"].astype(int).diff().iloc[-260:]
    assert drawn["매수 전환"] == list(turned.index[turned == 1]) and drawn["매도 전환"] == list(turned.index[turned == -1])
    assert {"지수", "4주 이평", "26주 이평", "52주 이평", "MACD", "MACD 신호선"} <= {t.name for t in fig.data}
    jeonse = charts.indicator_data(kb.swap_target(), "강남구")[0]
    np.testing.assert_allclose(jeonse.to_numpy(), kb.jeonse["강남구"].to_numpy())


def test_timeline_has_one_row_per_rule_in_the_given_order():
    kb = make_panel(weeks=600)
    _, _, states = charts.indicator_data(kb, "강남구")
    order = sorted(states)
    fig = charts.timeline_figure(states, indicator_signals.LABELS, order, weeks=156)
    heat = fig.data[0]
    assert len(heat.y) == len(order) and len(heat.x) == 156 and set(np.unique(heat.z)) <= {0, 1}
    assert heat.y[0].startswith(indicator_signals.LABELS[order[0]])
