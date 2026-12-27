from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kbforecast.timing import BUY, SELL, observed_prices, spaced_alerts, turning_alerts


def series(values):
    return pd.DataFrame({"서울": values}, index=pd.date_range("2020-01-06", periods=len(values), freq="W-MON"))


@pytest.mark.parametrize("side", [BUY, SELL])
def test_turn_requires_two_consecutive_moves_and_is_causal(side):
    raw = 100 + side * series([*range(13), 11, 10, 9, 10, 11])
    alerts = turning_alerts(raw)
    assert not alerts.iloc[:14].any().any()
    assert alerts.iloc[14, 0] == side
    assert not alerts.iloc[15:].any().any()
    pd.testing.assert_frame_equal(alerts.iloc[:15], turning_alerts(raw.iloc[:15]))


def test_no_turn_without_recent_extreme():
    raw = series([100, *range(1, 13), 11, 10])
    assert not turning_alerts(raw).any().any()


def test_signal_spacing_per_direction_and_region():
    a = np.zeros((14, 2), dtype=np.int8)
    a[[0, 12, 13], 0] = SELL
    a[4, 0] = BUY
    a[12, 1] = SELL
    expected = a.copy()
    expected[12, 0] = 0
    np.testing.assert_array_equal(spaced_alerts(a), expected)


def test_missing_or_zero_price_cannot_trigger():
    raw = series([*range(1, 14), 12, 11])
    observed = raw > 0
    observed.iloc[-1] = False
    kb = SimpleNamespace(sale=raw, observed={"sale": observed})
    assert not turning_alerts(observed_prices(kb, ["서울"])).any().any()
    raw.iloc[-1] = 0
    kb.observed = None
    assert not turning_alerts(observed_prices(kb, ["서울"])).any().any()


def test_missing_calendar_week_is_not_compressed():
    raw = series(range(16))
    with pytest.raises(ValueError):
        turning_alerts(raw.drop(raw.index[5]))
