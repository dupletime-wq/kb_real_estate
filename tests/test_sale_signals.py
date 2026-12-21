import numpy as np
import pandas as pd
import pytest

from kbforecast.engine import EngineFit
from kbforecast.kb_panel import KBPanel
from kbforecast.sale_signals import apply_diffusion, reversal_state


def panel(sale):
    return KBPanel(sale, sale, {}, pd.DataFrame(), "test", (), {"sale": sale.notna()})


def test_diffusion_maturity_pooling_and_scope():
    dates = pd.date_range("2014-01-06", periods=130, freq="W-MON")
    growth = np.exp(np.arange(len(dates)) * 0.001)
    kb = panel(pd.DataFrame({"경기도": 100, "강남구": growth, "서초구": growth,
                             "송파구": growth**2, "강동구": growth**2}, index=dates))
    idx = pd.MultiIndex.from_product([dates[52:], ["과천시", "하남시", "서울특별시"]], names=["date", "region"])
    df = pd.DataFrame({"pred": 0., "y": 0.052, "lo": -0.2, "hi": 0.2}, index=idx)
    df.loc[dates[77]:, "y"] = 100  # still unknown at week 128
    fit = EngineFit(np.log(kb.sale), (52,), [], {52: df}, {}, {}, kb.hierarchy, "test", dates[-1], False)
    out = apply_diffusion(fit, kb).predictions[52]
    assert out.at[(dates[127], "과천시"), "pred"] == 0
    # Slope = (1+2)/(1+4) after 25 distinct origins have matured.
    assert out.at[(dates[128], "과천시"), "pred"] == pytest.approx(.5 * .6 * .052)
    assert out.at[(dates[128], "하남시"), "pred"] == pytest.approx(.5 * .6 * .104)
    assert out.xs("서울특별시", level="region")["pred"].eq(0).all()
    assert df["pred"].eq(0).all()
    pd.testing.assert_frame_equal(out[["lo", "hi"]], df[["lo", "hi"]])
    kb.observed["sale"].at[dates[128], "강남구"] = False
    assert apply_diffusion(fit, kb).predictions[52].at[(dates[128], "과천시"), "pred"] == 0


@pytest.mark.parametrize("sign,direction", [(1, "하락"), (-1, "상승")])
def test_reversal_requires_observation_and_prior_trend(sign, direction):
    change = np.r_[np.zeros(18), .005, .0035]
    kb = panel(pd.DataFrame({"서울특별시": 100 * np.exp(sign * change)}))
    label, move = reversal_state(kb, "서울특별시")
    assert label == direction
    assert move == pytest.approx(.15)
    kb.sale.iloc[-2:, 0] = 100
    assert reversal_state(kb, "서울특별시") == ("", 0.)
    kb.observed["sale"].iloc[-1, 0] = False
    assert reversal_state(kb, "서울특별시") is None
