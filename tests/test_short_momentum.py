"""short-momentum: scope, formula, observation rules, intervals untouched, paired logging."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from kbforecast import short_momentum as sm
from kbforecast.forecastlog import load_log, write_log
from tests.test_relative_price import _fit, _panel


def _setup(weeks=120):
    kb = _panel(weeks=weeks)
    return kb, _fit(kb, range(60, weeks - 30, 2), horizons=(13, 26))


def test_scope_is_city_and_gu_series_outside_seoul():
    kb, _ = _setup()
    names = sm.scope(kb)
    assert {"수원시", "성남시"} <= names and not names & {"서울특별시", "강북구", "강남구", "노원구", "서초구", "전국", "경기도", "강북14개구"}
    assert set(kb.hierarchy.loc[list(names), "level"]) <= {"city", "gu"}


def test_formula_horizons_scope_and_intervals():
    kb, fit = _setup()
    out = sm.apply_short_momentum(fit, kb)
    logp = np.log(kb.sale)
    for h in (13, 26):
        a, b = fit.predictions[h], out.predictions[h]
        t = kb.sale.index[80]
        m = (logp.loc[t, "수원시"] - logp.iloc[kb.sale.index.get_loc(t) - 4]["수원시"]) * h / 4
        assert b.at[(t, "수원시"), "pred"] == pytest.approx(0.85 * a.at[(t, "수원시"), "pred"] + 0.15 * m)
        assert b.at[(t, "수원시"), "rp_status"] == sm.APPLIED and b.at[(t, "수원시"), "rp_adjustment"] == pytest.approx(b.at[(t, "수원시"), "pred"] - a.at[(t, "수원시"), "pred"])
        outside = ~b.index.get_level_values("region").isin(sm.scope(kb))
        assert (a.loc[outside, "pred"] == b.loc[outside, "pred"]).all() and (b.loc[outside, "rp_status"] == "").all()
        pd.testing.assert_series_equal(a["lo"], b["lo"])
        pd.testing.assert_series_equal(a["hi"], b["hi"])
    pd.testing.assert_frame_equal(out.predictions[52], fit.predictions[52])  # another horizon: untouched
    assert fit.predictions[13].get("rp_status") is None  # the input fit is not modified


def test_both_prices_must_be_observed_and_positive_otherwise_current_is_kept():
    kb, fit = _setup()
    t = kb.sale.index[80]
    sale = kb.sale.copy()
    sale.loc[kb.sale.index[76], "수원시"] = 0.0  # the price 4 weeks before t is not a price
    observed = {k: pd.DataFrame(True, index=sale.index, columns=sale.columns) for k in ("sale", "jeonse")}
    observed["sale"].loc[t, "성남시"] = False  # not actually observed at t
    out = sm.apply_short_momentum(fit, dataclasses.replace(kb, sale=sale, observed=observed))
    for region in ("수원시", "성남시"):
        row, base = out.predictions[13].loc[(t, region)], fit.predictions[13].loc[(t, region)]
        assert row["pred"] == base["pred"] and row["rp_status"] == sm.FALLBACK and row["rp_adjustment"] == 0


def test_baseline_and_candidate_are_logged_for_the_same_series_and_not_twice(tmp_path):
    kb, fit = _setup(weeks=160)
    cand = sm.apply_short_momentum(fit, kb)
    names, hs = sm.scope(kb), {13, 26}
    for rep in (1, 2):
        got = [write_log(f, kb, tmp_path, names, target="sale", variant=v, horizons=hs)[0] for v, f in (("v8-short-momentum-base", fit), ("v8-short-momentum", cand))]
        assert (got[0] is not None) == (rep == 1) and (got[1] is not None) == (rep == 1)
    log = load_log(tmp_path)
    base, new = (log[log.variant == v].set_index(["region", "horizon"]) for v in ("v8-short-momentum-base", "v8-short-momentum"))
    assert base.index.equals(new.index) and set(base.index.get_level_values("horizon")) == hs and set(base.index.get_level_values("region")) == names
    assert ((new["pred"] - base["pred"]) - new["adjustment"]).abs().max() < 2e-6 and (new["lo"] == base["lo"]).all() and set(new["adjust_status"]) == {sm.APPLIED}
