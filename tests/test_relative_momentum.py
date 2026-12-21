"""relative-momentum: signal, closed-outcome regression per horizon, caps, fallbacks, no double correction, paired logging."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from kbforecast import relative_momentum as rm
from kbforecast import relative_price as rp
from kbforecast.forecastlog import load_log, write_log
from kbforecast.kb_panel import seoul_region_keys
from tests.test_relative_price import _fit, _panel

ROWS = range(150, 330, 2)


def _setup(weeks=480, rows=ROWS):
    kb = _panel(weeks=weeks)
    return kb, _fit(kb, rows, horizons=(52, 104))


def _expected(kb, fit, h, t_row):
    """Plain-loop version of the regression at origin row t_row."""
    x, seoul, t = rm.momentum_signal(kb), seoul_region_keys(kb.hierarchy), kb.sale.index[t_row]
    df, num, den, n = fit.predictions[h], 0.0, 0.0, 0
    for s in sorted(df.index.get_level_values("date").unique()):
        if s + pd.Timedelta(weeks=h) > t or not np.isfinite(x.loc[s]):
            continue
        sub = df.xs(s, level="date")
        sub = sub[sub.index.isin(seoul)]
        r = (sub["y"] - sub["pred"]).dropna()
        if r.empty:
            continue
        num, den, n = num + x.loc[s] * r.mean(), den + x.loc[s] ** 2, n + 1
    return n, num / den if den > 0 else None


def test_signal_is_the_unstandardised_104_week_difference_and_needs_observed_positive_prices():
    kb, _ = _setup()
    logp = np.log(kb.sale)
    i = 300
    want = (logp["서울특별시"].iloc[i] - logp["서울특별시"].iloc[i - 104]) - (logp["경기도"].iloc[i] - logp["경기도"].iloc[i - 104])
    assert rm.momentum_signal(kb).iloc[i] == pytest.approx(want) and rm.momentum_signal(kb).iloc[:104].isna().all()
    sale = kb.sale.copy()
    sale.loc[sale.index[i - 104], "경기도"] = 0.0
    assert np.isnan(rm.momentum_signal(dataclasses.replace(kb, sale=sale)).iloc[i])  # a zero price is not a price, nothing replaces it
    observed = {k: pd.DataFrame(True, index=kb.sale.index, columns=kb.sale.columns) for k in ("sale", "jeonse")}
    observed["sale"].loc[kb.sale.index[i], "서울특별시"] = False
    assert np.isnan(rm.momentum_signal(dataclasses.replace(kb, observed=observed)).iloc[i])


@pytest.mark.parametrize("h,weight,cap", [(52, 0.5, 0.01), (104, 1.0, 0.15)])
def test_each_horizon_learns_its_own_slope_from_closed_outcomes_and_is_clipped(h, weight, cap):
    kb, fit = _setup()
    new, diag = rm.apply_relative_momentum(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    checked = 0
    for t_row in (300, 316, 328):
        n, beta = _expected(kb, fit, h, t_row)
        t = kb.sale.index[t_row]
        shift = (new.predictions[h]["pred"] - fit.predictions[h]["pred"]).xs(t, level="date")
        if beta is None or n < 25:
            assert (shift == 0).all()
            continue
        want = np.clip(weight * beta * rm.momentum_signal(kb).loc[t], -cap, cap)
        assert shift[shift.index.isin(seoul)].to_numpy() == pytest.approx(want) and abs(want) <= cap
        assert diag[h]["table"].loc[t, "n_origins"] == n and diag[h]["table"].loc[t, "beta"] == pytest.approx(beta)
        checked += 1
    assert checked >= 1 and (new.predictions[h]["lo"] == fit.predictions[h]["lo"]).all()


def test_the_cap_binds_and_unknown_outcomes_stay_out():
    kb, fit = _setup()
    big = dataclasses.replace(fit, predictions={h: d.assign(y=d["y"] + 5.0 * np.sign(rm.momentum_signal(kb).reindex(d.index.get_level_values("date")).fillna(0.0).to_numpy())) for h, d in fit.predictions.items()})
    new, diag = rm.apply_relative_momentum(big, kb)
    assert (new.predictions[52]["rp_adjustment"].abs() <= 0.01 + 1e-12).all() and (new.predictions[104]["rp_adjustment"].abs() <= 0.15 + 1e-12).all()
    assert np.isclose(new.predictions[104]["rp_adjustment"].abs().max(), 0.15)  # reached the cap
    t = kb.sale.index[320]
    h = 104
    poisoned = fit.predictions[h].copy()
    poisoned.loc[poisoned.index.get_level_values("date") > t - pd.Timedelta(weeks=h), "y"] = 9.0
    same = lambda f: (f.predictions[h]["pred"] - fit.predictions[h]["pred"]).xs(t, level="date").loc["서울특별시"]  # noqa: E731
    assert same(rm.apply_relative_momentum(dataclasses.replace(fit, predictions={**fit.predictions, h: poisoned}), kb)[0]) == pytest.approx(same(new_for := rm.apply_relative_momentum(fit, kb)[0]))
    assert same(new_for) != 0


def test_fewer_than_25_origins_or_no_signal_keep_v8_and_only_seoul_52_104_change():
    kb, fit = _setup(rows=range(250, 330, 2))
    new, diag = rm.apply_relative_momentum(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    for h in (52, 104):
        table = diag[h]["table"]
        assert (table["status"].str.startswith("v8_fallback")).any()
        short = table[table["status"] == "v8_fallback:insufficient_origins"].index
        assert len(short) and (new.predictions[h].loc[new.predictions[h].index.get_level_values("date").isin(short), "rp_adjustment"] == 0).all()
        outside = ~new.predictions[h].index.get_level_values("region").isin(seoul)
        assert (new.predictions[h].loc[outside, "pred"] == fit.predictions[h].loc[outside, "pred"]).all()
    pd.testing.assert_frame_equal(new.predictions[13] if 13 in new.predictions else fit.predictions[52].iloc[:0], fit.predictions[13] if 13 in fit.predictions else fit.predictions[52].iloc[:0])


def test_out_of_range_signal_is_flagged_and_a_second_correction_is_refused():
    kb, fit = _setup()
    _, diag = rm.apply_relative_momentum(fit, kb)
    t = diag[104]["table"]
    ok = t[t["n_origins"] > 0]
    assert (ok["out_of_range"] == (ok["x"].abs() > ok["train_abs_max"])).all()
    corrected, _ = rp.apply_relative_price(fit, kb)
    with pytest.raises(ValueError, match="already corrected"):
        rm.apply_relative_momentum(corrected, kb)
    again, _ = rm.apply_relative_momentum(fit, kb)
    with pytest.raises(ValueError, match="already corrected"):
        rm.apply_relative_momentum(again, kb)


def test_baseline_and_candidate_are_logged_for_the_same_origin_and_not_twice(tmp_path):
    kb, fit = _setup(weeks=480)
    cand, _ = rm.apply_relative_momentum(fit, kb)
    names, hs = seoul_region_keys(kb.hierarchy), set(rm.HORIZONS)
    for rep in (1, 2):
        got = [write_log(f, kb, tmp_path, names, target="sale", variant=v, horizons=hs)[0] for v, f in (("v8-relative-momentum-base", fit), ("v8-relative-momentum", cand))]
        assert (got[0] is not None) == (rep == 1) and (got[1] is not None) == (rep == 1)
    log = load_log(tmp_path)
    base, new = (log[log.variant == v].set_index(["region", "horizon"]) for v in ("v8-relative-momentum-base", "v8-relative-momentum"))
    assert base.index.equals(new.index) and set(new.index.get_level_values("horizon")) == hs and set(new["adjust_status"]) <= {"applied"} | {s for s in new["adjust_status"] if s.startswith("v8_fallback")}
    assert ((new["pred"] - base["pred"]) - new["adjustment"]).abs().max() < 2e-6 and (new["lo"] == base["lo"]).all() and (new["hi"] == base["hi"]).all()
