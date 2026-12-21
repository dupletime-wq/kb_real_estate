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


# ----------------------------------------------------------------------------- v2: 78-week candidate, 104-week interval, late-surge notice
def _setup3():
    kb = _panel(weeks=480)
    return kb, _fit(kb, ROWS, horizons=(52, 78, 104))


def test_the_78_week_candidate_is_the_mean_of_the_corrected_52_and_104_week_forecasts():
    kb, fit = _setup3()
    new, _ = rm.apply_relative_momentum_interval(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    a, b = new.predictions[78], fit.predictions[78]
    idx = a.index
    is_seoul = idx.get_level_values("region").isin(seoul)
    want = (new.predictions[52]["pred"].reindex(idx) + new.predictions[104]["pred"].reindex(idx)) / 2
    assert np.allclose(a.loc[is_seoul, "pred"], want[is_seoul])
    assert (a.loc[~is_seoul, "pred"] == b.loc[~is_seoul, "pred"]).all() and (a["lo"] == b["lo"]).all() and (a["hi"] == b["hi"]).all()  # no new interval at 78 weeks
    assert (a.loc[is_seoul, "rp_status"] == "applied").any() and a.loc[is_seoul, "rp_status"].str.startswith(("applied", "partial", "v8_fallback")).all()
    # the 52- and 104-week candidates themselves are those of the first version
    first, _ = rm.apply_relative_momentum(fit, kb)
    assert (new.predictions[52]["pred"] == first.predictions[52]["pred"]).all() and (new.predictions[104]["pred"] == first.predictions[104]["pred"]).all()
    assert (new.predictions[52]["lo"] == first.predictions[52]["lo"]).all()


def test_the_104_week_interval_is_08_of_the_base_half_widths_around_the_candidate():
    kb, fit = _setup3()
    new, _ = rm.apply_relative_momentum_interval(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    b, n = fit.predictions[104], new.predictions[104]
    is_seoul = n.index.get_level_values("region").isin(seoul)
    assert np.allclose(n.loc[is_seoul, "lo"], (n["pred"] + 0.8 * (b["lo"] - b["pred"]))[is_seoul])
    assert np.allclose(n.loc[is_seoul, "hi"], (n["pred"] + 0.8 * (b["hi"] - b["pred"]))[is_seoul])
    assert (n.loc[~is_seoul, ["lo", "hi"]] == b.loc[~is_seoul, ["lo", "hi"]]).all().all()
    # rows whose point correction fell back still get the narrower interval around the (unchanged) forecast
    fell_back = is_seoul & n["rp_status"].str.startswith("v8_fallback").to_numpy()
    assert fell_back.any() and np.allclose(n.loc[fell_back, "hi"] - n.loc[fell_back, "pred"], 0.8 * (b.loc[fell_back, "hi"] - b.loc[fell_back, "pred"]))
    # a missing forecast or interval cannot be recomputed: the v8 value stays
    broken = fit.predictions[104].copy()
    broken.iloc[0, broken.columns.get_loc("lo")] = np.nan
    again, _ = rm.apply_relative_momentum_interval(dataclasses.replace(fit, predictions={**fit.predictions, 104: broken}), kb)
    assert np.isnan(again.predictions[104]["lo"].iloc[0]) and np.isfinite(again.predictions[104]["hi"].iloc[0])


def test_the_candidate_path_is_log_linear_between_the_52_and_104_week_candidates():
    kb, fit = _setup3()
    new, _ = rm.apply_relative_momentum_interval(fit, kb)
    key = (fit.last_date, "서울특별시")
    path = rm.candidate_path(new, "서울특별시").set_index("week")
    start = fit.log_price.at[fit.last_date, "서울특별시"]
    p52, p104, p78 = (new.predictions[h].at[key, "pred"] for h in (52, 104, 78))
    assert path.index.min() == 52 and path.index.max() == 104 and len(path) == 53
    assert path.at[52, "level"] == pytest.approx(np.exp(start + p52)) and path.at[104, "level"] == pytest.approx(np.exp(start + p104))
    assert np.allclose(np.diff(np.log(path["level"]), 2), 0, atol=1e-12)  # a straight line in log levels
    if new.predictions[78].at[key, "rp_status"] == "applied":
        assert path.at[78, "level"] == pytest.approx(np.exp(start + p78))
    assert path["date"].iloc[0] == fit.last_date + pd.Timedelta(weeks=52)


@pytest.mark.parametrize("first,second,flag", [
    (0.0299, 0.1501, True), (-0.0299, 0.1501, True), (0.0, 0.30, True),  # just inside both limits
    (0.0301, 0.20, False), (-0.0301, 0.20, False),  # first year too large in absolute value
    (0.0, 0.1499, False), (0.10, 0.30, False),  # second year too small / first year large
])
def test_late_surge_notice_thresholds_and_returns(first, second, flag):
    p52 = np.log1p(first)
    p104 = p52 + np.log1p(second)
    s = rm.late_surge(p52, p104)
    assert s["flag"] is flag and s["first_year"] == pytest.approx(np.exp(p52) - 1) and s["second_year"] == pytest.approx(np.exp(p104 - p52) - 1)


def test_late_surge_needs_both_forecasts_and_never_changes_them():
    assert rm.late_surge(np.nan, 0.2) is None and rm.late_surge(0.0, np.nan) is None


def test_the_interval_variant_is_logged_apart_with_its_own_settings_hash(tmp_path):
    import json
    kb, fit = _setup3()
    seoul = seoul_region_keys(kb.hierarchy)
    first, _ = rm.apply_relative_momentum(fit, kb)
    second, _ = rm.apply_relative_momentum_interval(fit, kb)
    paths = {}
    for name, f, hs in (("v8-relative-momentum", first, {52, 104}), ("v8-relative-momentum-interval", second, {52, 78, 104})):
        paths[name], _ = write_log(f, kb, tmp_path, seoul, target="sale", variant=name, horizons=hs)
        assert paths[name] is not None
    hashes = [json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["model_config"]["hash"] for p in paths.values()]
    assert hashes[0] != hashes[1] and second.settings["relative_momentum"]["interval_104_scale"] == 0.8 and "interval_104_scale" not in first.settings["relative_momentum"]
    log = load_log(tmp_path)
    assert set(log[log.variant == "v8-relative-momentum-interval"]["horizon"]) == {52, 78, 104}
