"""Seoul relative-price candidate: signal statistics, which outcomes may enter the regression, fallbacks, scope, and logging / pairing."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from kbforecast import relative_price as rp
from kbforecast.engine import EngineFit
from kbforecast.forecastlog import compare_variants, load_log, score_log, write_log
from kbforecast.kb_panel import seoul_region_keys
from tests.synthetic import make_panel

W = 78


def _panel(weeks=700, **changes):
    kb = make_panel(weeks=weeks, extra_cities=2)
    sale = kb.sale.copy()
    for (col, rows), value in changes.get("set", {}).items():
        sale.loc[sale.index[rows], col] = value
    return dataclasses.replace(kb, sale=sale, observed=changes.get("observed"))


def _x(kb):
    return np.log(kb.sale["서울특별시"] / kb.sale["경기도"])


def _fit(kb, origin_rows, horizons=(78, 104), seed=0, noise=0.01):
    """A hand-built fit: every region at every origin row, y from the panel where it is known, pred = a noisy guess. No model is trained."""
    rng = np.random.default_rng(seed)
    logp = np.log(kb.sale)
    dates = kb.sale.index
    frames, bases = {}, {}
    for h in (52, *horizons):
        idx = pd.MultiIndex.from_product([dates[list(origin_rows)], list(kb.sale.columns)], names=["date", "region"])
        d = pd.DataFrame(index=idx)
        pos = np.asarray([dates.get_loc(t) for t in idx.get_level_values("date")])
        reg = idx.get_level_values("region")
        y = np.full(len(idx), np.nan)
        ok = pos + h < len(dates)
        y[ok] = logp.to_numpy()[pos[ok] + h, [kb.sale.columns.get_loc(r) for r in reg[ok]]] - logp.to_numpy()[pos[ok], [kb.sale.columns.get_loc(r) for r in reg[ok]]]
        d["y"] = y
        d["pred"] = rng.normal(0.02, noise, len(idx))
        d["pred_raw"] = d["pred"]
        d["lo"], d["hi"] = d["pred"] - 0.05, d["pred"] + 0.05
        frames[h] = d
        bases[h] = pd.DataFrame({"rw": 0.0, "drift26": 0.01}, index=idx)
    return EngineFit(np.log(kb.sale), (52, *horizons), ["f"], frames, bases, {}, kb.hierarchy, kb.fingerprint, dates[max(origin_rows)], False, {"target": "sale"}, {})


def _expected_adjustment(kb, fit, h, t_row, weight=0.5):
    """Independent re-computation with plain loops."""
    z = rp.relative_price_signal(kb)
    df = fit.predictions[h]
    seoul = seoul_region_keys(kb.hierarchy)
    dates = kb.sale.index
    t = dates[t_row]
    num = den = 0.0
    n = 0
    for s in sorted(df.index.get_level_values("date").unique()):
        if s + pd.Timedelta(weeks=h) > t:
            continue
        sub = df.xs(s, level="date")
        sub = sub[sub.index.isin(seoul)]
        res = (sub["y"] - sub["pred"]).dropna()
        if res.empty or not np.isfinite(z.loc[s]):
            continue
        num += z.loc[s] * res.mean()
        den += z.loc[s] ** 2
        n += 1
    return n, (weight * num / den * z.loc[t] if n >= 25 and den > 0 and np.isfinite(z.loc[t]) else None)


# ----------------------------------------------------------------------------- the signal
def test_the_current_week_is_not_part_of_its_own_standardisation():
    kb = _panel()
    i = 400
    x = _x(kb).to_numpy()
    prev = x[i - 260:i]
    expected = np.clip((x[i] - prev.mean()) / prev.std(ddof=1), -3, 3)
    z = rp.relative_price_signal(kb)
    assert z.iloc[i] == pytest.approx(expected)
    # an extreme value this week changes this week's z, but not what the statistics are made of: z follows the previous 260 weeks only
    bumped = _panel(set={("서울특별시", i): kb.sale["서울특별시"].iloc[i] * 1.5})
    zb = rp.relative_price_signal(bumped)
    xb = _x(bumped).to_numpy()
    assert zb.iloc[i] == pytest.approx(np.clip((xb[i] - prev.mean()) / prev.std(ddof=1), -3, 3))
    assert zb.iloc[i] == 3.0 and zb.iloc[i - 1] == pytest.approx(z.iloc[i - 1])  # clipped; earlier weeks untouched (no look-ahead)
    assert zb.iloc[i + 1] != pytest.approx(z.iloc[i + 1])  # the bumped week enters the next week's statistics


def test_the_signal_needs_156_valid_weeks_and_never_fills_or_replaces_values():
    nan_start = {("경기도", slice(0, 150)): np.nan}
    kb = _panel(set=nan_start)
    z = rp.relative_price_signal(kb)
    assert z.iloc[:150].isna().all() and z.iloc[150:306].isna().all()  # fewer than 156 valid weeks in the previous 260
    assert np.isfinite(z.iloc[306])  # exactly 156 (rows 150..305)
    # a zero index is missing: no x that week, and no substitute in the later statistics
    zero = _panel(set={("서울특별시", 400): 0.0})
    zz = rp.relative_price_signal(zero)
    assert np.isnan(zz.iloc[400])
    with np.errstate(divide="ignore"):
        x = _x(zero).to_numpy().copy()  # log(0) is -inf here; the module treats the zero as missing
    x[400] = np.nan
    prev = x[401 - 260:401]
    prev = prev[np.isfinite(prev)]
    assert len(prev) == 259 and zz.iloc[401] == pytest.approx(np.clip((x[401] - prev.mean()) / prev.std(ddof=1), -3, 3))
    # a value that was not actually observed does not count either
    base = _panel()
    observed = {"sale": pd.DataFrame(True, index=base.sale.index, columns=base.sale.columns), "jeonse": pd.DataFrame(True, index=base.sale.index, columns=base.sale.columns)}
    observed["sale"].loc[base.sale.index[400], "경기도"] = False
    assert np.isnan(rp.relative_price_signal(dataclasses.replace(base, observed=observed)).iloc[400])


def test_a_constant_relative_price_gives_no_signal():
    kb = _panel()
    sale = kb.sale.copy()
    sale["서울특별시"] = 100.0 * sale["경기도"] / sale["경기도"].iloc[0]  # x is a constant: standard deviation 0
    z = rp.relative_price_signal(dataclasses.replace(kb, sale=sale))
    assert z.iloc[300:].isna().all()


# ----------------------------------------------------------------------------- the regression
def test_the_adjustment_is_the_closed_regression_with_one_residual_per_origin():
    kb = _panel()
    fit = _fit(kb, range(100, 420, 2))
    new, diag = rp.apply_relative_price(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    for h in (78, 104):
        table = diag[h]["table"]
        for t_row in (250, 300, 360, 418):
            n, expected = _expected_adjustment(kb, fit, h, t_row)
            got = new.predictions[h].xs(kb.sale.index[t_row], level="date")
            shift = (got["pred"] - fit.predictions[h].xs(kb.sale.index[t_row], level="date")["pred"])
            if expected is None:
                assert (shift == 0).all() and table.loc[kb.sale.index[t_row], "status"].startswith(rp.FALLBACK)
            else:
                assert shift[shift.index.isin(seoul)].to_numpy() == pytest.approx(expected) and table.loc[kb.sale.index[t_row], "status"] == rp.APPLIED
                assert table.loc[kb.sale.index[t_row], "n_origins"] == n


def test_outcomes_that_are_not_yet_known_at_the_origin_are_left_out():
    kb = _panel()
    rows = list(range(100, 420, 2))
    fit = _fit(kb, rows)
    t_row, h = 330, 78
    base, _ = rp.apply_relative_price(fit, kb)
    t = kb.sale.index[t_row]

    def adj(f):
        return (f.predictions[h].xs(t, level="date")["pred"] - fit.predictions[h].xs(t, level="date")["pred"]).loc["서울특별시"]

    # origins after t - 78 weeks have a y in this fit (today's data) but it was not known at t: changing it must not matter
    poisoned = fit.predictions[h].copy()
    later = poisoned.index.get_level_values("date") > t - pd.Timedelta(weeks=h)
    poisoned.loc[later, "y"] = 5.0
    poisoned_fit = dataclasses.replace(fit, predictions={**fit.predictions, h: poisoned})
    assert adj(rp.apply_relative_price(poisoned_fit, kb)[0]) == pytest.approx(adj(base)) and adj(base) != 0
    # an origin that closed exactly at t (s + 78 weeks == t) does count
    s_closed = kb.sale.index[t_row - h]
    assert s_closed in poisoned.index.get_level_values("date")
    changed = fit.predictions[h].copy()
    mask = changed.index.get_level_values("date") == s_closed
    changed.loc[mask, "y"] = changed.loc[mask, "y"] + 0.2
    assert adj(rp.apply_relative_price(dataclasses.replace(fit, predictions={**fit.predictions, h: changed}), kb)[0]) != pytest.approx(adj(base))


def test_fewer_than_25_closed_origins_keep_the_v8_value():
    kb = _panel()
    fit = _fit(kb, range(160, 420, 2))  # signal valid from row ~157, so the closed set grows by one origin every 2 weeks from row 160 + 78
    new, diag = rp.apply_relative_price(fit, kb)
    table = diag[78]["table"]
    n = table["n_origins"]
    short = table[(n < 25)]
    assert len(short) > 0 and (short["status"] == f"{rp.FALLBACK}:insufficient_origins").all() or short["status"].str.startswith(rp.FALLBACK).all()
    for t in short.index:
        v8 = fit.predictions[78].xs(t, level="date")
        out = new.predictions[78].xs(t, level="date")
        assert (out["pred"] == v8["pred"]).all() and (out["rp_adjustment"] == 0).all()
    first_ok = table[table["status"] == rp.APPLIED].iloc[0]
    assert first_ok["n_origins"] == 25  # exactly at the threshold it applies


def test_a_missing_signal_or_a_zero_denominator_falls_back_with_a_reason(monkeypatch):
    kb = _panel()
    fit = _fit(kb, range(100, 420, 2))
    z = rp.relative_price_signal(kb).copy()
    z.iloc[380] = np.nan
    monkeypatch.setattr(rp, "relative_price_signal", lambda _kb: z)
    new, diag = rp.apply_relative_price(fit, kb)
    assert diag[78]["table"].loc[kb.sale.index[380], "status"] == f"{rp.FALLBACK}:no_signal"
    zeros = pd.Series(np.where(np.arange(len(kb.sale)) < 330, 0.0, 1.0), index=kb.sale.index)  # every closed origin has z == 0
    monkeypatch.setattr(rp, "relative_price_signal", lambda _kb: zeros)
    new, diag = rp.apply_relative_price(fit, kb)
    status = diag[78]["table"]["status"]
    assert status.loc[kb.sale.index[340]] == f"{rp.FALLBACK}:zero_denominator"
    assert (new.predictions[78].xs(kb.sale.index[340], level="date")["pred"] == fit.predictions[78].xs(kb.sale.index[340], level="date")["pred"]).all()


def test_only_seoul_series_at_78_and_104_weeks_change_and_the_intervals_stay():
    kb = _panel()
    fit = _fit(kb, range(100, 420, 2))
    new, _ = rp.apply_relative_price(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    pd.testing.assert_frame_equal(new.predictions[52], fit.predictions[52])  # another horizon: the very same frame content
    for h in (78, 104):
        a, b = fit.predictions[h], new.predictions[h]
        is_seoul = b.index.get_level_values("region").isin(seoul)
        pd.testing.assert_series_equal(a["lo"], b["lo"])
        pd.testing.assert_series_equal(a["hi"], b["hi"])
        pd.testing.assert_series_equal(a["y"], b["y"])
        assert (a.loc[~is_seoul, "pred"] == b.loc[~is_seoul, "pred"]).all() and (b.loc[~is_seoul, "rp_status"] == "").all()
        assert (b["pred"] != a["pred"])[is_seoul].any() and (b["pred"] != a["pred"])[~is_seoul].sum() == 0
        # one common amount per origin for the Seoul series
        shift = (b["pred"] - a["pred"])[is_seoul].groupby(level="date").agg(["min", "max"])
        assert np.allclose(shift["min"], shift["max"])
    assert new.settings["relative_price"]["min_origins"] == 25 and fit.settings.get("relative_price") is None  # the input fit is not modified


def test_the_models_own_value_stays_the_v8_forecast_when_the_engine_wrote_no_raw_column():
    kb = _panel()
    fit = _fit(kb, range(100, 420, 2))
    bare = dataclasses.replace(fit, predictions={h: d.drop(columns="pred_raw") for h, d in fit.predictions.items()})  # as at 78 and 104 weeks: no overlay, no drift
    new, _ = rp.apply_relative_price(bare, kb)
    for h in (78, 104):
        assert (new.predictions[h]["pred_raw"] == bare.predictions[h]["pred"]).all()
        assert (new.predictions[h]["pred"] != bare.predictions[h]["pred"]).any()


# ----------------------------------------------------------------------------- logging and pairing
def test_both_variants_are_logged_for_the_same_origin_and_paired_one_to_one(tmp_path):
    kb = _panel(weeks=700)
    origin_row = 340
    fit = _fit(kb, range(100, origin_row + 1, 2))  # `last_date` = row 340: the live origin; its 78- and 104-week outcomes exist in the panel
    cand, diag = rp.apply_relative_price(fit, kb)
    seoul = seoul_region_keys(kb.hierarchy)
    csv_cur, _ = write_log(fit, kb, tmp_path, None, target="sale", variant="v8")
    csv_new, msg = write_log(cand, kb, tmp_path, seoul, target="sale", variant="v8-relative-price", horizons=set(rp.SPEC["horizons"]),
                             extra_metadata={"relative_price": rp.live_summary(diag)})
    assert csv_cur is not None and csv_new is not None and csv_cur != csv_new
    meta = json.loads(csv_new.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["relative_price"]["78"]["status"] == rp.APPLIED and meta["model_config"]["settings"]["relative_price"]["weight"] == 0.5
    assert json.loads(csv_cur.with_suffix(".json").read_text(encoding="utf-8"))["model_config"]["hash"] != meta["model_config"]["hash"]
    before = csv_new.read_bytes()
    again, again_msg = write_log(cand, kb, tmp_path, seoul, target="sale", variant="v8-relative-price", horizons=set(rp.SPEC["horizons"]))
    assert again is None and "이미 기록됨" in again_msg and csv_new.read_bytes() == before  # same input again: nothing is written or overwritten

    log = load_log(tmp_path)
    new_rows = log[log["variant"] == "v8-relative-price"]
    assert set(new_rows["horizon"]) == {78, 104} and set(new_rows["region"]) == seoul and (new_rows["adjust_status"] == rp.APPLIED).all()
    assert (log[log["variant"] == "v8"]["adjust_status"] == "").all() and (log[log["variant"] == "v8"]["adjustment"] == 0).all()
    scored = score_log(log, kb)
    paired = compare_variants(scored, kb, "v8", "v8-relative-price")
    assert set(paired["horizon"]) == {78, 104} and set(paired["set"]) == {"서울", "전체"}  # "전체" holds the same rows: the candidate has nothing but Seoul
    assert (paired["n"] == len(seoul)).all() and (paired["origins"] == 1).all()
    assert (paired["MAE_base"] != paired["MAE_new"]).all()
    assert (paired["coverage_base"] == paired["coverage_new"]).all() and (paired["score_base"].notna()).all()  # intervals are the same, so are their numbers


# ----------------------------------------------------------------------------- candidates with their own strength and a second signal
def _adj(fit_in, kb, signals, h=78, region="서울특별시"):
    new, diag = rp.apply_relative_price(fit_in, kb, signals=signals)
    return (new.predictions[h]["pred"] - fit_in.predictions[h]["pred"]).xs(region, level="region"), new, diag


def test_the_gangnam_signal_is_the_same_standardisation_of_log_gangnam_over_gangbuk():
    kb = _panel()
    z = rp.relative_price_signal(kb, *rp.GANGNAM_GANGBUK)
    x = np.log(kb.sale["강남11개구"] / kb.sale["강북14개구"]).to_numpy()
    i = 400
    prev = x[i - 260:i]
    assert z.iloc[i] == pytest.approx(np.clip((x[i] - prev.mean()) / prev.std(ddof=1), -3, 3))
    assert not np.allclose(z.dropna().to_numpy(), rp.relative_price_signal(kb).dropna().to_numpy()[: len(z.dropna())])  # a different signal


def test_a_stronger_weight_scales_the_same_correction_and_50_equals_the_original_candidate():
    kb = _panel()
    fit = _fit(kb, range(100, 420, 2))
    a50, _, _ = _adj(fit, kb, rp.CANDIDATES["relative-price-50"])
    a100, _, _ = _adj(fit, kb, rp.CANDIDATES["relative-price-100"])
    assert (a50 != 0).any() and np.allclose(a100.to_numpy(), 2 * a50.to_numpy())
    original, _ = rp.apply_relative_price(fit, kb)  # the single-signal 50% candidate of the first version
    assert np.array_equal(original.predictions[78]["pred"].to_numpy(), _adj(fit, kb, rp.CANDIDATES["relative-price-50"])[1].predictions[78]["pred"].to_numpy())


def test_two_signals_learn_independently_from_the_v8_residuals_and_add_up():
    kb = _panel()
    fit = _fit(kb, range(100, 420, 2))
    sg, gg = rp.CANDIDATES["relative-gangnam"]
    both, new, diag = _adj(fit, kb, rp.CANDIDATES["relative-gangnam"])
    only_sg, _, _ = _adj(fit, kb, (sg,))
    only_gg, _, _ = _adj(fit, kb, (gg,))
    assert (only_gg != 0).any() and np.allclose(both.to_numpy(), (only_sg + only_gg).to_numpy())  # the second signal never sees the first one's correction
    table = diag[78]["table"]
    assert np.allclose(table["adjustment"], table["s0_adjustment"] + table["s1_adjustment"])
    assert (new.predictions[78]["lo"] == fit.predictions[78]["lo"]).all()
    # residuals come from the v8 pred even for the second signal: a sequential fit on the already-corrected pred would give another beta
    once, _, _ = _adj(fit, kb, (sg,))
    corrected = dataclasses.replace(fit, predictions={**fit.predictions, 78: fit.predictions[78].assign(pred=fit.predictions[78]["pred"] + np.where(
        fit.predictions[78].index.get_level_values("region").isin(seoul_region_keys(kb.hierarchy)),
        pd.Series(once.to_numpy(), index=once.index.get_level_values("date")).reindex(fit.predictions[78].index.get_level_values("date")).to_numpy(), 0.0))})
    sequential, _, _ = _adj(corrected, kb, (gg,))
    assert not np.allclose(sequential.to_numpy(), only_gg.to_numpy())


def test_a_failing_second_signal_is_reported_as_partial_and_costs_only_its_own_part(monkeypatch):
    kb = _panel()
    fit = _fit(kb, range(100, 420, 2))
    real = rp.relative_price_signal
    t = kb.sale.index[380]

    def patched(_kb, numerator=None, denominator=None, **kw):
        z = real(_kb, numerator, denominator, **kw)
        if numerator == "강남11개구":
            z = z.copy()
            z.loc[t] = np.nan
        return z

    monkeypatch.setattr(rp, "relative_price_signal", patched)
    new, diag = rp.apply_relative_price(fit, kb, signals=rp.CANDIDATES["relative-gangnam"])
    row = diag[78]["table"].loc[t]
    assert row["status"] == f"{rp.PARTIAL}:no_signal" and row["s1_adjustment"] == 0 and row["adjustment"] == row["s0_adjustment"] != 0
    assert (new.predictions[78].xs(t, level="date")["rp_status"].loc[["서울특별시", "강남구"]] == f"{rp.PARTIAL}:no_signal").all()
    both_fail = diag[78]["table"]["status"].iloc[0]
    assert both_fail.startswith(rp.FALLBACK)  # early origins: neither signal can be computed


def test_each_candidate_is_its_own_logged_variant_with_its_own_settings_hash(tmp_path):
    kb = _panel()
    fit = _fit(kb, range(100, 341, 2))
    seoul = seoul_region_keys(kb.hierarchy)
    hashes = {}
    for name, signals in rp.CANDIDATES.items():
        cand, diag = rp.apply_relative_price(fit, kb, signals=signals)
        csv, _ = write_log(cand, kb, tmp_path, seoul, target="sale", variant=f"v8-{name}", horizons=set(rp.SPEC["horizons"]), extra_metadata={"relative_price": rp.live_summary(diag)})
        assert csv is not None
        hashes[name] = json.loads(csv.with_suffix(".json").read_text(encoding="utf-8"))["model_config"]["hash"]
    assert len(set(hashes.values())) == 3 and len(list(tmp_path.glob("*.csv"))) == 3
