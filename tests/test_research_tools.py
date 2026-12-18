import numpy as np
import pandas as pd

from kbforecast.research import stats
from kbforecast.research.evaluate import common_rows, evaluate, interval_table, significance
from kbforecast.research.sets import FREEZE_START, SELECTION_END, region_sets
from tests.synthetic import make_panel


def _frames(n_dates=160, n_regions=8, seed=0, gain=0.0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-01-06", periods=n_dates, freq="2W-MON")
    idx = pd.MultiIndex.from_product([dates, [f"r{i}" for i in range(n_regions)]], names=["date", "region"])
    y = pd.Series(rng.normal(0, 0.05, len(idx)), index=idx)
    base = pd.DataFrame({"y": y, "pred": y * 0.3 + rng.normal(0, 0.05, len(idx))})
    better = pd.DataFrame({"y": y, "pred": y * (0.3 + gain) + rng.normal(0, 0.05 * (1 - gain), len(idx))})
    for f in (base, better):
        f["lo"], f["hi"] = f["pred"] - 0.08, f["pred"] + 0.08
    return {"base": base, "better": better}, idx


def test_origin_level_dm_does_not_count_regions_as_independent():
    frames, idx = _frames(gain=0.0, seed=1)
    d = stats.date_differential(*stats.aligned_losses(frames["better"], frames["base"]))
    assert len(d) == len(idx.get_level_values("date").unique())  # one observation per origin, not per (origin, region)
    stat, p = stats.dm_test(d, horizon=52, eval_step=2)
    assert np.isfinite(stat) and 0 <= p <= 1
    assert np.isnan(stats.dm_test(d.iloc[:10], 52)[0])  # too few origins: no statistic


def test_a_genuinely_better_forecast_is_detected_and_a_noise_difference_is_not():
    frames, _ = _frames(n_dates=300, gain=0.6, seed=2)
    sig = significance(frames, "base", 26, set(frames["base"].index.get_level_values("region")), periods=("all",))
    r = sig.iloc[0]
    assert r["MAE_diff_pp"] < 0 and r["DM_p"] < 0.05 and r["ci95_high"] < 0
    noise, _ = _frames(n_dates=300, gain=0.0, seed=3)
    noise["better"]["pred"] = noise["base"]["pred"] + np.random.default_rng(9).normal(0, 1e-4, len(noise["base"]))
    s2 = significance(noise, "base", 26, set(noise["base"].index.get_level_values("region")), periods=("all",)).iloc[0]
    assert s2["ci95_low"] < 0 < s2["ci95_high"]


def test_holm_adjustment_and_non_overlapping_origins():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.5, "d": float("nan")})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["b"], 0.08) and np.isclose(adj["c"], 0.5) and np.isnan(adj["d"])
    d = pd.Series(np.arange(100, dtype=float))
    no = stats.non_overlapping(d, 52, 2)  # origins 26 steps apart
    assert 3 <= no["origins"] <= 4 and no["min"] < no["mean"] < no["max"]


def test_candidates_are_compared_on_identical_rows():
    frames, idx = _frames(seed=4)
    frames["better"].iloc[:50, frames["better"].columns.get_loc("pred")] = np.nan  # the candidate has no forecast for the first rows
    rows = common_rows(frames)
    assert len(rows) == len(idx) - 50
    table = evaluate(frames, "base", 26, {"all": set(idx.get_level_values("region"))})
    assert table.groupby("candidate")["n"].first().nunique() == 1  # the baseline is scored on exactly the same rows


def test_interval_table_reports_worst_phase_and_exceedances():
    frames, idx = _frames(n_dates=300, seed=5)
    t = interval_table(frames, {"all": set(idx.get_level_values("region"))}, 26)
    assert {"coverage", "width_pp", "median_width_pp", "score90_pp", "below", "above", "worst_phase_coverage"} <= set(t.columns)
    row = t[(t.candidate == "base") & (t.period == "all")].iloc[0]
    assert np.isclose(row["below"] + row["above"] + row["coverage"], 1.0)


def test_region_sets_cover_the_requested_groups_on_the_synthetic_panel():
    kb = make_panel(extra_cities=60)
    sets = region_sets(kb.hierarchy, list(kb.sale.columns))
    assert sets["서울시 단일 지수"] == {"서울특별시"} and sets["서울 28개 전체"] >= {"서울특별시", "강남구", "노원구"}
    assert sets["서울 25개 자치구"].isdisjoint({"서울특별시", "강남11개구", "강북14개구"}) and sets["서울 제외 전체"].isdisjoint(sets["서울 28개 전체"])
    assert sets["집계 제외 개별 지역"] <= sets["전국 전체"] and "전국" not in sets["집계 제외 개별 지역"]
    assert SELECTION_END < FREEZE_START


# ----------------------------------------------------------------------------- second-stage corrections
def _stage2_setup(n=200, h=13, seed=0, effect=-0.5):
    from kbforecast.research.second_stage import second_stage

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2012-01-02", periods=n, freq="W-MON")
    regions = ["서울특별시", "강남구", "노원구", "부산광역시"]
    idx = pd.MultiIndex.from_product([dates, regions], names=["date", "region"])
    signal = pd.DataFrame({"s": rng.normal(0, 1, n)}, index=dates)
    pos = {d: i for i, d in enumerate(dates)}
    # outcome at an origin depends on the signal at that origin: y = 0.02 * effect * s + noise (the base forecast ignores s)
    s_at = signal["s"].reindex(idx.get_level_values("date")).to_numpy()
    y = effect * 0.02 * s_at + rng.normal(0, 0.01, len(idx))
    base = pd.DataFrame({"y": y, "pred": 0.0, "lo": -0.05, "hi": 0.05}, index=idx)
    base.loc[base.index.get_level_values("date") >= dates[-h], "y"] = np.nan  # the latest labels are not yet realised
    return second_stage, base, signal, dates, h


def test_second_stage_learns_a_real_signal_and_only_from_closed_non_overlapping_labels():
    second_stage, base, signal, dates, h = _stage2_setup()
    out, coefs = second_stage(base, signal, h, dates, "서울특별시", {"서울특별시", "강남구", "노원구"}, lam=1.0)
    late = coefs.iloc[-40:]
    assert (late["s"] < 0).all() and late["s"].mean() == np.float64(late["s"].mean()) and -0.02 < late["s"].mean() < -0.005  # recovers the negative effect (about -0.01) with shrinkage
    assert (out.xs("부산광역시", level="region")["pred"] == 0).all()  # series outside the scope are untouched
    adj = out["stage2_adj"].unstack("region")
    np.testing.assert_allclose(adj["강남구"], adj["서울특별시"])  # the same correction for every series in scope: one macro observation, not three
    assert coefs["n_obs"].max() <= len(dates) // h + 1  # non-overlapping labels: at most one training row per `h` weeks
    assert (coefs["n_obs"].iloc[:5] == 0).all()  # no coefficient before there are 8 closed, spaced observations
    tampered = base.copy()
    tampered.loc[tampered.index.get_level_values("date") > dates[120], "y"] += 5.0  # change every label after origin 120
    out2, _ = second_stage(tampered, signal, h, dates, "서울특별시", {"서울특별시", "강남구", "노원구"}, lam=1.0)
    early = out.index.get_level_values("date") <= dates[120 + h - 1]  # labels of origins <= 120 close by 120 + h
    np.testing.assert_allclose(out2["stage2_adj"].to_numpy()[early & (out.index.get_level_values("date") <= dates[120])], out["stage2_adj"].to_numpy()[early & (out.index.get_level_values("date") <= dates[120])])


def test_second_stage_sign_projection_and_missing_signals():
    second_stage, base, signal, dates, h = _stage2_setup(effect=+0.5)  # the true effect is positive
    free, c_free = second_stage(base, signal, h, dates, "서울특별시", {"서울특별시"}, lam=1.0)
    constrained, c_con = second_stage(base, signal, h, dates, "서울특별시", {"서울특별시"}, lam=1.0, upper=[0.0])
    assert c_free["s"].iloc[-40:].mean() > 0 and (c_con["s"] <= 0).all() and (c_con["s"].iloc[-40:] == 0).all()  # a wrong-signed hypothesis is projected to zero, not forced
    assert (constrained["stage2_adj"] == 0).all()
    gap = signal.copy()
    gap.iloc[100:110] = np.nan
    out, coefs = second_stage(base, gap, h, dates, "서울특별시", {"서울특별시"}, lam=1.0)
    assert (out.xs("서울특별시", level="region")["stage2_adj"].iloc[100:110] == 0).all()  # no signal, no correction
