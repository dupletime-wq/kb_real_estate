"""Confirmatory statistics: non-overlapping primary sample, sign-flip size under a null with overlapping outcomes, same-sample verdicts, effective
blocks, Holm, start-offset sensitivity, the fixed family, and the indicator pass rule."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from kbforecast import evaluation as ev
from kbforecast import indicators as ind
from kbforecast import stat_validation as sv
from tests.test_relative_price import _fit, _panel


def _legacy_sign_flip_p(d, horizon=52, eval_step=2, n_perm=10_000, seed=20261221):
    """The test as first written (reproduced here only to document its size): adjacent blocks of one horizon length treated as independent."""
    length = int(np.ceil(horizon / eval_step))
    k, skip = len(d) // length, len(d) - (len(d) // length) * length
    means = d[skip:].reshape(k, length).mean(axis=1)
    obs = abs(means.mean())
    signs = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(n_perm, k)) if k > 16 else ((np.arange(2**k)[:, None] >> np.arange(k)) & 1) * 2 - 1
    return float(np.mean(np.abs(signs @ means) / k >= obs - 1e-12))


def _dates(n, start="2014-01-06", step="2W-MON"):
    return pd.date_range(start, periods=n, freq=step)


def _null_differentials(rng, n=289, window=26):
    """Equal expected error, but each origin's outcome window shares `window - 1` origins with its neighbour: a moving sum of independent shocks."""
    return np.convolve(rng.normal(size=n + window - 1), np.ones(window), "valid") / np.sqrt(window)


# ----------------------------------------------------------------------------- size and sample
def test_the_primary_sample_has_non_overlapping_outcome_windows_counted_back_from_the_latest_origin():
    pos = ev.nonoverlapping_positions(_dates(289), 52)
    assert pos[-1] == 288 and (np.diff(pos) == 26).all() and len(pos) == 12
    assert len(ev.nonoverlapping_positions(_dates(275), 104)) == 6 and ev.nonoverlapping_positions(_dates(275), 104)[-1] == 274
    shifted = ev.nonoverlapping_positions(_dates(289), 52, offset=5)
    assert shifted[-1] == 283 and (np.diff(shifted) == 26).all()
    # two kept origins are one horizon apart: origin spacing * eval_step >= horizon weeks, so the outcome windows touch but do not overlap
    assert ev.origin_spacing(52, 2) * 2 >= 52 and ev.origin_spacing(104, 2) * 2 >= 104


def test_false_positive_rate_under_a_null_with_overlapping_outcomes():
    rng = np.random.default_rng(11)
    sets = [_null_differentials(rng) for _ in range(2000)]
    new = np.mean([ev.sign_flip_test(d[ev.nonoverlapping_positions(_dates(len(d)), 52)])["p"] < 0.05 for d in sets])
    old = np.mean([_legacy_sign_flip_p(d) < 0.05 for d in sets])
    assert new <= 0.065, f"size of the primary test {new:.3f}"  # nominal 5%; Monte Carlo error with 2000 repetitions is about 0.5 points
    assert old > 0.08, f"the old design was expected to over-reject, got {old:.3f}"  # about 10%: the reason it was replaced
    rng = np.random.default_rng(12)
    long = np.mean([ev.sign_flip_test(d[ev.nonoverlapping_positions(_dates(len(d)), 104)])["p"] < 0.05 for d in (_null_differentials(rng, 275, 52) for _ in range(1000))])
    assert long <= 0.065


def test_sign_flip_is_exact_with_a_known_smallest_p_and_ignores_zero_differentials():
    out = ev.sign_flip_test(np.full(6, -1.0))
    assert out["method"] == "exact" and out["p"] == pytest.approx(2 / 64) == pytest.approx(out["min_p"]) and out["total"] == out["effective"] == 6
    assert ev.sign_flip_test(np.array([-1.0, 1.0, -1.0, 1.0]))["p"] == pytest.approx(1.0)
    with_zeros = ev.sign_flip_test(np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0]))
    assert with_zeros["total"] == 9 and with_zeros["effective"] == 5 and with_zeros["min_p"] == pytest.approx(2 / 32) and with_zeros["p"] == pytest.approx(2 / 32)
    assert np.isnan(ev.sign_flip_test(np.array([1.0, 0.0, 0.0]))["p"])  # one non-zero value: nothing to flip against


def test_monte_carlo_sign_flip_is_reproducible_and_never_below_its_floor():
    d = np.random.default_rng(3).normal(-0.3, 1.0, 40)
    a, b = ev.sign_flip_test(d), ev.sign_flip_test(d)
    assert a == b and a["method"].startswith("monte-carlo") and a["p"] >= a["min_p"] >= 1 / 10_001


def _uneven_dates():
    """Weekly origins for 100 weeks, then every two weeks, with some origins missing: row counts say nothing about elapsed weeks here."""
    weekly = pd.date_range("2014-01-06", periods=100, freq="W-MON")
    biweekly = pd.date_range(weekly[-1] + pd.Timedelta(weeks=2), periods=100, freq="2W-MON")
    both = weekly.append(biweekly)
    return both[np.sort(np.random.default_rng(2).choice(len(both), 170, replace=False))]


def test_selection_follows_the_real_dates_even_when_origins_are_missing_or_unevenly_spaced():
    dates = _uneven_dates()
    for horizon in (52, 104):
        for offset in (0, 3, 11):
            pos = ev.nonoverlapping_positions(dates, horizon, offset)
            weeks = np.diff(dates[pos]).astype("timedelta64[D]").astype(int) / 7
            assert len(pos) > 2 and (weeks >= horizon).all(), f"{horizon}-week outcomes overlap: {weeks.min()} weeks apart"
            assert pos[-1] == len(dates) - 1 - offset
            for later, earlier in zip(pos[1:], pos[:-1]):  # greedy from the latest origin: no admissible origin between two kept ones is skipped
                assert not [j for j in range(earlier + 1, later) if dates[later] - dates[j] >= pd.Timedelta(weeks=horizon)]
    # the row-number rule used before (26 origins back) puts origins closer than 52 weeks apart on these dates: the bug this guards against
    rows = np.arange(len(dates) - 1, -1, -26)[::-1]
    assert (np.diff(dates[rows]).astype("timedelta64[D]").astype(int) / 7 < 52).any()


def test_exactly_one_horizon_apart_is_allowed_and_one_week_less_is_not():
    exact = pd.DatetimeIndex([pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=52 * k) for k in range(4)])
    assert list(ev.nonoverlapping_positions(exact, 52)) == [0, 1, 2, 3]  # 52 weeks apart: allowed
    short = pd.DatetimeIndex([pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=51 * k) for k in range(4)])
    assert list(ev.nonoverlapping_positions(short, 52)) == [1, 3]  # 51 weeks apart is an overlap: every second origin
    assert list(ev.nonoverlapping_positions(exact, 52, offset=1)) == [0, 1, 2] and len(ev.nonoverlapping_positions(exact, 52, offset=9)) == 0


def test_the_comparison_numbers_come_from_the_date_based_sample_when_origins_are_missing():
    dates = _uneven_dates()
    idx = pd.MultiIndex.from_arrays([dates, ["a"] * len(dates)], names=["date", "region"])
    base = pd.Series(1.0, index=idx)
    new = pd.Series(0.9, index=idx)
    pos = ev.nonoverlapping_positions(dates, 52)
    marker = new.copy()
    marker.iloc[pos] = 0.5  # the sampled origins are the ones that differ most
    out = ev.compare_abs_errors(marker, base, 52, 2)
    assert out["origins"] == len(pos) and out["MAE_new_pp"] == pytest.approx(50.0) and out["improvement_pct"] == pytest.approx(50.0) and out["origins_full"] == len(dates)
    full = ev.compare_abs_errors(new, base, 52, 2)
    assert out["improvement_pct"] != pytest.approx(full["improvement_pct"]) and out["p_offset_min"] <= out["p_raw"] <= out["p_offset_max"]  # the sensitivity runs use the same date rule


def test_the_start_sensitivity_runs_use_the_same_date_rule(monkeypatch):
    dates = _uneven_dates()
    idx = pd.MultiIndex.from_arrays([dates, ["a"] * len(dates)], names=["date", "region"])
    rng = np.random.default_rng(6)
    base = pd.Series(1.0 + rng.normal(0, 0.05, len(dates)), index=idx)
    new = base - 0.02 + pd.Series(rng.normal(0, 0.05, len(dates)), index=idx)
    seen = []
    real = ev.nonoverlapping_positions

    def spy(d, horizon, offset=0):
        out = real(d, horizon, offset)
        seen.append((offset, d[out], horizon))
        return out

    monkeypatch.setattr(ev, "nonoverlapping_positions", spy)
    result = ev.compare_abs_errors(new, base, 52, 2)
    assert [o for o, *_ in seen][0] == 0 and sorted(o for o, *_ in seen[1:]) == list(range(26)) and result["offsets"] >= 1  # the primary sample, then every start offset
    for offset, picked, horizon in seen:
        assert len(picked) < 2 or (np.diff(picked).astype("timedelta64[D]").astype(int) / 7 >= horizon).all(), f"offset {offset}: outcome windows overlap"


# ----------------------------------------------------------------------------- one sample for every number
def _origins(values_new, values_base, start="2014-01-06"):
    idx = pd.MultiIndex.from_arrays([pd.date_range(start, periods=len(values_new), freq="2W-MON"), ["a"] * len(values_new)], names=["date", "region"])
    return pd.Series(values_new, index=idx), pd.Series(values_base, index=idx)


def test_improvement_interval_p_and_direction_use_the_same_origins_even_when_the_full_sample_says_otherwise():
    n, pos = 289, ev.nonoverlapping_positions(_dates(289), 52)
    base = np.full(n, 1.0)
    new = np.full(n, 0.5)  # better at every origin outside the primary sample ...
    new[pos] = 1.5  # ... and worse at each of the 12 origins the test uses
    a, b = _origins(new, base)
    out = ev.compare_abs_errors(a, b, 52, 2)
    assert out["improvement_full_pct"] > 0 > out["improvement_pct"]  # the reference says better, the tested sample says worse
    assert out["origins"] == 12 and out["MAE_new_pp"] == pytest.approx(150.0) and out["MAE_base_pp"] == pytest.approx(100.0) and out["improvement_pct"] == pytest.approx(-50.0)
    assert out["improve_hi_pct"] < 0 and out["diff_lo_pp"] > 0  # the interval is of that same sample
    assert out["p_raw"] == pytest.approx(2 / 4096) and out["origins_full"] == 289
    assert ev.verdict({**out, "p_holm": out["p_raw"]}) == ev.SIGNIFICANT + "(악화)"  # the direction comes from the tested sample, not the full-sample MAE


def test_the_comparison_uses_origin_level_region_means_not_row_counts():
    dates = pd.date_range("2014-01-06", periods=60, freq="2W-MON")
    rows = [(t, f"r{r}", 1.0 if r == 0 else 3.0, 2.0) for i, t in enumerate(dates) for r in range(1 if i % 2 == 0 else 9)]
    frame = pd.DataFrame(rows, columns=["date", "region", "new", "base"]).set_index(["date", "region"])
    out = ev.compare_abs_errors(frame["new"], frame["base"], 52, 2)
    per_origin = frame.groupby(level="date").mean()
    assert out["MAE_new_full_pp"] == pytest.approx(per_origin["new"].mean() * 100) != pytest.approx(frame["new"].mean() * 100)


def test_bootstrap_interval_is_paired_reproducible_and_brackets_the_improvement():
    rng = np.random.default_rng(1)
    base = 1.0 + rng.normal(0, 0.1, 40)
    new = base * 0.8 + rng.normal(0, 0.02, 40)
    ci = ev.bootstrap_improvement_ci(new, base)
    assert ci == ev.bootstrap_improvement_ci(new, base) and ci["improve_lo_pct"] < 20 < ci["improve_hi_pct"] and ci["diff_hi_pp"] < 0
    same = ev.bootstrap_improvement_ci(base, base)
    assert same["improve_lo_pct"] == pytest.approx(0) == pytest.approx(same["improve_hi_pct"])
    assert np.isnan(ev.bootstrap_improvement_ci(new[:1], base[:1])["improve_lo_pct"])


# ----------------------------------------------------------------------------- Holm, effective blocks, the sample-size rule
def test_holm_matches_the_textbook_and_counts_missing_tests_in_the_family():
    assert ev.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    got = ev.holm_adjust([0.01, np.nan, 0.04])
    assert got[0] == pytest.approx(0.03) and np.isnan(got[1]) and got[2] == pytest.approx(0.08)


def test_holm_step_thresholds_are_reported_apart_from_the_sample_size_rule():
    th = ev.holm_thresholds([0.2, 0.001, np.nan, 0.03])
    assert th[1] == pytest.approx(0.05 / 4) and th[3] == pytest.approx(0.05 / 3) and th[0] == pytest.approx(0.05 / 2) and np.isnan(th[2])
    # a test that can reach 0.03 is not "too few": it is judged by its Holm p, here not significant
    assert ev.verdict({"min_p": 0.03, "p_holm": 0.4, "improvement_pct": 3.0}) == ev.NO_EVIDENCE
    assert ev.verdict({"min_p": 0.0625, "p_holm": 0.4, "improvement_pct": 3.0}) == ev.TOO_FEW  # cannot reach 0.05 at any Holm step
    assert ev.verdict({"min_p": 0.001, "p_holm": 0.049, "improvement_pct": 3.0}) == ev.SIGNIFICANT + "(개선)"
    assert ev.verdict({"min_p": 0.001, "p_holm": 0.049, "improvement_pct": -3.0}) == ev.SIGNIFICANT + "(악화)"
    assert ev.verdict({"min_p": np.nan, "p_holm": np.nan, "improvement_pct": 1.0}) == ev.TOO_FEW


def test_the_smallest_attainable_p_counts_only_non_zero_blocks():
    n, pos = 289, ev.nonoverlapping_positions(_dates(289), 52)
    base = np.full(n, 1.0)
    new = base.copy()
    new[pos[-5:]] = 0.5  # only five of the twelve sampled origins differ
    out = ev.compare_abs_errors(*_origins(new, base), 52, 2)
    assert out["blocks_total"] == 12 and out["blocks_effective"] == 5 and out["min_p"] == pytest.approx(2 / 32) and out["p_raw"] == pytest.approx(2 / 32)
    assert ev.verdict({**out, "p_holm": out["p_raw"]}) == ev.TOO_FEW  # twelve blocks on paper, but five that carry information


# ----------------------------------------------------------------------------- start-offset sensitivity
def test_every_start_offset_is_reported_and_the_primary_offset_is_fixed():
    rng = np.random.default_rng(8)
    base = 1.0 + rng.normal(0, 0.05, 289)
    new = base - 0.02 + rng.normal(0, 0.05, 289)
    out = ev.compare_abs_errors(*_origins(new, base), 52, 2)
    assert out["offsets"] == 26 and out["p_offset_min"] <= out["p_raw"] <= out["p_offset_max"] and 0 <= out["direction_agree_pct"] <= 100
    # the primary sample is the latest origin backwards; making another offset look better changes the sensitivity, never the primary result
    nudged = new.copy()
    nudged[ev.nonoverlapping_positions(_dates(289), 52, offset=7)] -= 0.5
    other = ev.compare_abs_errors(*_origins(nudged, base), 52, 2)
    assert other["origins"] == out["origins"] and other["p_raw"] == out["p_raw"] and other["improvement_pct"] == out["improvement_pct"]
    assert other["p_offset_min"] < out["p_offset_min"]


def test_the_family_is_fixed_and_unavailable_comparisons_stay_in_the_holm_count():
    assert [(n, h) for n, h, *_ in sv.family_for("sale")] == [("기본 모델 vs 무변화", 52), ("기본 모델 vs 무변화", 104), ("기본 모델 vs 과거 확정 평균수익률", 52),
                                                            ("기본 모델 vs 과거 확정 평균수익률", 104), ("서울 금리 보정 후 vs 전", 52), ("relative-momentum 후 vs 전", 52),
                                                            ("relative-momentum 후 vs 전", 104), ("diffusion 후 vs 전", 52)]
    assert len(sv.family_for("jeonse")) == 4
    kb = _panel(weeks=480)
    fit = _fit(kb, range(150, 420, 2), horizons=(52, 104))
    fit = dataclasses.replace(fit, baselines={h: b.assign(hist_mean=0.01) for h, b in fit.baselines.items()})
    table = sv.run_family(fit, kb, "sale")
    assert len(table) == 8 and (table.loc[table["비교"] == "서울 금리 보정 후 vs 전", "판정"] == "해당 없음").all()  # no overlay in this fit
    assert not table.loc[table["비교"] == "diffusion 후 vs 전", "판정"].str.startswith("통계적으로 유의").any()
    run = table[table["p_raw"].notna()]
    assert {"p_raw", "p_holm", "holm_threshold", "blocks_total", "blocks_effective", "min_p", "improve_lo_pct", "improve_hi_pct", "improvement_full_pct", "dm_p", "offsets"} <= set(run.columns)
    assert (run["p_holm"] >= run["p_raw"] - 1e-12).all() and (run["blocks_effective"] <= run["blocks_total"]).all()
    assert len(sv.run_family(fit, kb, "jeonse")) == 4 and set(sv.display_table(table).columns) >= {"원본 p", "Holm 보정 p", "Holm 단계 임계값", "유효 블록(차이≠0)", "전체 표본 개선율(%) · 참고", "판정"}


def test_forward_status_is_zero_without_a_log(tmp_path):
    assert sv.forward_status(tmp_path / "none", _panel(weeks=200)) == {"logged": 0, "matured": 0, "origins": 0}


# ----------------------------------------------------------------------------- indicators
def _series(weeks=520, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, weeks))), index=pd.date_range("2012-01-02", periods=weeks, freq="W-MON"))


def test_signals_are_thinned_so_that_forward_windows_do_not_overlap():
    valid = pd.Series([False, True, True, True, False, False, True, True, False, True] + [False] * 20 + [True] * 3)
    kept = ind._non_overlapping(valid, 4)
    assert list(kept) == [1, 6, 30] and (np.diff(kept) >= 4).all()  # 2 and 3 are too close to 1; 7 to 6; 9 is 3 after 6


def test_the_old_pass_rule_is_gone_one_primary_test_holm_and_withheld_judgement(monkeypatch):
    series = _series()
    sample = ind.compute_indicator_frame(series)
    n = len(sample)
    every13 = pd.Series(np.arange(n) % 13 == 0, index=sample.index)  # 40 independent signals
    few = pd.Series(np.isin(np.arange(n), [20, 60, 100, 140, 180]), index=sample.index)  # 5 signals: withheld
    rng = np.random.default_rng(5)
    noise = pd.Series(rng.random(n) < 0.05, index=sample.index)
    defs = [("T", "every13", "bullish", every13), ("T", "few", "bullish", few), ("T", "noise", "bullish", noise), ("T", "bear", "bearish", every13)]
    monkeypatch.setattr(ind, "_indicator_definitions", lambda frame: defs)
    r = ind.evaluate_indicators(series, 13)
    s = r.summary.set_index("signal")
    assert s.loc["few", "status"] == "판단 보류(표본 부족)" and np.isnan(s.loc["few", "p_value"]) and not s.loc["few", "passed"]
    assert s.loc["every13", "nonoverlapping_events"] <= s.loc["every13", "samples"] and (s["p_holm"].dropna() >= s["p_value"].dropna() - 1e-12).all()
    assert set(s["status"]) <= {"통계적으로 유의", "근거 부족", "판단 보류(표본 부족)"}
    assert r.passed_summary["indicator"].isin(["T"]).all() and set(r.passed_summary["status"]) <= {"통계적으로 유의"}
    # the up-trending series makes the bearish signal wrong, not "passed" by a lenient threshold or by the better of two p-values
    assert s.loc["bear", "status"] != "통계적으로 유의" and s.loc["bear", "p_value"] > 0.5
    assert {"series_start", "series_end", "eval_start", "eval_end", "forward_weeks", "weeks", "tests"} <= set(r.period) and r.period["tests"] == 4
    assert r.period["eval_end"] == series.index[-14] and r.period["forward_weeks"] == 13  # the last 13 weeks have no outcome yet


def test_a_signal_the_old_rule_would_have_passed_is_not_passed_now(monkeypatch):
    """p <= 0.25 with a 55% hit rate used to pass; with overlapping windows that p is meaningless. A weak, noisy signal must stay unproven."""
    series = _series(seed=2)
    sample = ind.compute_indicator_frame(series)
    rng = np.random.default_rng(9)
    weak = pd.Series(rng.random(len(sample)) < 0.3, index=sample.index)
    monkeypatch.setattr(ind, "_indicator_definitions", lambda frame: [("T", "weak", "bullish", weak)])
    r = ind.evaluate_indicators(series, 13)
    row = r.summary.iloc[0]
    assert row["passed"] == (row["p_holm"] < 0.05) and row["status"] in ("통계적으로 유의", "근거 부족")


def test_indicator_columns_say_non_overlapping_and_separate_zero_from_market_excess(monkeypatch):
    series = _series(seed=4)
    sample = ind.compute_indicator_frame(series)
    mask = pd.Series(np.arange(len(sample)) % 13 == 0, index=sample.index)
    monkeypatch.setattr(ind, "_indicator_definitions", lambda frame: [("T", "up", "bullish", mask), ("T", "down", "bearish", mask)])
    r = ind.evaluate_indicators(series, 13)
    assert "nonoverlapping_events" in r.summary and "independent_events" not in r.summary
    fwd = sample["value"].shift(-13) / sample["value"] - 1.0
    valid = mask & fwd.notna()
    up, down = r.summary.set_index("signal").loc["up"], r.summary.set_index("signal").loc["down"]
    assert up["excess_vs_market_pct"] == pytest.approx((fwd[valid].mean() - fwd.mean()) * 100)  # versus the average week, not versus zero
    assert down["excess_vs_market_pct"] == pytest.approx(-(fwd[valid].mean() - fwd.mean()) * 100)  # a bearish signal is credited for what falls short of the market
    assert abs(up["excess_vs_market_pct"]) < abs(up["mean_forward_return_pct"])  # an up-trending market: most of the "gain" after the signal is the market's own
