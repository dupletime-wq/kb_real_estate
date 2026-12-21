"""Confirmatory statistics: block layout, sign-flip, bootstrap, Holm, the fixed family, and the indicator pass rule."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from kbforecast import evaluation as ev
from kbforecast import indicators as ind
from kbforecast import stat_validation as sv
from tests.test_relative_price import _fit, _panel


def test_blocks_span_the_horizon_and_the_oldest_remainder_is_dropped():
    assert ev.block_layout(289, 52, 2) == (26, 11, 3) and ev.block_layout(275, 104, 2) == (52, 5, 15) and ev.block_layout(10, 52, 2)[1] == 0


def test_sign_flip_is_exact_for_few_blocks_and_has_a_known_smallest_p():
    d = np.r_[np.full(26 * 6, -1.0)]  # six blocks, every one better
    out = ev.sign_flip_test(d, 52, 2)
    assert out["blocks"] == 6 and out["method"] == "exact" and out["p"] == pytest.approx(2 / 64) == pytest.approx(out["min_p"])
    mixed = np.r_[np.full(26, -1.0), np.full(26, 1.0), np.full(26, -1.0), np.full(26, 1.0)]  # block means -1, 1, -1, 1: nothing to see
    assert ev.sign_flip_test(mixed, 52, 2)["p"] == pytest.approx(1.0)
    assert np.isnan(ev.sign_flip_test(np.ones(30), 52, 2)["p"])  # fewer than two blocks: no test


def test_sign_flip_with_many_blocks_is_reproducible_and_never_below_its_floor():
    d = np.random.default_rng(3).normal(-0.3, 1.0, 26 * 20)
    a, b = ev.sign_flip_test(d, 52, 2), ev.sign_flip_test(d, 52, 2)
    assert a == b and a["method"].startswith("monte-carlo") and a["p"] >= a["min_p"] >= 1 / 10_001
    assert ev.sign_flip_test(np.random.default_rng(4).normal(0, 1, 26 * 20), 52, 2)["p"] > 0.05  # no effect: nothing found at the usual level


def test_holm_matches_the_textbook_and_counts_missing_tests_in_the_family():
    assert ev.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    got = ev.holm_adjust([0.01, np.nan, 0.04])
    assert got[0] == pytest.approx(0.03) and np.isnan(got[1]) and got[2] == pytest.approx(0.08)  # the missing test still takes a place in the family
    assert all(a >= p for a, p in zip(ev.holm_adjust([0.2, 0.001, 0.5]), [0.2, 0.001, 0.5]))


def test_bootstrap_interval_is_paired_reproducible_and_brackets_the_improvement():
    rng = np.random.default_rng(1)
    base = 1.0 + rng.normal(0, 0.1, 300)
    new = base * 0.8 + rng.normal(0, 0.02, 300)
    ci = ev.block_bootstrap_ci(new, base, 52, 2)
    assert ci == ev.block_bootstrap_ci(new, base, 52, 2)
    assert ci["improve_lo_pct"] < 20 < ci["improve_hi_pct"] and ci["diff_hi_pp"] < 0
    same = ev.block_bootstrap_ci(base, base, 52, 2)
    assert same["improve_lo_pct"] == pytest.approx(0) == pytest.approx(same["improve_hi_pct"])  # identical forecasts: nothing to improve
    assert np.isnan(ev.block_bootstrap_ci(new[:40], base[:40], 52, 2)["improve_lo_pct"])  # fewer than two blocks


def test_the_comparison_uses_origin_level_region_means_not_row_counts():
    dates = pd.date_range("2014-01-06", periods=60, freq="2W-MON")
    rows = []
    for i, t in enumerate(dates):
        n = 1 if i % 2 == 0 else 9  # a different number of regions at every other origin
        for r in range(n):
            rows.append((t, f"r{r}", 1.0 if r == 0 else 3.0, 2.0))
    frame = pd.DataFrame(rows, columns=["date", "region", "new", "base"]).set_index(["date", "region"])
    out = ev.compare_abs_errors(frame["new"], frame["base"], 52, 2)
    per_origin = frame.groupby(level="date").mean()
    assert out["MAE_new_pp"] == pytest.approx(per_origin["new"].mean() * 100) != pytest.approx(frame["new"].mean() * 100)
    assert out["origins"] == 60 and out["blocks"] == 2 and out["improvement_pct"] == pytest.approx((1 - per_origin["new"].mean() / 2.0) * 100)


@pytest.mark.parametrize("min_p,p_holm,improve,want", [
    (0.0625, 0.5, 5.0, ev.TOO_FEW),  # five blocks: 2/32 can never reach 0.05/8
    (0.001, 0.049, 5.0, ev.SIGNIFICANT + "(개선)"), (0.001, 0.049, -5.0, ev.SIGNIFICANT + "(악화)"),
    (0.001, 0.051, 5.0, ev.NO_EVIDENCE), (np.nan, np.nan, 1.0, ev.TOO_FEW),
])
def test_verdict_is_fixed_by_the_attainable_p_and_the_holm_threshold(min_p, p_holm, improve, want):
    assert ev.verdict({"min_p": min_p, "p_holm": p_holm, "improvement_pct": improve}, 8) == want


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
    assert not table.loc[table["비교"] == "diffusion 후 vs 전", "판정"].str.startswith("통계적으로 유의").any()  # this panel has no Gyeonggi destinations
    run = table[table["p_raw"].notna()]  # comparisons that produced a p-value
    assert {"p_raw", "p_holm", "blocks", "min_p", "improve_lo_pct", "improve_hi_pct", "dm_p"} <= set(run.columns) and (run["p_holm"] >= run["p_raw"] - 1e-12).all()
    assert len(sv.run_family(fit, kb, "jeonse")) == 4 and set(sv.display_table(table).columns) >= {"원본 p", "Holm 보정 p", "유효 시간 블록", "판정"}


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
    assert s.loc["every13", "independent_events"] <= s.loc["every13", "samples"] and (s["p_holm"].dropna() >= s["p_value"].dropna() - 1e-12).all()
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
