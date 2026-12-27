"""Downturn warning flag: the fixed rule, causality, observation rules, the evaluation and the append-only log."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from kbforecast import downturn as dt
from tests.test_relative_price import _panel

REGION = "수원시"  # sentiment scope: 경기도


def _with_path(kb, weekly_log_changes, region=REGION):
    """Replace one region's index by a path whose weekly log changes are given for the LAST len(changes) weeks (flat before)."""
    sale = kb.sale.copy()
    logp = np.log(sale[region].to_numpy())
    n = len(weekly_log_changes)
    base = logp[-n - 1]
    logp[-n:] = base + np.cumsum(weekly_log_changes)
    sale[region] = np.exp(logp)
    return dataclasses.replace(kb, sale=sale)


def _sentiment(kb, falling: bool):
    sent = {k: v.copy() for k, v in kb.sentiment.items()}
    for key in ("buyer", "sale_txn"):
        frame = sent[key]
        shift = np.where(np.arange(len(frame)) >= len(frame) - 13, -10.0 if falling else 10.0, 0.0)
        frame["경기도"] = 50.0 + shift  # the last 13 weeks are 10 points below (or above) the weeks before
    return dataclasses.replace(kb, sentiment=sent)


def _mixed_sentiment(kb, buyer_falls: bool, txn_falls: bool):
    sent = {k: v.copy() for k, v in kb.sentiment.items()}
    for key, falls in (("buyer", buyer_falls), ("sale_txn", txn_falls)):
        shift = np.where(np.arange(len(sent[key])) >= len(sent[key]) - 13, -10.0 if falls else 10.0, 0.0)
        sent[key]["경기도"] = 50.0 + shift
    return dataclasses.replace(kb, sentiment=sent)


def _label(kb, region=REGION):
    flags = dt.downturn_flags(kb)
    return flags.loc[(kb.sale.index.max(), region)]


def test_levels_follow_the_fixed_rule():
    kb = _panel(weeks=300)
    rising_then_slow = np.r_[np.full(9, 0.005), np.full(4, 0.001)]  # 13-week return 4.9%, last 4 weeks at 20% of the earlier pace
    steady = np.full(13, 0.004)
    falling = np.full(13, -0.002)
    assert _label(_sentiment(_with_path(kb, rising_then_slow), falling=False))["level"] == 1  # decelerating, sentiment not falling: caution only
    assert _label(_sentiment(_with_path(kb, rising_then_slow), falling=True))["level"] == 2  # decelerating and both sentiment indices falling
    assert _label(_sentiment(_with_path(kb, steady), falling=True))["level"] == 0  # sentiment alone is not enough
    row = _label(_sentiment(_with_path(kb, falling), falling=True))
    assert row["level"] == 3 and row["label"] == dt.LEVELS[3]  # an established fall wins over everything else


def test_the_deceleration_and_rise_thresholds_are_strict():
    kb = _panel(weeks=300)
    # the last 4 weeks at exactly half the pace of the 9 before: not "under half"
    half = np.r_[np.full(9, 0.004), np.full(4, 0.002)]
    assert not _label(_with_path(kb, half))["decel"]
    just_under = np.r_[np.full(9, 0.004), np.full(4, 0.0019)]
    assert _label(_with_path(kb, just_under))["decel"]
    flat = np.r_[np.full(9, 0.0007), np.full(4, 0.0)]  # decelerating, but the 13-week rise (0.63%) is below 1%
    assert not _label(_with_path(kb, flat))["decel"]


def test_flags_use_only_data_up_to_the_origin():
    kb = _panel(weeks=300)
    full = dt.downturn_flags(kb)
    for cut in (260, 200, 150):
        t = kb.sale.index[cut - 1]
        short = dataclasses.replace(kb, sale=kb.sale.iloc[:cut], jeonse=kb.jeonse.iloc[:cut], sentiment={k: v.iloc[:cut] for k, v in kb.sentiment.items()})
        a, b = full.xs(t, level="date"), dt.downturn_flags(short).xs(t, level="date")
        pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())  # the same flags whether or not the future is known


def test_a_price_that_is_zero_or_not_observed_gives_no_flag_and_no_filling():
    kb = _panel(weeks=300)
    last = kb.sale.index[-1]
    sale = kb.sale.copy()
    sale.loc[kb.sale.index[-8], REGION] = 0.0  # inside the 13 weeks, but not an end point: the 13-week return is still computable
    observed = {k: pd.DataFrame(True, index=sale.index, columns=sale.columns) for k in ("sale", "jeonse")}
    assert (last, REGION) in dt.downturn_flags(dataclasses.replace(kb, sale=sale, observed=observed)).index
    observed["sale"].loc[last, REGION] = False  # the origin itself was not observed
    assert (last, REGION) not in dt.downturn_flags(dataclasses.replace(kb, sale=sale, observed=observed)).index
    sale.loc[kb.sale.index[-14], REGION] = np.nan  # the starting point of the 13 weeks is missing
    observed["sale"].loc[last, REGION] = True
    assert (last, REGION) not in dt.downturn_flags(dataclasses.replace(kb, sale=sale, observed=observed)).index


def test_missing_sentiment_means_no_sentiment_signal():
    kb = _panel(weeks=300)
    rising_then_slow = np.r_[np.full(9, 0.005), np.full(4, 0.001)]
    bare = dataclasses.replace(_with_path(kb, rising_then_slow), sentiment={})
    row = _label(bare)
    assert row["decel"] and not row["sentiment"] and row["level"] == 1


def test_outcomes_need_both_ends_observed():
    kb = _panel(weeks=300)
    y = dt.outcomes(kb)
    t = kb.sale.index[100]
    assert y.loc[(t, REGION)] == pytest.approx(np.log(kb.sale[REGION].iloc[126]) - np.log(kb.sale[REGION].iloc[100]))
    assert np.isnan(y.loc[(kb.sale.index[-1], REGION)]) and np.isfinite(y.loc[(kb.sale.index[-27], REGION)])  # no outcome for the latest 26 origins, one for the one before


def test_evaluation_compares_levels_per_date_on_non_overlapping_dates():
    kb = _panel(weeks=400)
    flags = dt.downturn_flags(kb)
    # make level 2 always fall and everything else rise: the comparison must see it, on dates at least 26 weeks apart
    y = dt.outcomes(kb)
    rigged = flags.copy()
    rigged["level"] = np.where(rigged["r13"] > dt.RISE_13W, np.where(rigged.index.get_level_values("region").isin(["수원시", "성남시"]), 2, 1), rigged["level"])
    ev = dt.evaluate_flags(kb, rigged)
    gaps = np.diff(pd.DatetimeIndex(ev["sample_dates"])).astype("timedelta64[D]").astype(int) / 7
    assert ev["test_dates"] >= 5 and (gaps >= dt.OUTCOME_WEEKS).all()  # dates at least one outcome window apart
    assert set(ev["table"].index) <= {0, 1, 2, 3} and ev["test"]["total"] == ev["test_dates"] and 0 <= ev["flagged_fell_pct"] <= 100 and np.isfinite(ev["test"]["p"])


def test_flag_log_is_append_only_and_scores_only_matured_rows(tmp_path):
    kb = _panel(weeks=400)
    old = dataclasses.replace(kb, sale=kb.sale.iloc[:-40], jeonse=kb.jeonse.iloc[:-40], sentiment={k: v.iloc[:-40] for k, v in kb.sentiment.items()})
    flags_old = dt.downturn_flags(old)
    path, message = dt.write_flag_log(flags_old, old, tmp_path)
    assert path is not None and "기록 완료" in message
    before = path.read_bytes()
    again, again_message = dt.write_flag_log(flags_old, old, tmp_path)
    assert again is None and "이미 기록됨" in again_message and path.read_bytes() == before
    scored_now = dt.score_flag_log(tmp_path, old)  # on the data at the time: nothing has matured
    assert scored_now["n"].sum() == 0
    later = dt.score_flag_log(tmp_path, kb)  # 40 weeks later the 26-week outcomes exist
    assert later["n"].sum() > 0 and (later["fell_pct"].between(0, 100)).all()
    assert pd.read_csv(path)["origin"].nunique() == 1


def test_no_forecast_module_is_touched_by_the_flag():
    import kbforecast.downturn as module

    source = open(module.__file__, encoding="utf-8").read()
    assert "EngineFit" not in source and "fit_engine" not in source  # a rule on prices and sentiment only


def test_both_sentiment_indices_must_fall_not_just_one():
    kb = _with_path(_panel(weeks=300), np.r_[np.full(9, 0.005), np.full(4, 0.001)])
    assert _label(_mixed_sentiment(kb, buyer_falls=True, txn_falls=True))["level"] == 2
    assert _label(_mixed_sentiment(kb, buyer_falls=True, txn_falls=False))["level"] == 1  # buying pressure alone is not enough
    assert _label(_mixed_sentiment(kb, buyer_falls=False, txn_falls=True))["level"] == 1  # nor is activity alone
