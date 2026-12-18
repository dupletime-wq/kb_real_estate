"""K-HAI collection, availability and leak-free feature tests. They use synthetic quarterly data: no network and no files from data/."""
import json

import numpy as np
import pandas as pd
import pytest

from kbforecast.external import khai
from kbforecast.external.availability import DEFAULT_LAG_DAYS, asof_weekly, available_at, quarter_end, trailing_stat
from kbforecast.external.khai_features import QUARTERLY_FEATURES, availability_by_quarter, build_extra_features, khai_residual_features, quarterly_features, weekly_khai
from kbforecast.external.manifest import update_manifest, verify_manifest
from tests.synthetic import make_panel

REGIONS = ["전국", "서울", "경기", "인천", "부산"]


def _long(n_q=48, seed=0, published=None, start="2010Q1") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    periods = pd.period_range(start, periods=n_q, freq="Q")
    rows = []
    for region in REGIONS:
        level = 60 + np.cumsum(rng.normal(0, 3, n_q)) + (40 if region == "서울" else 0)
        for p, v in zip(periods, level):
            rows.append({"series_id": "KHAI_REGIONAL_OD", "region": region, "observation_period": f"{p.year}Q{p.quarter}", "value": float(v)})
    df = pd.DataFrame(rows)
    df["observation_date"] = df["observation_period"].map(quarter_end)
    df["published_at"] = pd.to_datetime(df["observation_period"].map(published or {}))
    df["available_at"] = available_at(df["observation_date"], DEFAULT_LAG_DAYS, df["published_at"]).to_numpy()
    return df


# ----------------------------------------------------------------------------- 1. availability dates and the as-of join
def test_a_quarter_is_not_available_on_its_period_end_and_a_known_release_date_overrides_the_assumption():
    assert quarter_end("2026Q2") == pd.Timestamp("2026-06-30")
    avail = available_at(pd.Series(pd.to_datetime(["2026-06-30", "2025-12-31"])), 120)
    assert list(avail) == [pd.Timestamp("2026-10-28"), pd.Timestamp("2026-04-30")]
    known = available_at(pd.Series(pd.to_datetime(["2026-06-30", "2025-12-31"])), 120, pd.Series(pd.to_datetime([None, "2026-04-06"])))
    assert list(known) == [pd.Timestamp("2026-10-28"), pd.Timestamp("2026-04-06")]  # only the quarter with a known release date moves to it


def test_weekly_values_switch_exactly_on_the_availability_date_and_never_earlier():
    long = _long(n_q=12)
    weeks = pd.date_range("2010-01-04", "2013-12-30", freq="W-MON")
    out = weekly_khai(long, weeks, ["khai_level"], lag_days=120)["서울"]["khai_level"]
    first_avail = availability_by_quarter(long, 120)
    assert out[weeks < first_avail.iloc[0]].isna().all()  # nothing known before the first release
    levels = long[long.region == "서울"].set_index("observation_date")["value"]
    for obs, avail in first_avail.items():
        on_or_after = weeks[weeks >= avail]
        if len(on_or_after) == 0:
            continue
        w = on_or_after[0]
        expected_obs = first_avail[first_avail <= w].index.max()  # the latest quarter that was out by that week
        assert out[w] == pytest.approx(levels[expected_obs])
        before = weeks[weeks < avail]
        if len(before):
            assert not np.isclose(out[before[-1]], levels[obs]) or levels[obs] == levels.get(first_avail[first_avail < avail].index.max(), np.nan)  # the week before it was out does not show it


def test_no_weekly_value_ever_comes_from_a_quarter_not_yet_available():
    long = _long(n_q=30)
    weeks = pd.date_range("2010-01-04", "2017-06-26", freq="W-MON")
    for lag in (90, 120, 150):
        out = weekly_khai(long, weeks, ["khai_level"], lag)["경기"]["khai_level"].dropna()
        av = availability_by_quarter(long, lag)
        levels = long[long.region == "경기"].set_index("observation_date")["value"]
        for week, value in out.items():
            visible = av[av <= week].index
            assert value in set(levels[visible].round(12)) or any(np.isclose(value, levels[visible]))  # a value of an available quarter
            newest = levels[visible.max()]
            assert np.isclose(value, newest)  # and it is the newest available one


def test_longer_assumed_lags_delay_every_value():
    long = _long(n_q=24)
    weeks = pd.date_range("2010-01-04", "2015-12-28", freq="W-MON")
    series = {lag: weekly_khai(long, weeks, ["khai_level"], lag)["서울"]["khai_level"] for lag in (90, 120, 150)}
    for lag_a, lag_b in ((90, 120), (120, 150)):
        first_a, first_b = series[lag_a].first_valid_index(), series[lag_b].first_valid_index()
        assert first_a < first_b  # the longer the assumed lag the later the first value


# ----------------------------------------------------------------------------- 2. truncation: removing later data never changes earlier features
def test_cutting_off_later_quarters_leaves_every_earlier_weekly_feature_unchanged():
    long = _long(n_q=48, seed=3)
    weeks = pd.date_range("2010-01-04", "2021-12-27", freq="W-MON")
    names = list(QUARTERLY_FEATURES)
    full = weekly_khai(long, weeks, names, 120)
    cutoff = pd.Timestamp("2018-03-05")
    visible_obs = availability_by_quarter(long, 120)
    keep = visible_obs[visible_obs <= cutoff].index  # drop every observation that was not yet available on the cutoff date
    cut = weekly_khai(long[long.observation_date.isin(keep)], weeks, names, 120)
    for region in REGIONS:
        a, b = full[region].loc[:cutoff], cut[region].loc[:cutoff]
        pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-12)  # ALL features, e.g. the 20-quarter z-score, identical up to the cutoff
    after = full["서울"].loc[cutoff + pd.Timedelta(weeks=1):, "khai_level"]
    assert (after.dropna() != cut["서울"].loc[after.index, "khai_level"].reindex(after.dropna().index)).any()  # after the cutoff the full data does know more (the check is not vacuous)


def test_trailing_statistics_use_only_current_and_earlier_quarters():
    long = _long(n_q=40, seed=4)
    levels = long.pivot(index="observation_date", columns="region", values="value").sort_index()
    base = quarterly_features(levels)
    tampered = levels.copy()
    tampered.iloc[30:] += 1000.0  # the future (quarters 30 onwards)
    other = quarterly_features(tampered)
    for name in QUARTERLY_FEATURES:
        pd.testing.assert_frame_equal(base[name].iloc[:30], other[name].iloc[:30], check_exact=False, atol=1e-9)
    z = base["khai_z20q"]["서울"]
    window = levels["서울"].iloc[:30].iloc[-20:]
    assert z.iloc[29] == pytest.approx((window.iloc[-1] - window.mean()) / window.std(ddof=1))
    assert base["khai_pct20q"]["서울"].iloc[29] == pytest.approx((window <= window.iloc[-1]).mean())
    assert base["khai_dd12q"]["서울"].iloc[29] == pytest.approx(levels["서울"].iloc[29] - levels["서울"].iloc[18:30].max())
    assert (base["khai_dd12q"]["서울"].dropna() <= 1e-12).all() and (base["khai_recovery12q"]["서울"].dropna() >= -1e-12).all()
    assert base["khai_gap_national"]["서울"].iloc[10] == pytest.approx(levels["서울"].iloc[10] - levels["전국"].iloc[10])
    assert trailing_stat(levels["서울"], 20, "mean").iloc[18:20].isna().iloc[0] and not np.isnan(trailing_stat(levels["서울"], 20, "mean").iloc[19])


def test_the_residual_feature_uses_only_coefficients_estimated_on_earlier_quarters():
    long = _long(n_q=48, seed=5)
    levels = long.pivot(index="observation_date", columns="region", values="value").sort_index()
    rng = np.random.default_rng(1)
    price = pd.DataFrame(rng.normal(0, 0.1, levels.shape).cumsum(axis=0), index=levels.index, columns=levels.columns)
    rate = pd.Series(rng.normal(3, 0.2, len(levels)), index=levels.index)
    base = khai_residual_features(long, price, rate, min_quarters=16)
    tampered_long = long.copy()
    cut_date = levels.index[36]
    tampered_long.loc[tampered_long.observation_date >= cut_date, "value"] += 50.0
    other = khai_residual_features(tampered_long, price, rate, min_quarters=16)
    pd.testing.assert_frame_equal(base.loc[: levels.index[35]], other.loc[: levels.index[35]])  # changing the future does not move earlier residuals
    assert base.iloc[:12].isna().all().all()  # not enough earlier quarters for the first coefficients
    assert base["서울"].notna().sum() > 10
    # the coefficients used at quarter t come from quarters before t only: raising that quarter's level by 10 raises its residual by exactly 10
    t = levels.index[30]
    bumped = long.copy()
    bumped.loc[(bumped.observation_date == t) & (bumped.region == "서울"), "value"] += 10.0
    shifted = khai_residual_features(bumped, price, rate, min_quarters=16)
    assert shifted.loc[t, "서울"] - base.loc[t, "서울"] == pytest.approx(10.0, abs=1e-9)


# ----------------------------------------------------------------------------- 3. vintages, collection and adapters
def test_a_second_vintage_of_the_same_quarter_is_refused_not_silently_merged():
    df = _long(n_q=8)
    revised = df.iloc[[3]].copy()
    revised["value"] += 5
    problems = khai.validate(pd.concat([df, revised], ignore_index=True))
    assert any("duplicate" in p for p in problems)
    assert khai.validate(df) == []
    gap = df[df.observation_period != "2010Q3"]
    assert any("missing quarter" in p for p in khai.validate(gap))
    assert any("outside" in p for p in khai.validate(df.assign(value=-1.0)))


def test_a_later_known_publication_date_delays_the_value_for_every_origin_before_it():
    long = _long(n_q=24, published={"2013Q4": "2014-09-30"})  # published far later than the assumed lag (2014-04-30)
    weeks = pd.date_range("2013-01-07", "2014-12-29", freq="W-MON")
    out = weekly_khai(long, weeks, ["khai_level"], 120)["서울"]["khai_level"]
    value_2013q4 = long[(long.region == "서울") & (long.observation_period == "2013Q4")]["value"].iloc[0]
    assert not np.isclose(out[pd.Timestamp("2014-09-29")], value_2013q4) and np.isclose(out[pd.Timestamp("2014-10-06")], value_2013q4)


def test_the_portal_response_is_parsed_into_the_standard_frame():
    payload = {"data": {"CHART_DATA": [
        {"DTADVS_CD": "OD", "ITM_ITM_NM": "서울", "WRTTIME_IDTFR_ID": "202602", "DTA_VAL": "185.3"},
        {"DTADVS_CD": "PR", "ITM_ITM_NM": "서울", "WRTTIME_IDTFR_ID": "202602", "DTA_VAL": "3.3"},
        {"DTADVS_CD": "OD", "ITM_ITM_NM": "서울", "WRTTIME_IDTFR_ID": "202601", "DTA_VAL": "179.3"},
        {"DTADVS_CD": "OD", "ITM_ITM_NM": "전국", "WRTTIME_IDTFR_ID": "202601", "DTA_VAL": "61.5"}]}}
    evidence = pd.DataFrame({"observation_period": ["2026Q1"], "published_at": pd.to_datetime(["2026-07-08"])})
    df = khai.parse_portal_json(payload, "2026-12-18T00:00:00+00:00", 120, evidence)
    assert list(df.columns) == khai.COLUMNS and len(df) == 3 and set(df.series_id) == {"KHAI_REGIONAL_OD"}  # the change-rate rows are not kept
    q1 = df[(df.region == "서울") & (df.observation_period == "2026Q1")].iloc[0]
    assert q1.available_at == pd.Timestamp("2026-07-08") and "published_at" in q1.available_at_basis
    q2 = df[(df.region == "서울") & (df.observation_period == "2026Q2")].iloc[0]
    assert q2.available_at == pd.Timestamp("2026-10-28") and "assumed" in q2.available_at_basis and q2.value == 185.3
    assert df.vintage.iloc[0] == "2026-12-18" and df.revision_status.iloc[0].startswith("latest vintage only")
    with pytest.raises(ValueError):
        khai.parse_portal_json({"data": {"CHART_DATA": []}}, "x")


def test_the_file_adapter_reads_wide_and_long_tables_and_several_quarter_notations(tmp_path):
    wide = pd.DataFrame({"기간": ["2026Q1", "2026.2/4", "202603"], "서울": [179.3, 185.3, 190.0], "전국": [61.5, 62.0, 62.5], "기타": [1, 2, 3]})
    path = tmp_path / "wide.csv"
    wide.to_csv(path, index=False, encoding="utf-8-sig")
    df = khai.load_file(path, retrieved_at="2026-12-18T00:00:00+00:00")
    assert sorted(df.observation_period.unique()) == ["2026Q1", "2026Q2", "2026Q3"] and set(df.region) == {"서울", "전국"}  # unknown columns are ignored
    long = pd.DataFrame({"period": ["2026Q1"], "region": ["경기"], "value": [80.0]})
    long.to_csv(tmp_path / "long.csv", index=False)
    assert khai.load_file(tmp_path / "long.csv").region.tolist() == ["경기"]
    with pytest.raises(ValueError):
        khai.normalise_period("last spring")
    pd.DataFrame({"기간": ["2026Q1"], "달": [1.0]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        khai.load_file(tmp_path / "bad.csv")


def test_download_failures_are_retried_with_backoff_then_reported(monkeypatch):
    import requests

    sleeps, calls = [], []

    class Boom:
        def __init__(self, *a, **k): ...
        def get(self, *a, **k):
            calls.append(1)
            raise requests.Timeout("timed out")
        headers = {}

    monkeypatch.setattr(requests, "Session", Boom)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        khai.fetch_portal(retries=3, sleep=sleeps.append)
    assert len(calls) == 3 and sleeps == [2.0, 4.0]


def test_the_manifest_detects_a_changed_data_file(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("a,b\n1,2\n", encoding="utf-8")
    update_manifest(tmp_path / "m.json", "x", {"source": "t"}, data)
    manifest = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    manifest["datasets"]["x"]["file"] = "d.csv"  # the manifest stores the path it was given; make it relative to the checked root
    (tmp_path / "m.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_manifest(tmp_path / "m.json", tmp_path) == []
    data.write_text("a,b\n1,3\n", encoding="utf-8")
    assert "does not match" in verify_manifest(tmp_path / "m.json", tmp_path)[0]


def test_kb_regions_get_the_k_hai_of_their_province_and_unmatched_regions_stay_empty():
    kb = make_panel(extra_cities=3)
    mapping = khai.kb_region_map(kb.hierarchy)
    assert mapping["서울특별시"] == "서울" and mapping["강남구"] == "서울" and mapping["수원시"] == "경기" and mapping["전국"] == "전국"
    long = _long(n_q=40)
    weeks = kb.sale.index
    extra = build_extra_features(kb, long, pd.MultiIndex.from_product([weeks, kb.sale.columns], names=["date", "region"]), ["khai_level", "khai_z20q"], 120, prefix="ext_")
    gangnam = extra.xs("강남구", level="region")["ext_khai_level"].dropna()
    seoul = extra.xs("서울특별시", level="region")["ext_khai_level"].dropna()
    assert len(gangnam) and np.allclose(gangnam, seoul.reindex(gangnam.index))  # a district carries its province's value
    assert "ext_khai_level" in extra and extra["ext_khai_level"].dtype == "float32"
