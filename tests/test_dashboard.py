"""Dashboard data preparation (`kbforecast.dashboard`) and the Streamlit views that use it.

The central guarantee: the forward-validation, data-status and research views read log and data files only. Opening them must never fit the
engine, and what they show must equal an independent computation from the same log.
"""
from __future__ import annotations

import json
import shutil
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kbforecast import dashboard as dash
from kbforecast.engine import ENGINE_VERSION, fit_engine
from kbforecast.forecastlog import official, summarize
from kbforecast.kb_panel import KBPanel
from kbforecast.weekly import run_weekly
from tests.synthetic import make_panel

KW = dict(anchors=(13, 52), first_origin="2013-01-07", refit_every=52, eval_step=4)
BEHIND = 14  # weeks the logged panel is behind the full one: the 4-, 8- and 13-week forecasts have matured, the 26- and 52-week ones have not


def _fit(model_kb, **kw):
    return fit_engine(model_kb, **{**KW, **kw})


def _cut(kb: KBPanel, weeks: int) -> KBPanel:
    return KBPanel(kb.sale.iloc[:-weeks], kb.jeonse.iloc[:-weeks], {k: v.iloc[:-weeks] for k, v in kb.sentiment.items()}, kb.hierarchy, "synthetic", ())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A full synthetic panel and a forward log written when the panel was `BEHIND` weeks shorter (real weekly-run code path)."""
    root = tmp_path_factory.mktemp("dashboard_world")
    full = make_panel(extra_cities=20)
    old = _cut(full, BEHIND)
    summary = run_weekly(workbook=None, panel=old, log_dir=root / "forecast_log", report_dir=root / "forward_reports" / "latest", fit_fn=_fit,
                         now=(old.sale.index.max() + timedelta(days=3)).to_pydatetime().replace(tzinfo=timezone.utc), use_hub=False,
                         candidate_names=["current", "off"], targets=("sale", "jeonse"))
    assert summary["status"] == "ok" and not summary["failed"]
    return {"root": root, "full": full, "old": old, "summary": summary}


@pytest.fixture()
def scored(world):
    return dash.load_scored([world["root"] / "forecast_log"], world["full"])


# ----------------------------------------------------------------------------- reading and scoring the log
def test_overview_counts_matured_pending_and_next_maturity(world, scored):
    ov = dash.overview(scored)
    log_n = len(scored)
    assert ov["origins"] == 1 and ov["forecasts"] == log_n
    assert ov["matured"] > 0 and ov["pending"] > 0 and ov["matured"] + ov["pending"] + ov["excluded"] == log_n
    assert ov["origins_matured"] == 1 and ov["sufficient"] is False  # one origin is never enough to compare models
    origin = world["old"].sale.index.max()
    horizons = sorted(int(h) for h in scored["horizon"].unique())
    assert 13 in horizons and 52 in horizons  # the synthetic engine's anchors
    # with the panel BEHIND = 14 weeks behind, every horizon up to 13 weeks has matured and the longer ones have not: the next maturity is the shortest of those
    assert pd.Timestamp(ov["next_maturity"]) == origin + pd.Timedelta(weeks=min(h for h in horizons if h > BEHIND))
    assert set(scored.loc[scored["invalid_reason"] == "immature", "horizon"]) == {h for h in horizons if h > BEHIND}


def test_the_next_maturity_is_the_earliest_of_several_pending_target_dates(scored):
    pending = scored[scored["invalid_reason"] == "immature"]
    sooner = pending.assign(horizon=26, target_date=pending["origin"] + pd.Timedelta(weeks=26))
    later = pending.assign(horizon=78, target_date=pending["origin"] + pd.Timedelta(weeks=78))
    ov = dash.overview(pd.concat([scored, later, sooner], ignore_index=True))
    assert pd.Timestamp(ov["next_maturity"]) == pending["origin"].iloc[0] + pd.Timedelta(weeks=26)


def test_overview_of_an_empty_log_is_all_zero():
    ov = dash.overview(pd.DataFrame())
    assert ov["origins"] == 0 and ov["matured"] == 0 and ov["pending"] == 0 and ov["next_maturity"] is None and dash.options(pd.DataFrame()) == {}


def test_options_list_only_what_the_log_contains_sale_first(scored):
    opts = dash.options(scored)
    assert list(opts) == ["sale", "jeonse"]
    assert opts["sale"]["variants"] == sorted([ENGINE_VERSION, f"{ENGINE_VERSION}-off"])
    assert opts["jeonse"]["horizons"] == sorted(int(h) for h in scored["horizon"].unique())


@pytest.mark.parametrize("target", ["sale", "jeonse"])
@pytest.mark.parametrize("scope", ["region", "seoul"])
def test_summary_equals_an_independent_computation_and_the_report_module(world, scored, target, scope):
    kb = world["full"]
    seoul = dash.seoul_keys(kb)
    assert "서울특별시" in seoul and "강북구" in seoul and "수원시" not in seoul
    horizon = 13
    table = dash.summary_by_variant(scored, target, horizon, "서울특별시", seoul, scope)
    assert set(table["variant"]) == {ENGINE_VERSION, f"{ENGINE_VERSION}-off"}
    done = official(scored)
    rows = done[(done["target"] == target) & (done["horizon"] == horizon)]
    rows = rows[rows["region"].isin(seoul)] if scope == "seoul" else rows[rows["region"] == "서울특별시"]
    for variant, g in rows.groupby("variant"):
        got = table.set_index("variant").loc[variant]
        err = (g["pred"] - g["y"]).to_numpy()
        assert got["n"] == len(g) and got["origins"] == 1
        assert got["MAE_pp"] == pytest.approx(np.abs(err).mean() * 100) and got["bias_pp"] == pytest.approx(err.mean() * 100)
        assert got["no_change_MAE_pp"] == pytest.approx(g["y"].abs().mean() * 100)
        assert got["interval_coverage"] == pytest.approx(((g["y"] >= g["lo"]) & (g["y"] <= g["hi"])).mean())
        assert got["improve_vs_no_change_pct"] == pytest.approx((1 - got["MAE_pp"] / got["no_change_MAE_pp"]) * 100)
        assert got["sample"].startswith("표본 부족")
    if scope == "seoul":  # the module that builds the weekly report must give the same Seoul MAE for the same rows
        ref = summarize(scored, kb)
        ref = ref[(ref["target"] == target) & (ref["horizon"] == horizon) & (ref["set"] == "서울")].set_index("variant")
        assert len(ref) == 2
        for variant in table["variant"]:
            assert table.set_index("variant").loc[variant, "MAE_pp"] == pytest.approx(ref.loc[variant, "MAE_pp"])


def test_the_default_horizon_is_one_that_has_matured(world, scored):
    assert dash.default_horizon(scored, "sale") == 13  # preferred and matured
    assert dash.default_horizon(scored, "sale", preferred=52) == 13  # 52 has not matured: fall back to the shortest matured horizon
    only_pending = scored[scored["invalid_reason"] == "immature"]
    assert dash.default_horizon(only_pending, "sale") == 52  # nothing matured: the shortest logged horizon


def test_a_horizon_that_has_not_matured_has_no_summary_and_no_cumulative_curve(world, scored):
    seoul = dash.seoul_keys(world["full"])
    assert dash.summary_by_variant(scored, "sale", 52, "서울특별시", seoul, "region").empty
    assert dash.cumulative_mae(scored, "sale", 52, "서울특별시", None, seoul, "region").empty


def test_cumulative_mae_is_the_running_mean_over_matured_origins_only(world, scored):
    seoul = dash.seoul_keys(world["full"])
    cum = dash.cumulative_mae(scored, "sale", 13, "서울특별시", None, seoul, "region")
    assert set(cum["origins"]) == {1}
    table = dash.summary_by_variant(scored, "sale", 13, "서울특별시", seoul, "region").set_index("variant")
    for _, row in cum.iterrows():
        assert row["cumulative_mae_pp"] == pytest.approx(table.loc[row["variant"], "MAE_pp"])

    # two origins: the running mean follows the origins in target-date order and ignores a not-yet-matured origin
    done = official(scored)
    one = done[(done["target"] == "sale") & (done["horizon"] == 13) & (done["region"] == "서울특별시") & (done["variant"] == ENGINE_VERSION)].iloc[:1]
    earlier = one.assign(origin=one["origin"] - pd.Timedelta(weeks=1), target_date=one["target_date"] - pd.Timedelta(weeks=1), pred=one["pred"] + 0.01)
    later = one.assign(origin=one["origin"] + pd.Timedelta(weeks=1), target_date=one["target_date"] + pd.Timedelta(weeks=1), pred=one["pred"] - 0.03)
    combined = pd.concat([later, earlier, one], ignore_index=True)
    out = dash.cumulative_mae(combined, "sale", 13, "서울특별시", None, set(), "region").sort_values("target_date")
    errs = [abs(p - one["y"].iloc[0]) * 100 for p in (one["pred"].iloc[0] + 0.01, one["pred"].iloc[0], one["pred"].iloc[0] - 0.03)]
    assert out["mae_pp"].to_numpy() == pytest.approx(errs) and out["cumulative_mae_pp"].to_numpy() == pytest.approx(np.cumsum(errs) / np.arange(1, 4))
    assert list(out["origins"]) == [1, 2, 3]


def test_prediction_vs_actual_marks_what_has_matured_and_converts_to_percent(world, scored):
    pva = dash.prediction_vs_actual(scored, "sale", 52, "서울특별시", [ENGINE_VERSION])
    assert len(pva) == 1 and not pva["matured"].iloc[0] and pd.isna(pva["y_pct"].iloc[0])  # a forecast that has not matured shows no realised value
    row = scored[(scored["target"] == "sale") & (scored["horizon"] == 52) & (scored["region"] == "서울특별시") & (scored["variant"] == ENGINE_VERSION)].iloc[0]
    assert pva["pred_pct"].iloc[0] == pytest.approx((np.exp(row["pred"]) - 1) * 100)
    assert pva["lo_pct"].iloc[0] < pva["pred_pct"].iloc[0] < pva["hi_pct"].iloc[0]
    matured = dash.prediction_vs_actual(scored, "sale", 13, "서울특별시", [ENGINE_VERSION])
    assert matured["matured"].all() and matured["y_pct"].notna().all()


def test_retrospective_and_late_logged_rows_are_not_counted_as_forward(world, tmp_path):
    shutil.copytree(world["root"] / "forecast_log", tmp_path / "log")
    for meta in (tmp_path / "log").glob("*.json"):
        data = json.loads(meta.read_text(encoding="utf-8"))
        data["kind"] = "retrospective"
        meta.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    scored = dash.load_scored([tmp_path / "log"], world["full"])
    ov = dash.overview(scored)
    assert ov["matured"] == 0 and ov["excluded"] > 0
    assert dash.summary_by_variant(scored, "sale", 13, "서울특별시", set(), "region").empty


def test_log_signature_changes_when_a_log_file_is_added_or_modified(world, tmp_path):
    shutil.copytree(world["root"] / "forecast_log", tmp_path / "log")
    before = dash.log_signature([tmp_path / "log"])
    assert before == dash.log_signature([tmp_path / "log"]) and len(before) > 0
    (tmp_path / "log" / "extra.txt").write_text("x", encoding="utf-8")
    after_add = dash.log_signature([tmp_path / "log"])
    assert after_add != before
    (tmp_path / "log" / "extra.txt").write_text("xy", encoding="utf-8")
    assert dash.log_signature([tmp_path / "log"]) != after_add


def test_default_log_dirs_use_existing_directories_and_honour_the_environment(tmp_path, monkeypatch):
    (tmp_path / "forecast_log").mkdir()
    monkeypatch.delenv("FORWARD_LOG_DIRS", raising=False)
    assert dash.default_log_dirs(tmp_path) == [tmp_path / "forecast_log"]  # forward_log does not exist
    (tmp_path / "other").mkdir()
    monkeypatch.setenv("FORWARD_LOG_DIRS", "other")
    assert dash.default_log_dirs(tmp_path) == [tmp_path / "other"]
    monkeypatch.setenv("FORWARD_LOG_DIRS", "missing")
    assert dash.default_log_dirs(tmp_path) == []


# ----------------------------------------------------------------------------- data status
class _Rate:
    def __init__(self, through, source="bundled snapshot"):
        self.known_through, self.source = pd.Timestamp(through), source


def _states(rows):
    return {r["item"]: r for r in rows}


def test_status_says_a_stale_rate_series_is_not_collected_rather_than_unchanged(world, tmp_path):
    kb = world["full"]
    last = kb.sale.index.max()
    rows = _states(dash.data_status(kb, _Rate(last - pd.Timedelta(days=40)), _Rate(last), None, None, khai_csv=tmp_path / "none.csv", report_dir=tmp_path / "none", today=last + pd.Timedelta(days=3)))
    assert rows["기준금리 최신일"]["state"] == "warn" and "수집되지 않음" in rows["기준금리 최신일"]["note"]
    assert rows["CD91 최신일"]["state"] == "ok"
    assert rows["예측 기준일(마지막 주)"]["state"] == "ok"
    assert rows["K-HAI 최신 관측분기"]["state"] == "missing"  # no research file: said so, not silently dropped
    assert rows["마지막 자동화 실행"]["state"] == "missing"
    assert rows["모델 버전"]["value"] == ENGINE_VERSION


def test_status_warns_when_the_kb_data_is_old_and_when_the_hub_was_not_applied(world, tmp_path):
    kb = world["full"]
    last = kb.sale.index.max()
    rows = _states(dash.data_status(kb, None, None, None, "허브 연결 실패", khai_csv=tmp_path / "none.csv", report_dir=tmp_path / "none", today=last + pd.Timedelta(days=30)))
    assert rows["예측 기준일(마지막 주)"]["state"] == "warn" and rows["KB 데이터허브 최신일"]["state"] == "warn" and "허브 연결 실패" in rows["KB 데이터허브 최신일"]["note"]
    assert rows["기준금리 최신일"]["state"] == "info"
    assert rows["자료 점검"]["state"] == "warn"


def test_status_reports_hub_weeks_and_proxied_scopes_from_the_panel_provenance(world, tmp_path):
    kb = world["full"]
    prov = {"workbook_last_date": "2016-01-04", "hub_applied": True, "hub_new_dates": ["2016-01-11", "2016-01-18"], "hub_updated": "20160118", "proxied_scopes": ["강남11개구"]}
    hub_kb = KBPanel(kb.sale, kb.jeonse, kb.sentiment, kb.hierarchy, kb.fingerprint, (), None, prov)
    rows = _states(dash.data_status(hub_kb, None, None, None, None, khai_csv=tmp_path / "none.csv", report_dir=tmp_path / "none", today=kb.sale.index.max()))
    assert "2주 추가" in rows["KB 데이터허브 최신일"]["note"] and rows["KB 워크북 최신일"]["value"] == "2016-01-04"
    assert rows["대리 추정 심리지표 범위"]["state"] == "warn" and "강남11개구" in rows["대리 추정 심리지표 범위"]["value"]


def _khai_csv(path, published=False):
    quarters = pd.period_range("2024Q1", "2025Q4", freq="Q")
    rows = []
    for region, base in (("서울", 80.0), ("전국", 40.0), ("경기", 60.0)):
        for i, q in enumerate(quarters):
            end = q.end_time.normalize()
            rows.append({"series_id": "KHAI_REGIONAL_OD", "region": region, "observation_period": f"{q.year}Q{q.quarter}", "observation_date": end.date().isoformat(),
                         "published_at": (end + pd.Timedelta(days=97)).date().isoformat() if published and i == len(quarters) - 1 else "",
                         "available_at": (end + pd.Timedelta(days=97 if published and i == len(quarters) - 1 else 120)).date().isoformat(),
                         "value": base + i, "source": "test"})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_status_shows_the_latest_khai_quarter_and_whether_its_release_date_is_known(world, tmp_path):
    kb = world["full"]
    today = kb.sale.index.max()
    _khai_csv(tmp_path / "khai.csv", published=False)
    rows = _states(dash.data_status(kb, None, None, None, None, khai_csv=tmp_path / "khai.csv", report_dir=tmp_path / "none", today=today))
    assert rows["K-HAI 최신 관측분기"]["value"] == "2025Q4" and rows["K-HAI 최신 관측분기"]["state"] == "info" and "운영 모델에 미사용" in rows["K-HAI 최신 관측분기"]["note"]
    assert "가정" in rows["K-HAI 가용일"]["value"] and "2026-04-30" in rows["K-HAI 가용일"]["value"]
    _khai_csv(tmp_path / "khai2.csv", published=True)
    rows = _states(dash.data_status(kb, None, None, None, None, khai_csv=tmp_path / "khai2.csv", report_dir=tmp_path / "none", today=today))
    assert "실제 발표일" in rows["K-HAI 가용일"]["value"]


def test_status_reads_the_last_automation_run(world, tmp_path):
    kb = world["full"]
    rows = _states(dash.data_status(kb, None, None, None, None, khai_csv=tmp_path / "none.csv", report_dir=world["root"] / "forward_reports" / "latest", today=kb.sale.index.max()))
    assert rows["마지막 자동화 실행"]["state"] == "ok" and "원점" in rows["마지막 자동화 실행"]["note"] and "실패 0건" in rows["마지막 자동화 실행"]["note"]
    bad = tmp_path / "rep"
    bad.mkdir()
    (bad / "run_summary.json").write_text(json.dumps({"status": "partial_failure", "finished_utc": "2026-12-14T00:00:00+00:00", "origin": "2026-12-14", "new_data": True, "logged": [], "failed": [{"candidate": "x"}]}), encoding="utf-8")
    rows = _states(dash.data_status(kb, None, None, None, None, khai_csv=tmp_path / "none.csv", report_dir=bad, today=kb.sale.index.max()))
    assert rows["마지막 자동화 실행"]["state"] == "warn" and "실패 1건" in rows["마지막 자동화 실행"]["note"]
    (bad / "run_summary.json").write_text("{not json", encoding="utf-8")
    assert dash.automation_status(bad)["status"] == "unreadable"
    assert dash.automation_status(tmp_path / "absent") is None


def test_khai_series_is_none_without_the_research_file_and_parses_dates_with_it(tmp_path):
    assert dash.khai_series(tmp_path / "none.csv") is None
    _khai_csv(tmp_path / "k.csv")
    frame = dash.khai_series(tmp_path / "k.csv")
    assert pd.api.types.is_datetime64_any_dtype(frame["observation_date"]) and set(frame["region"]) == {"서울", "전국", "경기"}


# ----------------------------------------------------------------------------- the Streamlit views
streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest


@pytest.fixture()
def app(world, monkeypatch, tmp_path):
    """Runs streamlit_app.py in a temporary working directory that holds the forward log and a stand-in workbook; the parser returns the synthetic panel."""
    import streamlit as st

    root = tmp_path / "work"
    shutil.copytree(world["root"], root)
    (root / "20261214_주간시계열.xlsx").write_bytes(b"placeholder: the parser is replaced by the synthetic panel")
    monkeypatch.chdir(root)
    monkeypatch.setattr("kbforecast.kb_panel.parse_kb_panel", lambda data: world["full"])
    calls = {"n": 0}

    def refuse(*a, **k):
        calls["n"] += 1
        raise RuntimeError("engine fit called")

    monkeypatch.setattr("kbforecast.engine.fit_engine", refuse)
    monkeypatch.delenv("ECOS_API_KEY", raising=False)
    monkeypatch.delenv("FORWARD_LOG_DIRS", raising=False)
    st.cache_data.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=120)
    at.run()
    box = [c for c in at.sidebar.checkbox if c.label == "로컬 샘플 파일 사용"][0]
    [c for c in at.sidebar.checkbox if c.label.startswith("KB 데이터허브")][0].uncheck()
    box.check().run()
    yield at, calls, root
    st.cache_data.clear()


def _view(at, name):
    radio = [r for r in at.sidebar.radio if r.label == "화면"][0]
    radio.set_value(name).run()
    return at


def _texts(at):
    return " ".join([*(e.value for e in at.markdown), *(e.value for e in at.subheader), *(e.value for e in at.info), *(e.value for e in at.warning), *(e.value for e in at.caption)])


def test_control_the_default_view_does_fit_the_engine(app):
    at, calls, _ = app
    assert [r for r in at.sidebar.radio if r.label == "화면"][0].value == "예측·검증"
    assert calls["n"] >= 1  # proves the patch is effective: the forecast view reaches fit_engine, so the views below not reaching it means something


def test_the_forward_view_opens_without_fitting_and_shows_the_logged_results(app, world):
    at, calls, _ = app
    before = calls["n"]
    _view(at, "전향 검증")
    assert calls["n"] == before and not at.exception
    assert any("전향 검증" in s.value for s in at.subheader)
    assert "결과가 나오기 전에 기록한 예측" in _texts(at)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["성숙한 예측 원점"] == "1개" and metrics["다음 만기일"] == str((world["old"].sale.index.max() + pd.Timedelta(weeks=52)).date())
    assert at.dataframe  # the summary table
    assert "표본 부족" in _texts(at)  # one matured origin: no verdict on which model is better
    for select, value in (("fwd_target", "jeonse"), ("fwd_horizon", 52), ("fwd_horizon", 13)):
        [s for s in at.selectbox if s.key == select][0].set_value(value).run()
        assert not at.exception and calls["n"] == before


def test_the_forward_view_explains_a_horizon_with_nothing_matured(app):
    at, calls, _ = app
    _view(at, "전향 검증")
    [s for s in at.selectbox if s.key == "fwd_horizon"][0].set_value(52).run()
    assert not at.exception and any("아직 성숙해 채점된 예측이 없습니다" in i.value for i in at.info)


def test_the_forward_view_without_a_log_directory_says_so_and_does_not_fit(app):
    at, calls, root = app
    shutil.rmtree(root / "forecast_log")
    before = calls["n"]
    _view(at, "전향 검증")
    assert not at.exception and calls["n"] == before and any("전향 기록 디렉터리" in w.value for w in at.warning)


def test_the_status_view_lists_every_input_without_fitting(app):
    at, calls, _ = app
    before = calls["n"]
    _view(at, "데이터 상태")
    assert calls["n"] == before and not at.exception
    table = at.dataframe[0].value
    items = set(table["항목"])
    assert {"KB 워크북 최신일", "KB 데이터허브 최신일", "기준금리 최신일", "CD91 최신일", "K-HAI 최신 관측분기", "모델 버전", "마지막 자동화 실행", "자료 점검"} <= items
    assert table.loc[table["항목"] == "마지막 자동화 실행", "상태"].iloc[0] == "✅"
    assert table.loc[table["항목"] == "K-HAI 최신 관측분기", "상태"].iloc[0] in ("⛔", "ℹ️")


def test_the_research_view_without_khai_data_shows_nothing_and_never_claims_an_improvement(app):
    at, calls, _ = app
    before = calls["n"]
    _view(at, "보조지표 연구")
    assert calls["n"] == before and not at.exception
    text = _texts(at)
    assert "예측에 사용되지 않음" in text and "개선하지 못했습니다" in text
    assert any("K-HAI 데이터 파일" in i.value for i in at.info) and not at.metric  # no K-HAI file, no K-HAI figures
    assert "예측이 개선되었다는 뜻이 아닙니다" in text


def test_the_research_view_with_khai_data_shows_the_series_labelled_as_research(app):
    at, calls, root = app
    (root / "data" / "external").mkdir(parents=True)
    _khai_csv(root / "data" / "external" / "khai_regional_qy.csv")
    before = calls["n"]
    _view(at, "보조지표 연구")
    assert calls["n"] == before and not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["서울 K-HAI 최신"] == "87.0" and metrics["서울 − 전국"] == "+40.0"
    assert "예측에 사용되지 않음" in _texts(at)


def test_switching_back_to_the_forecast_view_fits_the_engine_again(app):
    at, calls, _ = app
    _view(at, "데이터 상태")
    n = calls["n"]
    _view(at, "예측·검증")
    assert calls["n"] > n
