"""The precomputed Seoul / Gyeonggi results and the full screen drawn from them (synthetic data, no network)."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from kbforecast import bundle, downturn, hub_panel
from kbforecast import signals as sg
from kbforecast.engine import fit_engine, validation_summary
from kbforecast.kb_panel import KBPanel
from kbforecast.stat_validation import run_family
from scripts import update_signals
from tests.synthetic import make_panel


def _cut_to_view(kb: KBPanel) -> KBPanel:
    keys = bundle.view_regions(kb.hierarchy)
    return KBPanel(kb.sale[keys], kb.jeonse[keys], kb.sentiment, kb.hierarchy.loc[keys], "view", ())


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    kb = make_panel(weeks=700, extra_cities=4)
    kb.hierarchy.loc["가00시", "province"] = "부산광역시"  # one region outside the capital area: trained on, not shown
    options = dict(anchors=(13, 26, 52, 104), eval_step=8, refit_every=104)
    fits = {"sale": fit_engine(kb, **options), "jeonse": fit_engine(kb.swap_target(), target="jeonse", **options)}
    path = tmp_path_factory.mktemp("bundle") / "bundle.npz"
    bundle.write(path, kb, fits, sg.signal_table(kb), {t: run_family(f, kb, t) for t, f in fits.items()},
                 downturn.evaluate_flags(kb, downturn.downturn_flags(kb)), {"logged": 0, "matured": 0, "origins": 0})
    return kb, fits, path


def test_the_rebuilt_fit_equals_the_nationwide_one_for_the_shown_regions(built):
    kb, fits, path = built
    view = _cut_to_view(kb)
    assert "가00시" not in view.sale.columns and {"전국", "강남구", "수원시"} <= set(view.sale.columns)
    later = KBPanel(*(pd.concat([f, f.iloc[-1:].set_axis(f.index[-1:] + pd.Timedelta(weeks=1))]) for f in (view.sale, view.jeonse)),
                    view.sentiment, view.hierarchy, view.fingerprint, ())  # the hub already shows one more week than the weekly run used
    pre = bundle.read(path.read_bytes(), later)
    assert pre.kb.last_date == kb.sale.index.max()
    for target, full in fits.items():
        for h in full.anchors:
            want = full.predictions[h]
            want = want[want.index.get_level_values("region").isin(view.sale.columns)].sort_index()
            got = pre.fits[target].predictions[h].sort_index()
            assert got.index.equals(want.index) and set(got.columns) == set(want.columns)
            np.testing.assert_allclose(got[want.columns].to_numpy(float), want.to_numpy(float), atol=1e-6)
            np.testing.assert_allclose(pre.fits[target].baselines[h].loc[want.index].to_numpy(float), full.baselines[h].loc[want.index].to_numpy(float), atol=1e-6)
        pd.testing.assert_frame_equal(pre.national[target], validation_summary(full, None, horizons=(13, 26, 52, 104)), check_dtype=False, check_index_type=False)
    assert set(pre.signal_table.index) == set(view.sale.columns) & set(sg.signal_table(kb).index)
    with np.load(path, allow_pickle=False) as data:  # no index levels and no realised returns are published
        assert all("y" not in columns for entry in json.loads(str(data["meta"]))["targets"].values() for columns in entry["predictions"].values())


def test_a_stale_or_broken_file_is_refused(built, tmp_path):
    kb, _, path = built
    week = kb.sale.index.max()
    assert bundle.is_current(path, week) and not bundle.is_current(path, week + pd.Timedelta(weeks=1)) and not bundle.is_current(tmp_path / "none.npz", week)
    with pytest.raises(ValueError, match="읽을 수 없습니다"):
        bundle.read(b"not a file", _cut_to_view(kb))
    short = _cut_to_view(kb)
    short = KBPanel(short.sale.iloc[:-1], short.jeonse.iloc[:-1], short.sentiment, short.hierarchy, "old", ())
    with pytest.raises(ValueError, match="기준일"):
        bundle.read(path, short)


def test_the_hub_requests_cover_only_the_shown_regions():
    spec = json.loads(hub_panel.REGIONS.read_text(encoding="utf-8"))
    small = bundle.view_spec(spec)
    assert len(small["regions"]) < len(spec["regions"]) / 2 and {r["via"] for r in small["regions"] if r["via"]} == {"1100000000", "4100000000"}
    assert {r["sentiment_scope"] for r in small["regions"]} <= set(small["sentiment_codes"]) | set(small["sentiment_proxy"])
    assert set(small["sentiment_proxy"].values()) <= set(small["sentiment_codes"])


def test_weekly_run_rebuilds_a_missing_file_even_for_a_recorded_week(built, tmp_path, monkeypatch):
    kb = built[0]
    last = kb.sale.index.max()
    monkeypatch.setattr(hub_panel, "load_hub_panel", lambda get: kb)
    calls = []
    monkeypatch.setattr(update_signals, "make_bundle", lambda panel, table, path: calls.append(1) or path.write_bytes(built[2].read_bytes()))

    def get(endpoint, params):
        return {"날짜리스트": [last.strftime("%Y%m%d")], "데이터리스트": []}

    args = ["--log-dir", str(tmp_path / "log"), "--bundle", str(tmp_path / "bundle.npz")]
    assert update_signals.main(args, get=get, today=last) == 0 and len(calls) == 1
    (tmp_path / "bundle.npz").unlink()
    assert update_signals.main(args, get=get, today=last) == 0 and len(calls) == 2  # recorded, but the app has nothing to read
    assert update_signals.main(args, get=get, today=last) == 0 and len(calls) == 2
    assert len(list((tmp_path / "log").glob("*.csv"))) == 1


def test_the_precomputed_screen_shows_every_chart_without_training(built, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import streamlit_app

    kb, _, path = built
    view = _cut_to_view(kb)

    def no_training(*args, **kwargs):
        raise AssertionError("the precomputed screen must not train")

    monkeypatch.setenv("KB_TEST_BUNDLE", str(path))

    def script():
        import os
        from pathlib import Path

        import streamlit_app as app
        from kbforecast import bundle
        from kbforecast.kb_panel import KBPanel
        from tests.synthetic import make_panel

        kb = make_panel(weeks=700, extra_cities=4)
        keys = bundle.read_meta(os.environ["KB_TEST_BUNDLE"])["regions"]
        app.load_view_panel = lambda: KBPanel(kb.sale[keys], kb.jeonse[keys], kb.sentiment, kb.hierarchy.loc[keys], "view", ())
        app.load_bundle_bytes = lambda: Path(os.environ["KB_TEST_BUNDLE"]).read_bytes()
        app.main()

    for name in ("fit_engine", "load_view_panel", "load_bundle_bytes"):
        monkeypatch.setattr(streamlit_app, name, getattr(streamlit_app, name))  # restored after the script replaces them
    monkeypatch.setattr(streamlit_app, "fit_engine", no_training)

    # AppTest swaps __main__ for its temporary script and leaves it there; worker processes started by later tests would re-import it
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    at = AppTest.from_function(script, default_timeout=120).run()
    assert not at.exception and not [e for e in at.error if "불러오지 못했습니다" in e.value]
    assert [t.label for t in at.tabs] == ["예측", "예측 근거", "검증", "지역 순위", "기술지표"]
    assert len(at.get("plotly_chart")) >= 8  # moving averages / MACD, bands, state timeline, ranking, comparison, forecast, by horizon, ...
    assert any("이동평균" in s.value and "MACD" in s.value for s in at.subheader)
    at.selectbox(key="pre_group").set_value("경기도").run()
    at.selectbox(key="pre_region").set_value("수원시").run()
    at.selectbox(key="pre_horizon").set_value(104).run()
    assert not at.exception and "수원시 매매지수 예측 결과" in [s.value for s in at.subheader]
    at.selectbox(key="pre_target").set_value("전세지수").run()
    assert not at.exception and "수원시 전세지수 예측 결과" in [s.value for s in at.subheader]
    assert "수원시 전세지수 차트 · 이동평균 · MACD · TRIX · RSI" in [s.value for s in at.subheader]
