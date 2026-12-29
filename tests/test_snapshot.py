"""The precomputed Seoul / Gyeonggi results and the light screen that shows them (no network)."""
import json

import pandas as pd
import pytest

from kbforecast import signals as sg
from kbforecast import snapshot
from kbforecast.engine import fit_engine
from scripts import update_signals
from tests.synthetic import make_panel


@pytest.fixture(scope="module")
def kb():
    return make_panel(weeks=700, extra_cities=4)


@pytest.fixture(scope="module")
def built(kb):
    return snapshot.build(kb, fit_engine(kb, anchors=(13, 26, 52, 104), eval_step=8, refit_every=104), sg.signal_table(kb))


def test_only_seoul_and_gyeonggi_are_kept_without_index_levels(kb, built, tmp_path):
    assert set(built["regions"]) == set(snapshot.targets(kb)) and {r["province"] for r in built["regions"].values()} <= set(snapshot.PROVINCES)
    assert built["origin"] == str(kb.sale.index.max().date()) and built["ranked"] > 0
    region = built["regions"]["강남구"]
    assert set(region["forecast"]) == {"13", "26", "52", "104"} and all(lo <= p <= hi for p, lo, hi in region["forecast"].values())
    assert "last_value" not in json.dumps(built) and built["accuracy"]["서울특별시"]["26"]["mae"] > 0
    path = tmp_path / "latest.json"
    snapshot.write(built, path)
    assert snapshot.read(path) == json.loads(json.dumps(built)) and snapshot.is_current(path, kb.sale.index.max())
    assert not snapshot.is_current(path, kb.sale.index.max() + pd.Timedelta(weeks=1)) and snapshot.read(tmp_path / "none.json") is None


def test_the_newer_snapshot_wins(built):
    older = dict(built, origin="2000-01-03")
    assert snapshot.newest(older, built, None)["origin"] == built["origin"] and snapshot.newest(None, older) is older and snapshot.newest(None, None) is None


def test_weekly_run_rebuilds_a_missing_snapshot_even_for_a_recorded_week(kb, built, tmp_path, monkeypatch):
    from kbforecast import hub_panel

    last = kb.sale.index.max()
    monkeypatch.setattr(hub_panel, "load_hub_panel", lambda get: kb)
    calls = []
    monkeypatch.setattr(update_signals, "make_snapshot", lambda panel, table: calls.append(1) or built)

    def get(endpoint, params):
        return {"날짜리스트": [last.strftime("%Y%m%d")], "데이터리스트": []}

    args = ["--log-dir", str(tmp_path / "log"), "--snapshot", str(tmp_path / "latest.json")]
    assert update_signals.main(args, get=get, today=last) == 0 and len(calls) == 1
    (tmp_path / "latest.json").unlink()
    assert update_signals.main(args, get=get, today=last) == 0 and len(calls) == 2  # recorded, but the app has nothing to read
    assert update_signals.main(args, get=get, today=last) == 0 and len(calls) == 2
    assert len(list((tmp_path / "log").glob("*.csv"))) == 1


def test_light_screen_renders_from_the_snapshot_and_survives_a_failed_chart(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def script():
        from kbforecast import light_view

        def broken(region):
            raise RuntimeError("offline")

        light_view.load_snapshot = lambda: light_view.snapshot.read(light_view.snapshot.BUNDLED)
        light_view.load_history = broken
        light_view.render()

    at = AppTest.from_function(script, default_timeout=60).run()
    assert not at.exception and len(at.success) + len(at.error) + len(at.warning) >= 1
    at.radio(key="light_province").set_value("경기도").run()
    at.selectbox(key="light_region").set_value("광명시").run()
    assert not at.exception and [s.value for s in at.subheader] == ["광명시"]
    assert any("지수 차트를 불러오지 못했습니다" in c.value for c in at.caption)
