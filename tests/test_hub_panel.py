"""The hub-only panel and the unattended weekly run, against a fake hub (no network)."""
import numpy as np
import pandas as pd
import pytest

from kbforecast import hub_panel
from kbforecast import signals as sg
from kbforecast.hub import HubError
from scripts import update_signals
from tests.synthetic import make_panel

WEEKS = 40
DATES = pd.date_range("2025-01-06", periods=WEEKS, freq="W-MON")
HOLIDAY = 10  # a week the hub does not publish


def _spec():
    def region(key, level, parent, scope, code, via=None):
        return {"key": key, "name": key, "level": level, "province": "서울특별시", "parent": parent, "sentiment_scope": scope, "code": code, "via": via}

    return {"regions": [region("서울특별시", "province", None, "서울특별시", "11"), region("강남구", "gu", "서울특별시", "강남11개구", "1168", "11")],
            "sentiment_codes": {"서울특별시": "11"}, "sentiment_proxy": {"강남11개구": "서울특별시"}}


def _fake_get(drop_region=False, blank_last=False):
    calls = []

    def get(endpoint, params):
        calls.append((endpoint, params))
        assert params["기간"] == "99"
        dates = DATES.delete(HOLIDAY)
        if endpoint.endswith("priceIndex"):
            code = params.get("지역코드")
            nodes = {None: [("11", 100.0)], "11": [] if drop_region else [("1168", 200.0)]}[code]
            items = []
            for node, base in nodes:
                values = [base + i for i in range(len(dates))]
                if blank_last and node == "1168":  # one of the two regions has not been published for the newest week
                    values[-1] = None
                items.append({"지역코드": node, "지역명": node, "dataList": values})
            return {"날짜리스트": [d.strftime("%Y%m%d") for d in dates], "데이터리스트": items}
        field = "거래활발지수" if "Tran" in endpoint else ("전세수급지수" if params["매매전세코드"] == "02" else "매수우위지수")
        return {"line": [{"기준날짜": d.strftime("%Y-%m-%d"), field: 40.0} for d in dates]}

    get.calls = calls
    return get


def test_panel_from_the_hub_has_the_workbook_shape():
    kb = hub_panel.load_hub_panel(_fake_get(), _spec(), min_weeks=30)
    assert list(kb.sale.columns) == ["서울특별시", "강남구"] and len(kb.sale) == WEEKS and kb.sale.index.equals(DATES.rename("date"))
    assert not kb.observed["sale"].iloc[HOLIDAY].any() and kb.observed["sale"].iloc[HOLIDAY - 1].all()
    assert kb.sale.iloc[HOLIDAY].equals(kb.sale.iloc[HOLIDAY - 1].rename(DATES[HOLIDAY]))  # carried forward, not invented
    assert kb.sentiment["buyer"]["강남11개구"].equals(kb.sentiment["buyer"]["서울특별시"].rename("강남11개구"))
    assert kb.hierarchy.at["강남구", "parent"] == "서울특별시" and kb.fingerprint.startswith("hub-") and "강남11개구" in kb.warnings[0]


@pytest.mark.parametrize("fake, message", [({"drop_region": True}, "허브에 없는 지역"), ({"blank_last": True}, "마지막 주")])
def test_a_partial_answer_is_an_error_not_a_smaller_panel(fake, message):
    with pytest.raises(HubError, match=message):
        hub_panel.load_hub_panel(_fake_get(**fake), _spec(), min_weeks=30)


def test_region_map_covers_the_workbook_hierarchy():
    import json

    spec = json.loads(hub_panel.REGIONS.read_text(encoding="utf-8"))
    keys = [r["key"] for r in spec["regions"]]
    assert len(keys) == len(set(keys)) and len(keys) > 190 and len({r["code"] for r in spec["regions"]}) == len(keys)
    scopes = set(spec["sentiment_codes"]) | set(spec["sentiment_proxy"])
    assert {r["sentiment_scope"] for r in spec["regions"]} <= scopes and set(spec["sentiment_proxy"].values()) <= set(spec["sentiment_codes"])


def test_weekly_run_records_once_and_reports_changes(tmp_path, monkeypatch, capsys):
    kb = make_panel(weeks=600, extra_cities=6)
    monkeypatch.setattr(hub_panel, "load_hub_panel", lambda get: kb)
    last = kb.sale.index.max()
    history = tmp_path / "history"
    history.mkdir()
    table = sg.signal_table(kb, sg.training_regions(kb))
    old = table.reset_index()
    old.columns = ["region", *table.columns]
    old.loc[:, ["model_hold", "price_hold"]] = False  # everything was "sell" a week earlier
    old.insert(0, "origin", (last - pd.Timedelta(weeks=1)).date().isoformat())
    old.to_csv(history / f"{(last - pd.Timedelta(weeks=1)).date()}_aaaaaaaaaa.csv", index=False)

    def get(endpoint, params):
        return {"날짜리스트": [last.strftime("%Y%m%d")], "데이터리스트": []}

    args = ["--log-dir", str(tmp_path / "log"), "--history", str(history), "--summary", str(tmp_path / "summary.md")]
    assert update_signals.main(args, get=get, today=last) == 0
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    held = int((table["model_hold"] | table["price_hold"]).sum())
    assert f"대비 {held}곳" in text and "상승률 상위 10곳" in text and "::warning::" not in capsys.readouterr().out
    assert len(list((tmp_path / "log").glob("*.csv"))) == 1 and len(list((tmp_path / "log" / "selection").glob("*.csv"))) == 1

    monkeypatch.setattr(hub_panel, "load_hub_panel", lambda get: pytest.fail("an already recorded week must not be fetched again"))
    assert update_signals.main(args, get=get, today=last + pd.Timedelta(weeks=8)) == 0
    out = capsys.readouterr().out
    assert "새 자료가 없습니다" in out and "::warning::" in out


def test_one_record_per_week_even_from_different_data(tmp_path):
    kb = make_panel(weeks=600, extra_cities=6)
    table = sg.signal_table(kb, sg.training_regions(kb))
    assert sg.write_signal_log(table, kb, tmp_path)[0] is not None
    import dataclasses

    assert sg.write_signal_log(table, dataclasses.replace(kb, fingerprint="hub-other"), tmp_path)[0] is None
    assert len(sg.read_signal_logs(tmp_path, tmp_path)) == len(table)
