from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pandas as pd
import pytest
import requests

from kbforecast.engine import ENGINE_VERSION, fit_engine
from kbforecast.forecastlog import load_log, recover_log_dir
from kbforecast.hub import HubError
from kbforecast.rates_update import redact, refresh_rates
from kbforecast.weekly import check_data, fetch_workbook, run_weekly
from tests.synthetic import make_panel

KW = dict(anchors=(13, 52), first_origin="2013-01-07", refit_every=52, eval_step=4)


def _fit(model_kb, **kw):
    return fit_engine(model_kb, **{**KW, **kw})


def _now(kb, days=3):
    return (kb.sale.index.max() + timedelta(days=days)).to_pydatetime().replace(tzinfo=timezone.utc)


def _run(kb, tmp_path, **kw):
    kw.setdefault("log_dir", tmp_path / "log")
    kw.setdefault("report_dir", tmp_path / "rep")
    kw.setdefault("now", _now(kb))
    kw.setdefault("use_hub", False)
    kw.setdefault("fit_fn", _fit)
    kw.setdefault("candidate_names", ["current", "off"])
    kw.setdefault("targets", ("sale", "jeonse"))
    return run_weekly(workbook=None, panel=kb, **kw)


def _snapshot_dir(path):
    return {p.name: p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()} if path.exists() else {}


# ----------------------------------------------------------------------------- a normal run, a repeat, new data
def test_a_run_logs_every_candidate_once_and_a_repeat_does_nothing(tmp_path):
    kb = make_panel(extra_cities=60)
    first = _run(kb, tmp_path)
    assert first["status"] == "ok" and len(first["logged"]) == 4 and not first["failed"]  # sale/jeonse x current/off
    assert first["new_data"] is True and first["kind"] == "prospective"
    files = _snapshot_dir(tmp_path / "log")
    log = load_log(tmp_path / "log")
    assert set(zip(log["target"], log["variant"])) == {("sale", ENGINE_VERSION), ("sale", f"{ENGINE_VERSION}-off"), ("jeonse", ENGINE_VERSION), ("jeonse", f"{ENGINE_VERSION}-off")}
    assert log["region"].nunique() == kb.sale.shape[1]  # every region with a forecast, not a hand-picked subset
    second = _run(kb, tmp_path, fit_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("nothing may be fitted for an origin that is already logged")))
    assert second["status"] == "up_to_date" and not second["logged"] and len(second["skipped"]) == 4
    assert _snapshot_dir(tmp_path / "log") == files  # existing files byte for byte unchanged, nothing added
    assert (tmp_path / "rep" / "forward_report.md").exists() and json.loads((tmp_path / "rep" / "run_summary.json").read_text(encoding="utf-8"))["status"] == "up_to_date"


def test_a_new_week_is_a_new_origin_and_old_entries_stay_untouched(tmp_path):
    full = make_panel(extra_cities=60)
    old = type(full)(full.sale.iloc[:-1], full.jeonse.iloc[:-1], {k: v.iloc[:-1] for k, v in full.sentiment.items()}, full.hierarchy, "synthetic", ())
    _run(old, tmp_path)
    before = _snapshot_dir(tmp_path / "log")
    summary = _run(full, tmp_path, now=_now(full))
    assert summary["status"] == "ok" and summary["new_data"] is True and len(summary["logged"]) == 4
    after = _snapshot_dir(tmp_path / "log")
    assert all(after[name] == data for name, data in before.items())  # earlier entries unchanged
    assert len(after) == 2 * len(before)


def test_dry_run_computes_but_writes_nothing_into_the_log_directory(tmp_path):
    kb = make_panel(extra_cities=60)
    _run(kb, tmp_path / "base", candidate_names=["current"])
    before = _snapshot_dir(tmp_path / "base" / "log")
    summary = _run(make_panel(extra_cities=60, seed=1), tmp_path / "base", dry_run=True, candidate_names=["current", "off"])
    assert summary["dry_run"] is True and all(item["dry_run"] for item in summary["logged"])
    assert _snapshot_dir(tmp_path / "base" / "log") == before  # not a single file added or changed


def test_a_retrospective_origin_is_labelled_and_never_scored_as_forward(tmp_path):
    kb = make_panel(extra_cities=60)
    assert _run(kb, tmp_path / "blocked", now=_now(kb, days=60))["status"] == "failed"  # normally stale data stops the run before anything is logged
    summary = _run(kb, tmp_path, now=_now(kb, days=60), candidate_names=["current"], targets=("sale",), allow_stale=True)  # a deliberate override
    assert summary["kind"] == "retrospective"
    meta = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "log").glob("*.json")]
    assert all(m["kind"] == "retrospective" for m in meta)
    q = json.loads((tmp_path / "rep" / "forward_data_quality.json").read_text(encoding="utf-8"))
    assert q["matured_scored_forward"] == 0 and q["retrospective_or_backfill_rows_excluded"] > 0


# ----------------------------------------------------------------------------- failures and recovery
def test_a_failed_candidate_is_reported_and_a_rerun_only_repeats_it(tmp_path):
    kb = make_panel(extra_cities=60)
    calls = []

    def flaky(model_kb, **kw):
        calls.append((kw["target"], kw.get("drift_shrink")))
        if kw["target"] == "jeonse" and kw.get("drift_shrink") == 0.0:
            raise TimeoutError("simulated crash")
        return _fit(model_kb, **kw)

    first = _run(kb, tmp_path, fit_fn=flaky)
    assert first["status"] == "partial_failure" and [f["candidate"] for f in first["failed"]] == [f"jeonse/{ENGINE_VERSION}-off"] and len(first["logged"]) == 3
    assert "simulated crash" in first["failed"][0]["error"]
    second = _run(kb, tmp_path)  # the cause is gone
    assert second["status"] == "ok" and [x["candidate"] for x in second["logged"]] == [f"jeonse/{ENGINE_VERSION}-off"] and len(second["skipped"]) == 3
    assert len(load_log(tmp_path / "log")["log_file"].unique()) == 4 and not recover_log_dir(tmp_path / "log")


def test_no_workbook_source_is_a_configuration_notice_not_a_failure(tmp_path):
    summary = run_weekly(workbook=None, log_dir=tmp_path / "log", report_dir=tmp_path / "rep", use_hub=False)
    assert summary["status"] == "not_configured" and not (tmp_path / "log").exists()
    assert summary["steps"][0]["status"] == "skipped" and "KB_WORKBOOK" in summary["steps"][0]["message"]


def test_stale_kb_data_stops_the_run_unless_explicitly_allowed(tmp_path):
    kb = make_panel(extra_cities=60)
    stale_now = _now(kb, days=60)
    summary = _run(kb, tmp_path, now=stale_now)
    assert summary["status"] == "failed" and not (tmp_path / "log").exists()
    assert any(c["level"] == "error" and c["check"] == "kb_freshness" for c in summary["checks"])
    allowed = _run(kb, tmp_path, now=stale_now, allow_stale=True, candidate_names=["current"], targets=("sale",))
    assert allowed["status"] == "ok" and allowed["kind"] == "retrospective"


def test_a_hub_outage_is_told_apart_from_nothing_new(tmp_path):
    kb = make_panel(extra_cities=60)

    def down(endpoint, params):
        raise HubError("connection refused")

    outage = _run(kb, tmp_path / "a", use_hub=True, hub_getter=down, candidate_names=["current"], targets=("sale",))
    hub_step = next(s for s in outage["steps"] if s["name"] == "hub")
    assert outage["hub_code"] == "unavailable" and hub_step["status"] == "warning" and outage["status"] == "ok"  # the workbook alone is used, visibly
    assert "접근하지 못했습니다" in hub_step["message"]


def test_data_checks_flag_gaps_missing_latest_values_and_non_positive_prices():
    kb = make_panel(extra_cities=60)
    now = pd.Timestamp(_now(kb).date())
    assert not [c for c in check_data(kb, now) if c["level"] == "error"]
    gap = type(kb)(kb.sale.drop(kb.sale.index[-5]), kb.jeonse.drop(kb.jeonse.index[-5]), kb.sentiment, kb.hierarchy, "x", ())
    assert any(c["check"] == "kb_gaps" and c["level"] == "error" for c in check_data(gap, now))
    sale = kb.sale.copy()
    sale.iloc[-1, :30] = np.nan
    assert any(c["check"] == "latest_row_coverage" and c["level"] == "error" for c in check_data(type(kb)(sale, kb.jeonse, kb.sentiment, kb.hierarchy, "x", ()), now))
    jeonse = kb.jeonse.copy()
    jeonse.iloc[-1, 3] = 0.0
    assert any(c["check"] == "non_positive_prices" for c in check_data(type(kb)(kb.sale, jeonse, kb.sentiment, kb.hierarchy, "x", ()), now))


# ----------------------------------------------------------------------------- rates
def _daily(start, end, value, jump_to=None):
    dates = pd.date_range(start, end, freq="D")
    values = np.full(len(dates), value, dtype=float)
    if jump_to is not None:
        values[len(values) // 2 :] = jump_to
    return pd.DataFrame({"date": dates, "value": values})


def test_a_stale_series_is_reported_as_not_collected_not_as_unchanged():
    ref = pd.Timestamp("2026-12-14")
    result = refresh_rates(None, ref)
    st = result["status"]
    assert st["key_present"] is False and st["any_stale"] and st["base_rate"]["source"] == "snapshot"
    assert "수집되지 않음" in st["base_rate"]["message"] and "ECOS_API_KEY 없음" in st["base_rate"]["message"]
    assert st["base_rate"]["known_through"] < st["base_rate"]["reference_date"] and st["base_rate"]["last_change"] <= st["base_rate"]["known_through"]
    fresh = refresh_rates("KEY123", ref, fetch=lambda spec, key: _daily("2026-07-01", "2026-12-14", 3.0, jump_to=3.25 if spec.name == "cd91" else None))
    f = fresh["status"]
    assert f["all_from_ecos"] and not f["any_stale"] and f["base_rate"]["known_through"] == "2026-12-14"
    assert f["base_rate"]["last_change"] == f["base_rate"]["last_change"] and "정상 갱신" in f["base_rate"]["message"]
    unchanged = f["base_rate"]
    assert unchanged["lag_days"] == 0 and unchanged["stale"] is False  # unchanged for months, but collected up to the reference date: not stale


def test_rate_collection_errors_are_retried_scrubbed_and_fall_back_to_the_snapshot():
    calls, sleeps = [], []

    def broken(spec, key):
        calls.append(spec.name)
        raise requests.ConnectionError(f"HTTPSConnectionPool: https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/100000 timed out")

    out = refresh_rates("SECRET-KEY-42", pd.Timestamp("2026-12-14"), fetch=broken, retries=3, sleep=sleeps.append)
    dump = json.dumps(out["status"], ensure_ascii=False, default=str)
    assert "SECRET-KEY-42" not in dump and "***" in dump  # the key never reaches the status
    assert calls.count("base_rate") == 3 and sleeps == [2.0, 4.0, 2.0, 4.0]  # exponential backoff, no sleep after the last attempt
    assert out["status"]["base_rate"]["source"] == "snapshot" and out["status"]["any_stale"] and "수집 실패" in out["status"]["base_rate"]["message"]
    assert redact("a SECRET b", "SECRET") == "a *** b" and redact("a b", None) == "a b"


@pytest.mark.parametrize("bad, expect", [
    (pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2026-01-01"]), "value": [3.0, 3.0]}), "duplicate"),
    (_daily("2026-01-01", "2026-03-01", 350.0), "outside"),
    (pd.DataFrame(columns=["date", "value"]), "no data"),
])
def test_an_invalid_ecos_series_is_not_used(bad, expect):
    out = refresh_rates("K", pd.Timestamp("2026-12-14"), fetch=lambda spec, key: bad, retries=1)
    problems = out["status"]["base_rate"]["problems"]
    assert any(expect in p for p in problems) and out["status"]["base_rate"]["source"] == "snapshot"


def test_workbook_download_errors_do_not_leak_the_url_or_token(tmp_path):
    import kbforecast.weekly as W

    secret_url, token = "https://private.example/files/kb-secret-path.xlsx", "tok-ABC-123"

    class Boom:
        def __enter__(self):
            raise requests.ConnectionError(f"failed to reach {secret_url} with {token}")

        def __exit__(self, *a):
            return False

    original = W.requests.get
    W.requests.get = lambda *a, **k: Boom()
    try:
        with pytest.raises(RuntimeError) as err:
            fetch_workbook(secret_url, token, tmp_path / "w.xlsx", retries=2, sleep=lambda s: None)
    finally:
        W.requests.get = original
    assert secret_url not in str(err.value) and token not in str(err.value)


# ----------------------------------------------------------------------------- shared base predictions
def test_variants_that_share_base_predictions_equal_independent_runs():
    kb = make_panel(extra_cities=60)
    variants = {"current": {}, "off": {"drift_shrink": 0.0, "robust_intervals": False}, "centered": {"interval_floor_centered": True}}
    cache: dict = {}
    for target in ("sale", "jeonse"):
        model_kb = kb if target == "sale" else kb.swap_target()
        for name, overrides in variants.items():
            shared = _fit(model_kb, target=target, base_cache=cache, **overrides)
            alone = _fit(model_kb, target=target, **overrides)
            for h in alone.anchors:
                pd.testing.assert_frame_equal(shared.predictions[h], alone.predictions[h])
                pd.testing.assert_frame_equal(shared.baselines[h], alone.baselines[h])
            assert shared.settings == alone.settings
    n_fs = sum(1 for k in cache if k[0] == "fs")
    n_pred = sum(1 for k in cache if k[0] == "pred")
    assert n_fs == 2 and n_pred == 2 * len(KW["anchors"])  # one feature set per target and one base prediction per target and anchor, however many variants


def test_a_long_hub_extension_asks_for_a_new_baseline_workbook():
    kb = make_panel(extra_cities=60)
    now = pd.Timestamp(_now(kb).date())
    assert not [c for c in check_data(kb, now, hub_weeks=4) if c["check"] == "hub_extension_length"]
    warn = [c for c in check_data(kb, now, hub_weeks=14) if c["check"] == "hub_extension_length"]
    assert warn and warn[0]["level"] == "warn"
    err = [c for c in check_data(kb, now, hub_weeks=30) if c["check"] == "hub_extension_length"]
    assert err and err[0]["level"] == "error" and "교체" in err[0]["message"]
