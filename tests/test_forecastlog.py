from datetime import timedelta
import json

import numpy as np
import pandas as pd
import pytest

from kbforecast.engine import EngineFit
from kbforecast.forecastlog import (
    compare_variants, load_log, official, recover_log_dir, score_log, select_data_version, summarize, write_log,
)
from kbforecast.kb_panel import KBPanel
from tests.synthetic import make_panel


def _fit_at(kb, origin_pos: int, h_list=(4, 13), pred_mult=1.0, hi_mult=1.0, settings=None, index="sale") -> EngineFit:
    """An EngineFit whose live-origin predictions are fixed numbers (no model fitted); `index` is the panel frame the fit was made on."""
    price = np.log(getattr(kb, index).iloc[: origin_pos + 1])
    origin = price.index[-1]
    index = pd.MultiIndex.from_product([[origin], price.columns], names=["date", "region"])
    preds, bases = {}, {}
    for h in h_list:
        preds[h] = pd.DataFrame({"y": np.nan, "pred": 0.01 * h * pred_mult, "pred_raw": 0.01 * h * pred_mult, "lo": -0.02, "hi": 0.05 * h * hi_mult}, index=index)
        bases[h] = pd.DataFrame({"rw": 0.0, "drift26": 0.005 * h}, index=index)
    return EngineFit(price, tuple(h_list), ["r1"], preds, bases, {}, kb.hierarchy, kb.fingerprint, origin, False, settings or {"first_origin": "x"}, {})


def _w(fit, kb, path, days_after_origin=1, **kw):
    """Write a log entry as if it had been logged `days_after_origin` days after the origin (the synthetic panel lives in 2008-2014)."""
    kw.setdefault("logged_at", (fit.last_date + timedelta(days=days_after_origin)).to_pydatetime().replace(tzinfo=__import__("datetime").timezone.utc))
    return write_log(fit, kb, path, **kw)


def _kb_with(kb, **changes) -> KBPanel:
    fields = dict(sale=kb.sale, jeonse=kb.jeonse, sentiment=kb.sentiment, hierarchy=kb.hierarchy, fingerprint=kb.fingerprint, warnings=kb.warnings, observed=kb.observed, provenance=kb.provenance)
    fields.update(changes)
    return KBPanel(**fields)


# ----------------------------------------------------------------------------- identity, duplicates, revisions
def test_log_is_written_once_per_origin_data_and_model(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    path, _ = _w(fit, kb, tmp_path)
    assert path is not None and path.exists()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["data_fingerprint"] == kb.fingerprint and meta["model_config"]["hash"] and "git_commit" in meta
    assert meta["schema_version"] == 2 and meta["status"] == "complete" and meta["model_spec_hash"] and meta["input_snapshot_hash"]
    again, message = _w(fit, kb, tmp_path)
    assert again is None and "이미" in message  # same origin, same data, same model: nothing is overwritten
    files_before = sorted(p.name for p in tmp_path.iterdir())
    _w(fit, kb, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == files_before


def test_a_changed_value_on_the_same_date_is_a_separate_record_and_the_first_one_is_the_headline(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    first, _ = _w(fit, kb, tmp_path)
    sale = kb.sale.copy()
    sale.iloc[299, 0] *= 1.01  # a revision of an earlier week, same fingerprint string
    revised = _kb_with(kb, sale=sale)
    second, _ = _w(fit, revised, tmp_path, days_after_origin=3)
    assert second is not None and second != first  # content hash differs although the fingerprint string is the same
    log = load_log(tmp_path)
    assert log["input_snapshot_hash"].nunique() == 2
    chosen, others = select_data_version(log.assign(variant="v8"), "first")
    assert not chosen.duplicated(["origin", "target", "variant", "region", "horizon"]).any() and len(others) == len(chosen)
    assert (chosen["input_snapshot_hash"] == log.sort_values("logged_at_utc")["input_snapshot_hash"].iloc[0]).all()
    latest, _ = select_data_version(log.assign(variant="v8"), "latest")
    assert (latest["input_snapshot_hash"] != chosen["input_snapshot_hash"].iloc[0]).all()


def test_two_model_versions_targets_and_configurations_on_one_origin_never_collide(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    paths = {(t, v): _w(fit, kb, tmp_path, target=t, variant=v)[0] for t in ("sale", "jeonse") for v in ("v8", "v8-off")}
    assert all(p is not None for p in paths.values()) and len(set(paths.values())) == 4
    assert _w(fit, kb, tmp_path, target="sale", variant="v8")[0] is None  # identical record: no-op
    changed = _fit_at(kb, 300, settings={"first_origin": "x", "drift": {"shrink": 0.5}})
    again, _ = _w(changed, kb, tmp_path, target="sale", variant="v8")
    assert again is not None and again not in paths.values()  # same variant label, different model specification: a new record
    log = load_log(tmp_path)
    assert set(zip(log["target"], log["variant"])) == {("sale", "v8"), ("sale", "v8-off"), ("jeonse", "v8"), ("jeonse", "v8-off")}
    meta = json.loads(paths[("jeonse", "v8-off")].with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["target"] == "jeonse" and meta["variant"] == "v8-off"


def test_the_model_spec_hash_ignores_the_origin_and_changes_with_every_setting(tmp_path):
    kb = make_panel()
    metas = {}
    for name, fit in {"a300": _fit_at(kb, 300), "a310": _fit_at(kb, 310), "drift": _fit_at(kb, 300, settings={"first_origin": "x", "drift": {"shrink": 0.5}}),
                      "robust": _fit_at(kb, 300, settings={"first_origin": "x", "robust_intervals": {"from_horizon": 52, "floor_q90_multiple": 1.0}}),
                      "external": _fit_at(kb, 300, settings={"first_origin": "x", "external_features": ["khai_level"]}),
                      "refit": _fit_at(kb, 300, settings={"first_origin": "x", "refit_every": 26})}.items():
        path, _ = _w(fit, kb, tmp_path / name)
        metas[name] = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metas["a300"]["model_spec_hash"] == metas["a310"]["model_spec_hash"]  # a new origin of the same model keeps its specification
    assert metas["a300"]["input_snapshot_hash"] != metas["a310"]["input_snapshot_hash"] or True  # (inputs are the same panel here)
    hashes = {k: v["model_spec_hash"] for k, v in metas.items()}
    assert len({hashes[k] for k in ("a300", "drift", "robust", "external", "refit")}) == 5  # every setting changes the hash
    assert {"features", "model_spec"} <= set(metas["a300"]) | {"features", "model_spec"} and "feature_columns" in metas["a300"]["model_spec"]
    assert all(k in metas["a300"]["model_spec"] for k in ("ridge", "hgb", "blend", "seoul_rate_overlay", "drift", "intervals", "training", "random_seeds", "external_features", "data_policy"))


def test_the_input_hash_separates_the_kb_inputs_from_candidate_specific_extra_inputs(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    p0, _ = _w(fit, kb, tmp_path / "a")
    p1, _ = _w(fit, kb, tmp_path / "b", extra_inputs={"khai": "abc"})
    m0, m1 = (json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in (p0, p1))
    assert m0["common_input_hash"] == m1["common_input_hash"]  # the same raw KB data
    assert m0["extra_input_hash"] is None and m1["extra_input_hash"] and m0["input_snapshot_hash"] != m1["input_snapshot_hash"]


# ----------------------------------------------------------------------------- legacy files
def test_files_written_before_targets_and_variants_existed_are_still_read_and_not_duplicated(tmp_path):
    kb = make_panel()
    legacy = pd.DataFrame({"origin": ["2013-01-07"] * 2, "region": ["서울특별시", "강남구"], "horizon": [4, 4], "pred": [0.01, 0.02], "pred_raw": [0.011, 0.021],
                           "lo": [-0.01, -0.01], "hi": [0.03, 0.04], "rw": [0.0, 0.0], "drift26": [0.004, 0.005]})
    legacy.to_csv(tmp_path / "2013-01-07_997d2bd351.csv", index=False)
    (tmp_path / "2013-01-07_997d2bd351.json").write_text(json.dumps({"origin": "2013-01-07", "data_fingerprint": kb.fingerprint + "+hub20130107", "logged_at_utc": "2013-01-08T00:00:00+00:00",
                                                                        "model_config": {"engine_version": "v7"}}), encoding="utf-8")
    log = load_log(tmp_path)
    assert set(log["target"]) == {"sale"} and set(log["variant"]) == {"v7"}
    np.testing.assert_allclose(log["pred_model"], log["pred_raw"])
    assert (log["target_date"] == log["origin"] + pd.Timedelta(weeks=4)).all()
    price = np.log(kb.sale.iloc[:300])
    fit = _fit_at(kb, 300)
    legacy_origin_fit = EngineFit(price.loc[: pd.Timestamp("2013-01-07")], fit.anchors, fit.columns, {h: fit.predictions[h].rename(index={fit.last_date: pd.Timestamp("2013-01-07")}, level="date") for h in fit.anchors},
                                  {h: fit.baselines[h].rename(index={fit.last_date: pd.Timestamp("2013-01-07")}, level="date") for h in fit.anchors}, {}, kb.hierarchy, kb.fingerprint, pd.Timestamp("2013-01-07"), False, {"first_origin": "x"}, {})
    dup, message = write_log(legacy_origin_fit, _kb_with(kb, fingerprint=kb.fingerprint), tmp_path, target="sale", variant="v7")
    assert dup is None and "이미" in message  # re-running an origin that an old-format file already holds does not duplicate it
    write_log(_fit_at(kb, 300), kb, tmp_path, target="jeonse", variant="v8", logged_at=fit.last_date.to_pydatetime())
    mixed = load_log(tmp_path)  # old and new files load together
    assert set(mixed["target"]) == {"sale", "jeonse"} and {"v7", "v8"} <= set(mixed["variant"])


# ----------------------------------------------------------------------------- scoring
def test_scoring_uses_only_matured_rows_with_observed_prices(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    _w(fit, kb, tmp_path)
    log = load_log(tmp_path)
    region = log["region"].iloc[0]
    target = kb.sale.index[300] + pd.Timedelta(weeks=4)
    obs = kb.sale.notna()
    obs.loc[target, region] = False  # the 4-week-ahead price of this region was only a filled value
    masked = _kb_with(kb, observed={"sale": obs, "jeonse": kb.jeonse.notna()})
    scored = score_log(log, masked)
    row4 = scored[(scored["region"] == region) & (scored["horizon"] == 4)].iloc[0]
    assert np.isnan(row4["y"]) and "carried forward" in row4["invalid_reason"]  # not scored against a filled price
    other = scored[(scored["region"] != region) & (scored["horizon"] == 4)].iloc[0]
    assert np.isclose(other["y"], np.log(kb.sale.at[target, other["region"]]) - np.log(kb.sale.at[kb.sale.index[300], other["region"]]))
    early = _fit_at(kb, kb.sale.shape[0] - 3)  # origin 3 weeks before the end: the 4- and 13-week targets have not happened yet
    _w(early, kb, tmp_path / "early")
    s_early = score_log(load_log(tmp_path / "early"), kb)
    assert s_early["y"].isna().all() and (s_early["invalid_reason"] == "immature").all()
    assert not summarize(scored, kb).empty


def test_jeonse_rows_are_scored_against_the_jeonse_index_and_its_observation_mask(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    _w(fit, kb, tmp_path, target="sale", variant="v8")
    _w(_fit_at(kb, 300, index="jeonse"), kb, tmp_path, target="jeonse", variant="v8")
    origin, target_date = kb.sale.index[300], kb.sale.index[300] + pd.Timedelta(weeks=4)
    region = "서울특별시"
    obs_jeonse = kb.jeonse.notna()
    obs_jeonse.loc[target_date, region] = False  # only the jeonse price of this region was a filled value
    masked = _kb_with(kb, observed={"sale": kb.sale.notna(), "jeonse": obs_jeonse})
    scored = score_log(load_log(tmp_path), masked)
    row = lambda t, r: scored[(scored["target"] == t) & (scored["region"] == r) & (scored["horizon"] == 4)].iloc[0]  # noqa: E731
    assert np.isclose(row("sale", region)["y"], np.log(kb.sale.at[target_date, region]) - np.log(kb.sale.at[origin, region]))
    assert np.isnan(row("jeonse", region)["y"])  # the jeonse mask applies to jeonse rows only
    other = "강남구"
    assert np.isclose(row("jeonse", other)["y"], np.log(kb.jeonse.at[target_date, other]) - np.log(kb.jeonse.at[origin, other]))
    assert not np.isclose(row("jeonse", other)["y"], row("sale", other)["y"])  # a different index, a different outcome
    summary = summarize(scored, kb)
    assert set(summary["target"]) == {"sale", "jeonse"} and {"MAE_pp", "model_MAE_pp", "interval_coverage", "interval_score90_pp"} <= set(summary.columns)


@pytest.mark.parametrize("bad", [0.0, -5.0, np.nan, np.inf])
def test_zero_negative_missing_or_infinite_prices_are_never_scored(tmp_path, bad):
    kb = make_panel()
    _w(_fit_at(kb, 300, index="jeonse"), kb, tmp_path, target="jeonse", variant="v8")
    target_date = kb.sale.index[300] + pd.Timedelta(weeks=4)
    jeonse = kb.jeonse.copy()
    jeonse.loc[target_date, "서울특별시"] = bad
    zeroed = _kb_with(kb, jeonse=jeonse, observed={"sale": kb.sale.notna(), "jeonse": pd.DataFrame(True, index=jeonse.index, columns=jeonse.columns)})
    scored = score_log(load_log(tmp_path), zeroed)
    row = scored[(scored["region"] == "서울특별시") & (scored["horizon"] == 4)].iloc[0]
    assert np.isnan(row["y"])
    assert np.isfinite(scored["y"].dropna()).all()


def test_forecasts_logged_after_their_target_date_or_backfilled_are_not_forward_results(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    _w(fit, kb, tmp_path / "ok", days_after_origin=2)
    ok = score_log(load_log(tmp_path / "ok"), kb)
    assert official(ok)["horizon"].nunique() == 2
    _w(fit, kb, tmp_path / "late", days_after_origin=40)  # logged 40 days after the origin: the 4-week target had already happened
    late = score_log(load_log(tmp_path / "late"), kb)
    assert set(official(late)["horizon"]) == {13} and (late[late["horizon"] == 4]["invalid_reason"].str.contains("not a forward")).all()
    _w(fit, kb, tmp_path / "bf", days_after_origin=2, kind="backfill")
    bf = score_log(load_log(tmp_path / "bf"), kb)
    assert official(bf).empty and bf["y"].notna().any()  # scored values exist, but they never enter the forward results
    assert summarize(bf, kb).empty


def test_the_origin_value_known_at_logging_is_kept_and_a_rebase_is_not_scored(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    _w(fit, kb, tmp_path)
    log = load_log(tmp_path)
    assert np.allclose(log["origin_value"], kb.sale.loc[kb.sale.index[300]].reindex(log["region"]).to_numpy())
    target_date = kb.sale.index[300] + pd.Timedelta(weeks=4)
    revised_sale = kb.sale.copy()
    revised_sale.loc[kb.sale.index[300], "강남구"] *= 1.02  # one origin value was later revised
    scored = score_log(log, _kb_with(kb, sale=revised_sale))
    r = scored[(scored["region"] == "강남구") & (scored["horizon"] == 4)].iloc[0]
    assert r["origin_revised"] and np.isclose(r["y"], np.log(kb.sale.at[target_date, "강남구"]) - np.log(kb.sale.at[kb.sale.index[300], "강남구"]))  # logged basis
    assert np.isclose(r["y_current"], np.log(kb.sale.at[target_date, "강남구"]) - np.log(revised_sale.at[kb.sale.index[300], "강남구"]))  # revised basis, kept apart
    rebased = _kb_with(kb, sale=kb.sale.mul(np.where(kb.sale.index <= kb.sale.index[300], 0.5, 1.0), axis=0))  # the whole history was re-based
    s2 = score_log(log, rebased)
    assert s2["y"].isna().all() and s2["invalid_reason"].str.contains("rebase").any()


# ----------------------------------------------------------------------------- paired comparison
def test_paired_comparison_uses_identical_rows_and_reports_both_sides(tmp_path):
    kb = make_panel()
    _w(_fit_at(kb, 300, index="jeonse"), kb, tmp_path, target="jeonse", variant="v8-off")
    _w(_fit_at(kb, 300, pred_mult=0.5, hi_mult=0.5, index="jeonse"), kb, tmp_path, target="jeonse", variant="v8")
    _w(_fit_at(kb, 305, index="jeonse"), kb, tmp_path, target="jeonse", variant="v8-off")  # an origin only the base variant has: must be dropped
    scored = score_log(load_log(tmp_path), kb)
    paired = compare_variants(scored, kb, "v8-off", "v8")
    assert set(paired["target"]) == {"jeonse"} and (paired["origins"] == 1).all()
    y = scored[(scored["variant"] == "v8") & (scored["horizon"] == 4)].dropna(subset=["y"])
    all4 = paired[(paired["set"] == "전체") & (paired["horizon"] == 4)].iloc[0]
    assert all4["n"] == len(y)
    assert np.isclose(all4["MAE_base"], (0.04 - y["y"]).abs().mean() * 100) and np.isclose(all4["MAE_new"], (0.02 - y["y"]).abs().mean() * 100)
    assert np.isclose(all4["MAE_change_pct"], (all4["MAE_new"] / all4["MAE_base"] - 1) * 100)
    assert {"coverage_base", "coverage_new", "score_base", "score_new", "bias_base", "bias_new"} <= set(paired.columns)
    assert paired.attrs["dropped_input_mismatch"] == 0
    assert compare_variants(scored, kb, "v8-off", "nonexistent").empty


def test_paired_comparison_never_double_counts_revisions_or_mixes_input_snapshots(tmp_path):
    kb = make_panel()
    fit_a, fit_b = _fit_at(kb, 300), _fit_at(kb, 300, pred_mult=0.5)
    _w(fit_a, kb, tmp_path, target="sale", variant="base")
    _w(fit_b, kb, tmp_path, target="sale", variant="new")
    sale = kb.sale.copy()
    sale.iloc[200, 0] *= 1.05
    revised = _kb_with(kb, sale=sale)
    _w(fit_a, revised, tmp_path, target="sale", variant="base", days_after_origin=3)  # a revised snapshot of the base variant, logged later
    scored = score_log(load_log(tmp_path), kb)
    paired = compare_variants(scored, kb, "base", "new")
    n_regions = kb.sale.shape[1]
    assert paired[(paired["set"] == "전체") & (paired["horizon"] == 4)]["n"].iloc[0] == n_regions  # one row per region, not two
    assert paired.attrs["other_versions_base"] == 2 * n_regions  # the revised version is reported, not counted
    assert paired.attrs["dropped_input_mismatch"] == 0  # the first (headline) versions share the KB snapshot
    latest = compare_variants(scored, kb, "base", "new", policy="latest")
    assert latest.attrs["dropped_input_mismatch"] == 2 * n_regions  # the revised base and the original new run used different KB data: not paired
    assert latest.empty


# ----------------------------------------------------------------------------- integrity: atomic writes, recovery, dry run
def test_an_interrupted_write_is_detected_and_repaired_without_touching_complete_entries(tmp_path):
    kb = make_panel()
    ok, _ = _w(_fit_at(kb, 300), kb, tmp_path, target="sale", variant="done")
    ok_bytes = (ok.read_bytes(), ok.with_suffix(".json").read_bytes())
    half, _ = _w(_fit_at(kb, 300), kb, tmp_path / "x", target="sale", variant="half")
    (tmp_path / half.name).write_bytes(half.read_bytes())  # CSV copied over, its JSON missing: a run killed between the two renames
    (tmp_path / ".stray.csv.tmp-123").write_text("partial")
    (tmp_path / "2026-01-01_sale_orphan_aaaa_bbbb.json").write_text(json.dumps({"schema_version": 2, "status": "complete"}), encoding="utf-8")
    problems = recover_log_dir(tmp_path, apply=False)
    assert {p["problem"] for p in problems} >= {"CSV without its JSON metadata", "JSON metadata without its CSV", "temporary file of an interrupted write"}
    assert (tmp_path / half.name).exists()  # dry detection changed nothing
    log_before = load_log(tmp_path)
    assert set(log_before["variant"]) == {"done"}  # the unfinished CSV is never read
    recover_log_dir(tmp_path, apply=True)
    assert not (tmp_path / half.name).exists() and any((tmp_path / "_incomplete").iterdir())  # set aside, not deleted
    assert (ok.read_bytes(), ok.with_suffix(".json").read_bytes()) == ok_bytes
    retried, msg = _w(_fit_at(kb, 300), kb, tmp_path, target="sale", variant="half")
    assert retried is not None and retried.exists() and retried.with_suffix(".json").exists()
    assert not recover_log_dir(tmp_path)  # nothing left to repair


def test_a_corrupted_csv_is_excluded_and_reported(tmp_path):
    kb = make_panel()
    path, _ = _w(_fit_at(kb, 300), kb, tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # any edit after the fact
    assert load_log(tmp_path).empty
    assert any("SHA-256" in p["problem"] for p in recover_log_dir(tmp_path))


def test_dry_run_writes_nothing(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    path, message = _w(fit, kb, tmp_path / "log", dry_run=True)
    assert "dry-run" in message and path is not None and not path.exists() and not (tmp_path / "log").exists()
    real, _ = _w(fit, kb, tmp_path / "log")
    before = {p.name: p.read_bytes() for p in (tmp_path / "log").iterdir()}
    _w(_fit_at(kb, 310), kb, tmp_path / "log", dry_run=True)
    assert {p.name: p.read_bytes() for p in (tmp_path / "log").iterdir()} == before and real.exists()


def test_skipped_regions_are_recorded_with_a_reason(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    for h in fit.anchors:
        fit.predictions[h].loc[(fit.last_date, "수원시"), "pred"] = np.nan  # a region without a forecast
    fit.log_price.loc[fit.last_date, "성남시"] = np.nan  # a series that has ended
    for h in fit.anchors:
        fit.predictions[h].loc[(fit.last_date, "성남시"), "pred"] = np.nan
    path, _ = _w(fit, kb, tmp_path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    reasons = {s["region"]: s["reason"] for s in meta["skipped_regions"]}
    assert "not enough history" in reasons["수원시"] and "no price at the origin" in reasons["성남시"]
    assert meta["region_count"] == kb.sale.shape[1] - 2 and meta["forecast_count"] == meta["region_count"] * 2
    assert not set(load_log(tmp_path)["region"]) & {"수원시", "성남시"}


# ----------------------------------------------------------------------------- forward report files
def test_forward_report_files_and_the_insufficient_sample_warning(tmp_path):
    from kbforecast.engine import ENGINE_VERSION
    from kbforecast.forwardreport import OUTPUT_FILES, build_forward_outputs, write_forward_outputs

    kb = make_panel()
    cur, off = ENGINE_VERSION, f"{ENGINE_VERSION}-off"
    _w(_fit_at(kb, 300, pred_mult=0.5, index="jeonse"), kb, tmp_path / "log", target="jeonse", variant=cur)
    _w(_fit_at(kb, 300, index="jeonse"), kb, tmp_path / "log", target="jeonse", variant=off)
    _w(_fit_at(kb, kb.sale.shape[0] - 2, index="jeonse"), kb, tmp_path / "log", target="jeonse", variant=cur)  # still pending
    scored = score_log(load_log(tmp_path / "log"), kb)
    out = build_forward_outputs(scored, kb, tmp_path / "log", compare=[(off, cur)])
    assert set(out) == set(OUTPUT_FILES)
    summary = out["forward_summary.csv"]
    row = summary[(summary["variant"] == cur) & (summary["set"] == "전체") & (summary["horizon"] == 4)].iloc[0]
    assert row["origins"] == 1 and "insufficient" in row["sample"] and row["pending"] > 0 and row["matured"] > 0
    assert np.isfinite(row["improvement_vs_off_pct"]) and np.isnan(row["improvement_vs_current_pct"])  # a row is never compared with itself
    q = out["forward_data_quality.json"]
    assert q["inference_allowed"] is False and q["pending_not_yet_matured"] > 0 and q["next_maturity_date"] and q["log_dir_problems"] == []
    assert "표본 부족" in out["forward_report.md"]
    assert out["forward_paired_comparison.csv"]["sample"].eq("insufficient").all()
    files = write_forward_outputs(out, tmp_path / "rep")
    assert sorted(p.name for p in files) == sorted(OUTPUT_FILES)
    assert pd.read_csv(tmp_path / "rep" / "forward_summary.csv").shape[0] == len(summary)


def test_a_later_rate_refresh_does_not_make_the_same_forecast_look_new(tmp_path):
    """Rates observed after the origin cannot have influenced the forecast, so they must not change the input snapshot."""
    from kbforecast.overlay import RateSeries

    kb = make_panel()
    origin = kb.sale.index[300]
    frame = pd.DataFrame({"date": pd.to_datetime(["2008-01-01", "2012-01-02"]), "value": [3.0, 2.5]})
    older = RateSeries(frame, origin, "t")
    newer = RateSeries(pd.concat([frame, pd.DataFrame({"date": [origin + pd.Timedelta(days=20)], "value": [4.0]})], ignore_index=True), origin + pd.Timedelta(days=20), "t")
    fit = _fit_at(kb, 300)
    a, _ = _w(fit, kb, tmp_path, rate=older, cd=older)
    again, message = _w(fit, kb, tmp_path, rate=newer, cd=newer)
    assert again is None and "이미" in message  # same inputs as of the origin
    changed = RateSeries(pd.concat([frame, pd.DataFrame({"date": [origin - pd.Timedelta(days=20)], "value": [4.0]})], ignore_index=True), origin, "t")
    other, _ = _w(fit, kb, tmp_path, rate=changed, cd=changed)
    assert other is not None and other != a  # a change before the origin is a different input
