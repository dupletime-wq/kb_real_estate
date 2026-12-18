import json

import numpy as np
import pandas as pd

from kbforecast.engine import EngineFit
from kbforecast.forecastlog import compare_variants, load_log, score_log, summarize, write_log
from tests.synthetic import make_panel


def _fit_at(kb, origin_pos: int, h_list=(4, 13)) -> EngineFit:
    """An EngineFit whose live-origin predictions are fixed numbers (no model fitted)."""
    price = np.log(kb.sale.iloc[: origin_pos + 1])
    origin = price.index[-1]
    index = pd.MultiIndex.from_product([[origin], price.columns], names=["date", "region"])
    preds, bases = {}, {}
    for h in h_list:
        preds[h] = pd.DataFrame({"y": np.nan, "pred": 0.01 * h, "pred_raw": 0.01 * h, "lo": -0.02, "hi": 0.05 * h}, index=index)
        bases[h] = pd.DataFrame({"rw": 0.0, "drift26": 0.005 * h}, index=index)
    return EngineFit(price, tuple(h_list), ["r1"], preds, bases, {}, kb.hierarchy, kb.fingerprint, origin, False, {"first_origin": "x"}, {})


def test_log_is_written_once_per_origin_and_data(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    path, _ = write_log(fit, kb, tmp_path)
    assert path is not None and path.exists()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["data_fingerprint"] == kb.fingerprint and meta["model_config"]["hash"] and "git_commit" in meta
    again, message = write_log(fit, kb, tmp_path)
    assert again is None and "이미" in message  # same origin, same data: nothing is overwritten
    revised = type(kb)(kb.sale, kb.jeonse, kb.sentiment, kb.hierarchy, kb.fingerprint + "+revised", kb.warnings)
    other, _ = write_log(fit, revised, tmp_path)
    assert other is not None and other != path  # revised data is a separate point-in-time record


def test_scoring_uses_only_matured_rows_with_observed_prices(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    write_log(fit, kb, tmp_path)
    log = load_log(tmp_path)
    region = log["region"].iloc[0]
    target = kb.sale.index[300] + pd.Timedelta(weeks=4)
    obs = kb.sale.notna()
    obs.loc[target, region] = False  # the 4-week-ahead price of this region was only a filled value
    masked = type(kb)(kb.sale, kb.jeonse, kb.sentiment, kb.hierarchy, kb.fingerprint, kb.warnings, {"sale": obs, "jeonse": kb.jeonse.notna()})
    scored = score_log(log, masked)
    row4 = scored[(scored["region"] == region) & (scored["horizon"] == 4)].iloc[0]
    assert np.isnan(row4["y"])  # not scored against a filled price
    other = scored[(scored["region"] != region) & (scored["horizon"] == 4)].iloc[0]
    assert np.isclose(other["y"], np.log(kb.sale.at[target, other["region"]]) - np.log(kb.sale.at[kb.sale.index[300], other["region"]]))
    early = _fit_at(kb, kb.sale.shape[0] - 3)  # origin 3 weeks before the end: the 4- and 13-week targets have not happened yet
    write_log(early, kb, tmp_path / "early")
    assert score_log(load_log(tmp_path / "early"), kb)["y"].isna().all()
    assert not summarize(scored, kb).empty


# ----------------------------------------------------------------------------- targets and variants (engine v8)
def _fit_variant(kb, origin_pos, pred_mult=1.0, hi_mult=1.0, settings=None, h_list=(4, 13)) -> EngineFit:
    fit = _fit_at(kb, origin_pos, h_list)
    for h in h_list:
        fit.predictions[h]["pred"] = 0.01 * h * pred_mult
        fit.predictions[h]["hi"] = 0.05 * h * hi_mult
    return EngineFit(fit.log_price, fit.anchors, fit.columns, fit.predictions, fit.baselines, fit.contributions, fit.hierarchy, fit.kb_fingerprint,
                     fit.last_date, fit.use_macro, settings or fit.settings, fit.overlay)


def test_two_model_versions_targets_and_configurations_on_one_origin_never_collide(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    paths = {
        (t, v): write_log(fit, kb, tmp_path, target=t, variant=v)[0]
        for t in ("sale", "jeonse") for v in ("v8", "v8-off")
    }
    assert all(p is not None for p in paths.values()) and len(set(paths.values())) == 4
    assert write_log(fit, kb, tmp_path, target="sale", variant="v8")[0] is None  # identical record: no-op
    changed = _fit_variant(kb, 300, settings={"first_origin": "x", "drift": {"shrink": 0.5}})
    again, _ = write_log(changed, kb, tmp_path, target="sale", variant="v8")
    assert again is not None and again not in paths.values()  # same variant label, different model configuration: a new record
    log = load_log(tmp_path)
    assert set(zip(log["target"], log["variant"])) == {("sale", "v8"), ("sale", "v8-off"), ("jeonse", "v8"), ("jeonse", "v8-off")}
    meta = json.loads(paths[("jeonse", "v8-off")].with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["target"] == "jeonse" and meta["variant"] == "v8-off"


def test_files_written_before_targets_and_variants_existed_are_still_read(tmp_path):
    kb = make_panel()
    legacy = pd.DataFrame({"origin": ["2026-09-21"] * 2, "region": ["서울특별시", "강남구"], "horizon": [4, 4], "pred": [0.01, 0.02], "pred_raw": [0.011, 0.021],
                           "lo": [-0.01, -0.01], "hi": [0.03, 0.04], "rw": [0.0, 0.0], "drift26": [0.004, 0.005]})
    legacy.to_csv(tmp_path / "2026-09-21_997d2bd351.csv", index=False)
    (tmp_path / "2026-09-21_997d2bd351.json").write_text(json.dumps({"model_config": {"engine_version": "v7"}}), encoding="utf-8")
    log = load_log(tmp_path)
    assert set(log["target"]) == {"sale"} and set(log["variant"]) == {"v7"}
    np.testing.assert_allclose(log["pred_model"], log["pred_raw"])
    write_log(_fit_at(kb, 300), kb, tmp_path, target="jeonse", variant="v8")
    mixed = load_log(tmp_path)  # old and new files load together
    assert set(mixed["target"]) == {"sale", "jeonse"} and {"v7", "v8"} <= set(mixed["variant"])


def test_jeonse_rows_are_scored_against_the_jeonse_index_and_its_observation_mask(tmp_path):
    kb = make_panel()
    fit = _fit_at(kb, 300)
    write_log(fit, kb, tmp_path, target="sale", variant="v8")
    write_log(fit, kb, tmp_path, target="jeonse", variant="v8")
    origin, target_date = kb.sale.index[300], kb.sale.index[300] + pd.Timedelta(weeks=4)
    region = "서울특별시"
    obs_jeonse = kb.jeonse.notna()
    obs_jeonse.loc[target_date, region] = False  # only the jeonse price of this region was a filled value
    masked = type(kb)(kb.sale, kb.jeonse, kb.sentiment, kb.hierarchy, kb.fingerprint, kb.warnings, {"sale": kb.sale.notna(), "jeonse": obs_jeonse})
    scored = score_log(load_log(tmp_path), masked)
    row = lambda t, r: scored[(scored["target"] == t) & (scored["region"] == r) & (scored["horizon"] == 4)].iloc[0]  # noqa: E731
    assert np.isclose(row("sale", region)["y"], np.log(kb.sale.at[target_date, region]) - np.log(kb.sale.at[origin, region]))
    assert np.isnan(row("jeonse", region)["y"])  # the jeonse mask applies to jeonse rows only
    other = "강남구"
    assert np.isclose(row("jeonse", other)["y"], np.log(kb.jeonse.at[target_date, other]) - np.log(kb.jeonse.at[origin, other]))
    assert not np.isclose(row("jeonse", other)["y"], row("sale", other)["y"])  # a different index, a different outcome
    summary = summarize(scored, kb)
    assert set(summary["target"]) == {"sale", "jeonse"} and {"MAE_pp", "model_MAE_pp", "interval_coverage", "interval_score90_pp"} <= set(summary.columns)


def test_paired_comparison_uses_identical_rows_and_reports_both_sides(tmp_path):
    kb = make_panel()
    write_log(_fit_variant(kb, 300), kb, tmp_path, target="jeonse", variant="v8-off")
    write_log(_fit_variant(kb, 300, pred_mult=0.5, hi_mult=0.5), kb, tmp_path, target="jeonse", variant="v8")
    write_log(_fit_variant(kb, 305), kb, tmp_path, target="jeonse", variant="v8-off")  # an origin only the base variant has: must be dropped
    scored = score_log(load_log(tmp_path), kb)
    paired = compare_variants(scored, kb, "v8-off", "v8")
    assert set(paired["target"]) == {"jeonse"} and (paired["origins"] == 1).all()
    y = scored[(scored["variant"] == "v8") & (scored["horizon"] == 4)].dropna(subset=["y"])
    all4 = paired[(paired["set"] == "전체") & (paired["horizon"] == 4)].iloc[0]
    assert all4["n"] == len(y)
    assert np.isclose(all4["MAE_base"], (0.04 - y["y"]).abs().mean() * 100) and np.isclose(all4["MAE_new"], (0.02 - y["y"]).abs().mean() * 100)
    assert np.isclose(all4["MAE_change_pct"], (all4["MAE_new"] / all4["MAE_base"] - 1) * 100)
    assert {"coverage_base", "coverage_new", "score_base", "score_new", "bias_base", "bias_new"} <= set(paired.columns)
    assert compare_variants(scored, kb, "v8-off", "nonexistent").empty


def test_a_zero_in_the_workbook_is_a_missing_price_not_minus_infinity(tmp_path):
    kb = make_panel()
    write_log(_fit_at(kb, 300), kb, tmp_path, target="jeonse", variant="v8")
    target_date = kb.sale.index[300] + pd.Timedelta(weeks=4)
    jeonse = kb.jeonse.copy()
    jeonse.loc[target_date, "서울특별시"] = 0.0  # the workbook has such zeros (and marks some of them as observed)
    zeroed = type(kb)(kb.sale, jeonse, kb.sentiment, kb.hierarchy, kb.fingerprint, kb.warnings, {"sale": kb.sale.notna(), "jeonse": jeonse.notna()})
    scored = score_log(load_log(tmp_path), zeroed)
    row = scored[(scored["region"] == "서울특별시") & (scored["horizon"] == 4)].iloc[0]
    assert np.isnan(row["y"]) and np.isfinite(scored["y"].dropna()).all()
