"""Tests for the pieces added after the long-horizon / jeonse backtest: sheet filter, interval floor and buffer, drift correction,
live-origin refit."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from kbforecast.drift import apply_drift_correction
from kbforecast.evaluation import WFConfig, walk_forward
from kbforecast.features import build_features, make_targets
from kbforecast.intervals import closed_abs_quantile, conformal_quantiles
from kbforecast.kb_panel import _is_model_sheet, seoul_region_keys
from kbforecast.xlsx_reader import read_workbook_rows
from tests.synthetic import make_panel


# ----------------------------------------------------------------------------- workbook sheet filter
def _tiny_workbook(sheets: dict[str, str]) -> bytes:
    """Minimal .xlsx: {sheet name: raw sheet XML}."""
    names = list(sheets)
    buf = BytesIO()
    with ZipFile(buf, "w") as zf:
        zf.writestr("xl/workbook.xml", '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                    + "".join(f'<sheet name="{n}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, n in enumerate(names)) + "</sheets></workbook>")
        zf.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    + "".join(f'<Relationship Id="rId{i + 1}" Target="worksheets/sheet{i + 1}.xml"/>' for i in range(len(names))) + "</Relationships>")
        for i, n in enumerate(names):
            zf.writestr(f"xl/worksheets/sheet{i + 1}.xml", sheets[n])
    return buf.getvalue()


def test_sheet_filter_never_parses_the_sheets_it_skips():
    good = '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>x</t></is></c></row></sheetData></worksheet>'
    data = _tiny_workbook({"3.매매지수": good, "1.매매증감": "<worksheet><not valid xml"})
    assert set(read_workbook_rows(data, _is_model_sheet)) == {"3.매매지수"}
    assert read_workbook_rows(data, _is_model_sheet)["3.매매지수"] == [{0: "x"}]
    with pytest.raises(Exception):  # without the filter the unused (here: corrupt) sheet is parsed
        read_workbook_rows(data)


def test_model_sheets_are_exactly_the_six_the_panel_needs():
    names = ["작업장", "요약", "1.매매증감", "2.전세증감", "3.매매지수", "4.전세지수", "5.매수우위", "6.매매거래활발", "7.전세수급", "8.전세거래활발"]
    assert [n for n in names if _is_model_sheet(n)] == ["3.매매지수", "4.전세지수", "5.매수우위", "6.매매거래활발", "7.전세수급", "8.전세거래활발"]


# ----------------------------------------------------------------------------- interval ingredients
def _labels(weeks: int = 80, regions: int = 12, seed: int = 0) -> tuple[pd.Series, pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-05", periods=weeks, freq="W-MON")
    idx = pd.MultiIndex.from_product([dates, [f"r{i}" for i in range(regions)]], names=["date", "region"])
    return pd.Series(rng.normal(0, 0.05, len(idx)), index=idx), dates


def test_closed_abs_quantile_uses_exactly_the_labels_closed_by_each_date():
    y, dates = _labels()
    h = 13
    q = closed_abs_quantile(y, h, dates, 0.9, min_rows=20)
    i = 50
    closed = y[y.index.get_level_values("date") <= dates[i - h]].abs()
    assert np.isclose(q.iloc[i], np.quantile(closed, 0.9))
    assert q.iloc[:h].isna().all()
    tampered = y.copy()
    tampered[tampered.index.get_level_values("date") > dates[i - h]] += 10.0  # labels still open at dates[i]
    assert np.isclose(closed_abs_quantile(tampered, h, dates, 0.9, min_rows=20).iloc[i], q.iloc[i])


def test_closed_abs_quantile_at_matches_the_full_series_and_ignores_unobserved_labels():
    y, dates = _labels()
    y.iloc[::7] = np.nan  # labels that are not actual observations
    full = closed_abs_quantile(y, 13, dates, min_rows=20)
    some = dates[[40, 60, 79]]
    part = closed_abs_quantile(y, 13, dates, at=some, min_rows=20)
    np.testing.assert_allclose(part.loc[some], full.loc[some])
    assert part.drop(some).isna().all()


def test_centered_quantile_measures_the_spread_around_the_closed_mean():
    y, dates = _labels(seed=2)
    y = y + 0.30  # a strong average return: the spread around zero is far larger than the spread around the mean
    h, i = 13, 50
    plain = closed_abs_quantile(y, h, dates, 0.9, min_rows=20).iloc[i]
    centred = closed_abs_quantile(y, h, dates, 0.9, min_rows=20, centered=True).iloc[i]
    closed = y[y.index.get_level_values("date") <= dates[i - h]]
    assert np.isclose(centred, np.quantile((closed - closed.mean()).abs(), 0.9))
    assert centred < 0.5 * plain
    tampered = y.copy()
    tampered[tampered.index.get_level_values("date") > dates[i - h]] += 10.0  # open labels must not move the mean either
    assert np.isclose(closed_abs_quantile(tampered, h, dates, 0.9, min_rows=20, centered=True).iloc[i], centred)


def test_half_width_floor_widens_narrow_intervals_and_leaves_uncalibrated_rows_alone():
    kb = make_panel()
    fs = build_features(kb)
    h = 13
    y = make_targets(fs.log_price, h)
    pred = pd.DataFrame({"y": y, "pred": y.groupby(level="region").transform("mean")}).dropna(subset=["pred"])
    scale = pd.Series(0.001, index=pred.index)  # absurdly narrow
    dates = fs.log_price.index
    plain = conformal_quantiles(pred, scale, h, dates, min_calib=50)
    floor = closed_abs_quantile(y, h, dates, 0.9)
    wide = conformal_quantiles(pred, scale, h, dates, min_calib=50, half_width_floor=floor)
    f = floor.reindex(wide.index.get_level_values("date")).to_numpy()
    ok = np.isfinite(plain["lo"].to_numpy()) & np.isfinite(f)
    assert ok.any()
    assert (wide["lo"].to_numpy()[ok] <= (wide["pred"].to_numpy() - f)[ok] + 1e-12).all()
    assert (wide["hi"].to_numpy()[ok] >= (wide["pred"].to_numpy() + f)[ok] - 1e-12).all()
    assert (wide["hi"] - wide["lo"]).to_numpy()[ok].mean() > (plain["hi"] - plain["lo"]).to_numpy()[ok].mean()
    assert wide["lo"].isna().equals(plain["lo"].isna())  # no interval is invented where calibration was not possible
    zero = conformal_quantiles(pred, scale, h, dates, min_calib=50, half_width_floor=pd.Series(0.0, index=dates))
    np.testing.assert_allclose(zero[["lo", "hi"]].to_numpy(), plain[["lo", "hi"]].to_numpy(), equal_nan=True)


# ----------------------------------------------------------------------------- drift correction
def test_drift_correction_shrinks_non_exempt_regions_only_and_skips_missing_means():
    dates = pd.date_range("2020-01-06", periods=3, freq="W-MON")
    idx = pd.MultiIndex.from_product([dates, ["서울특별시", "부산광역시"]], names=["date", "region"])
    pred = pd.DataFrame({"y": 0.0, "pred": [0.10, 0.10, 0.20, 0.20, 0.30, 0.30]}, index=idx)
    mean = pd.Series([0.08, 0.08, 0.06, 0.06, np.nan, np.nan], index=idx)
    out = apply_drift_correction(pred, mean, 0.5, exempt={"서울특별시"})
    np.testing.assert_allclose(out["pred"].to_numpy(), [0.10, 0.10 - 0.04, 0.20, 0.20 - 0.03, 0.30, 0.30])
    np.testing.assert_allclose(out["pred_model"].to_numpy(), pred["pred"].to_numpy())
    np.testing.assert_allclose(out["drift_adj"].to_numpy(), out["pred"].to_numpy() - out["pred_model"].to_numpy())
    assert (pred["pred"].to_numpy() == [0.10, 0.10, 0.20, 0.20, 0.30, 0.30]).all()  # the input frame is not modified


# ----------------------------------------------------------------------------- live origin
def test_live_origin_is_refit_on_every_closed_label_and_replaces_a_stale_grid_row():
    from kbforecast.engine import _append_live_origin

    kb = make_panel()
    fs = build_features(kb)
    h = 13
    cols = fs.groups["own"]
    cfg = WFConfig(horizon=h, first_origin="2013-01-07", eval_step=2, refit_every=52, min_train_rows=200)
    pred = walk_forward(fs, cols, lambda Xtr, ytr, Xp: np.zeros(len(Xp)), cfg)
    last = fs.log_price.index[-1]
    stale = pd.DataFrame({"y": np.nan, "pred": 999.0}, index=pd.MultiIndex.from_product([[last], fs.log_price.columns], names=["date", "region"]))
    pred = pd.concat([pred[pred.index.get_level_values("date") != last], stale]).sort_index()
    seen = []

    def spy(Xtr, ytr, Xp):
        seen.append(Xtr.index.get_level_values("date").max())
        return np.full(len(Xp), 0.123)

    out = _append_live_origin(fs, cols, spy, h, pred, cfg)
    live = out.xs(last, level="date")
    assert (live["pred"] == 0.123).all() and not out.index.duplicated().any()
    assert len(seen) == 1 and seen[0] == last - pd.Timedelta(weeks=h)  # the newest label that has closed by the latest week
    earlier = out.index.get_level_values("date") != last
    pd.testing.assert_frame_equal(out[earlier], pred[pred.index.get_level_values("date") != last])  # walk-forward rows untouched


# ----------------------------------------------------------------------------- engine wiring
def test_engine_jeonse_drift_and_long_horizon_intervals():
    from kbforecast.engine import fit_engine

    kb = make_panel(extra_cities=60)
    kw = dict(anchors=(13, 52), first_origin="2013-01-07", refit_every=52, eval_step=4)
    jeonse = fit_engine(kb, target="jeonse", **kw)
    sale = fit_engine(kb, **kw)
    seoul = seoul_region_keys(kb.hierarchy)
    p52, p13 = jeonse.predictions[52], jeonse.predictions[13]
    assert {"pred_model", "drift_adj"} <= set(p52.columns) and "drift_adj" not in p13.columns  # 13 weeks is left alone
    hm = jeonse.baselines[52]["hist_mean"].reindex(p52.index)
    is_seoul = p52.index.get_level_values("region").isin(seoul)
    np.testing.assert_allclose(p52["drift_adj"].to_numpy()[~is_seoul & hm.notna().to_numpy()], (-0.5 * hm).to_numpy()[~is_seoul & hm.notna().to_numpy()])
    assert (p52["drift_adj"].to_numpy()[is_seoul] == 0.0).all()
    assert jeonse.settings["drift"]["shrink"] == 0.5 and sale.settings["drift"] == {} and "drift_adj" not in sale.predictions[52].columns
    np.testing.assert_allclose(sale.predictions[52]["pred"].to_numpy(), p52["pred_model"].to_numpy())  # same model, only the correction differs

    # intervals: at 52 weeks no interval is narrower than +/- the 90th percentile of closed |52-week returns|; at 13 weeks nothing changed
    fs = build_features(kb)
    floor = closed_abs_quantile(make_targets(fs.log_price, 52), 52, fs.log_price.index)
    d = sale.predictions[52].dropna(subset=["lo", "hi"])
    f = floor.reindex(d.index.get_level_values("date")).to_numpy()
    assert len(d) and np.isfinite(f).all()
    assert (d["lo"].to_numpy() <= d["pred"].to_numpy() - f + 1e-12).all() and (d["hi"].to_numpy() >= d["pred"].to_numpy() + f - 1e-12).all()
    plain = fit_engine(kb, robust_intervals=False, **kw)
    pd.testing.assert_frame_equal(plain.predictions[13], sale.predictions[13])
    assert plain.settings["robust_intervals"] == {}
    assert sale.settings["robust_intervals"] == {"from_horizon": 52, "vol_buffer": 0.001, "floor_q90_multiple": 1.0, "floor_centered": False, "window_weeks": 260}
    assert ((d["hi"] - d["lo"]).mean() != (plain.predictions[52].dropna(subset=["lo"]).eval("hi - lo")).mean())

    # the two targets have separate interval settings, and the per-fit overrides reach the intervals
    centred = fit_engine(kb, interval_floor_centered=True, **kw)
    assert centred.settings["robust_intervals"]["floor_centered"] is True
    wide = fit_engine(kb, interval_floor=2.0, **kw)
    assert wide.settings["robust_intervals"]["floor_q90_multiple"] == 2.0
    both = wide.predictions[52].dropna(subset=["lo", "hi"])
    assert (both["hi"] - both["lo"]).mean() > (d["hi"] - d["lo"]).mean()
    assert jeonse.settings["robust_intervals"]["floor_q90_multiple"] == 1.0 and jeonse.settings["target"] == "jeonse"


# ----------------------------------------------------------------------------- regression against the v8 engine (PR #8, commit d511d4d)
def _golden(name: str) -> dict:
    import json
    from pathlib import Path

    return json.loads((Path(__file__).parent / "golden" / name).read_text(encoding="utf-8"))


def _check_against_golden(fit, golden: dict) -> None:
    for h, g in golden.items():
        df = fit.predictions[int(h)]
        live = df.xs(fit.last_date, level="date")
        assert len(df) == g["rows"] and int(df["y"].notna().sum()) == g["realised"] and int(df["lo"].notna().sum()) == g["interval_rows"]
        np.testing.assert_allclose([df["pred"].sum(), df["lo"].dropna().sum(), df["hi"].dropna().sum()], [g["pred_sum"], g["lo_sum"], g["hi_sum"]], rtol=1e-6, atol=1e-9)
        for column, key in (("pred", "live_pred"), ("lo", "live_lo"), ("hi", "live_hi")):
            for region, value in g[key].items():
                assert np.isclose(live.loc[region, column], value, rtol=1e-6, atol=1e-9), (h, column, region)


def test_target_sale_is_unchanged_from_the_v8_engine():
    """Golden values were produced by the unmodified v8 code (commit d511d4d) on this synthetic panel: the default call must not move."""
    from kbforecast.engine import fit_engine

    kb = make_panel(extra_cities=60)
    kw = dict(anchors=(13, 52, 104), first_origin="2013-01-07", refit_every=52, eval_step=4)
    golden = _golden("v8_synthetic_golden.json")
    _check_against_golden(fit_engine(kb, **kw), golden["sale"])
    _check_against_golden(fit_engine(kb.swap_target(), **kw), golden["jeonse"])  # a swapped panel through the default (sale) path


def test_target_jeonse_is_unchanged_from_the_v8_engine():
    from kbforecast.engine import fit_engine

    kb = make_panel(extra_cities=60)
    kw = dict(anchors=(13, 52, 104), first_origin="2013-01-07", refit_every=52, eval_step=4)
    golden = _golden("v8_synthetic_golden_target.json")
    _check_against_golden(fit_engine(kb, target="sale", **kw), golden["sale"])
    _check_against_golden(fit_engine(kb.swap_target(), target="jeonse", **kw), golden["jeonse"])  # drift correction and interval settings of v8


# ----------------------------------------------------------------------------- external feature hook
def test_extra_features_reach_the_models_the_spec_and_the_cache_key_and_are_off_by_default():
    from kbforecast.engine import fit_engine, model_spec
    from kbforecast.hashing import canonical_hash

    kb = make_panel(extra_cities=60)
    kw = dict(anchors=(13,), first_origin="2013-01-07", refit_every=52, eval_step=4)
    base = fit_engine(kb, **kw)
    assert base.settings["external_features"] == [] and not any(c.startswith("ext_") for c in base.columns)
    fs = build_features(kb)
    rng = np.random.default_rng(0)
    signal = pd.DataFrame({"ext_signal": (fs.X["r8"].fillna(0) * 5 + rng.normal(0, 0.01, len(fs.X))).to_numpy()}, index=fs.X.index)  # informative by construction
    cache: dict = {}
    with_ext = fit_engine(kb, extra_features=signal, extra_transform={"name": "unit-test", "lag_days": 0}, base_cache=cache, **kw)
    assert "ext_signal" in with_ext.columns and with_ext.settings["external_features"] == ["ext_signal"]
    assert not np.allclose(with_ext.predictions[13]["pred"].to_numpy(), base.predictions[13]["pred"].to_numpy())  # the column changes the forecast
    assert canonical_hash(model_spec(with_ext)) != canonical_hash(model_spec(base))
    other = fit_engine(kb, extra_features=signal * 2, extra_transform={"name": "unit-test", "lag_days": 0}, base_cache=cache, **kw)
    assert other.settings["external_features"] == with_ext.settings["external_features"]  # same names ...
    assert sum(1 for k in cache if k[0] == "pred") == 2  # ... different values (scaled): a different cache entry, never a stale reuse
    with pytest.raises(ValueError):
        fit_engine(kb, extra_features=pd.DataFrame({"r1": 0.0}, index=fs.X.index), **kw)
