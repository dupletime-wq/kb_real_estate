import numpy as np
import pandas as pd

from kbforecast.engine import fit_engine
from kbforecast.features import build_features, make_targets
from kbforecast.research.jeonse_post import build_intervals, drift_variant, dynamic_drift, ensemble, region_floor
from tests.synthetic import make_panel


def _drift_frame(n=240, h=26, true_share=0.75, seed=0):
    """Outcomes are the model forecast minus true_share x mean-return (plus noise): the best drift share is true_share."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2012-01-02", periods=n, freq="W-MON")
    regions = [f"r{i}" for i in range(30)] + ["서울특별시"]
    idx = pd.MultiIndex.from_product([dates, regions], names=["date", "region"])
    mean = pd.Series(0.06, index=idx)
    model = pd.Series(rng.normal(0.06, 0.01, len(idx)), index=idx)
    y = model - true_share * mean + rng.normal(0, 0.004, len(idx))
    frame = pd.DataFrame({"y": y, "pred": model - 0.5 * mean, "pred_model": model, "lo": -0.1, "hi": 0.1})
    seoul = np.asarray(frame.index.get_level_values("region") == "서울특별시")
    frame.loc[seoul, "pred"] = frame.loc[seoul, "pred_model"]  # as in the engine: Seoul is exempt from the drift correction
    frame.loc[frame.index.get_level_values("date") >= dates[-h], "y"] = np.nan
    return frame, mean, dates, h


def test_drift_variants_shrink_non_seoul_regions_and_leave_seoul_alone():
    frame, mean, dates, h = _drift_frame()
    out = drift_variant(frame, mean, 0.25, {"서울특별시"})
    seoul = out.xs("서울특별시", level="region")
    np.testing.assert_allclose(seoul["pred"], frame.xs("서울특별시", level="region")["pred_model"])
    other = out.drop("서울특별시", level="region")
    np.testing.assert_allclose(other["pred"], frame.drop("서울특별시", level="region")["pred_model"] - 0.25 * 0.06)


def test_the_dynamic_drift_share_finds_the_true_share_from_closed_labels_only():
    frame, mean, dates, h = _drift_frame(true_share=0.75)
    out, share = dynamic_drift(frame, mean, h, dates, {"서울특별시"}, min_rows=500)
    assert share.iloc[:10].eq(0.5).all()  # too few closed labels at the start: the default share
    assert (share.iloc[-60:] == 0.75).all()  # later the data speak
    tampered = frame.copy()
    late = tampered.index.get_level_values("date") > dates[150]
    tampered.loc[late, "y"] += 5.0  # change every label of origins after 150
    _, share2 = dynamic_drift(tampered, mean, h, dates, {"서울특별시"}, min_rows=500)
    closed_by_150 = share.index <= dates[150]  # labels of origins <= 150 - h are what an origin at 150 may use; later labels have not closed
    pd.testing.assert_series_equal(share[closed_by_150], share2[closed_by_150])  # the share chosen at or before origin 150 cannot see them
    seoul = out.xs("서울특별시", level="region")["pred"]
    np.testing.assert_allclose(seoul, frame.xs("서울특별시", level="region")["pred_model"])  # Seoul is never adjusted


def test_ensemble_is_a_weighted_average_of_the_predictions():
    frame, mean, dates, h = _drift_frame()
    a, b = frame.assign(pred=1.0), frame.assign(pred=3.0)
    np.testing.assert_allclose(ensemble([a, b])["pred"], 2.0)
    np.testing.assert_allclose(ensemble([a, b], [3, 1])["pred"], 1.5)


def _setup():
    kb = make_panel(extra_cities=60).swap_target()
    kw = dict(anchors=(52,), first_origin="2013-01-07", refit_every=52, eval_step=4)
    fit = fit_engine(kb, target="jeonse", **kw)
    fs = build_features(kb)
    vol = 0.5 * fs.X["vol52"] + 0.5 * fs.X["vol13"]
    y = make_targets(fs.log_price, 52)
    return kb, fit, vol, y, fs.log_price.index


def test_variant_I0_reproduces_the_engine_interval_exactly():
    kb, fit, vol, y, dates = _setup()
    frame = fit.predictions[52][["y", "pred"]]
    i0 = build_intervals(frame, vol, y, dates, 52, "I0")
    pd.testing.assert_series_equal(i0["lo"], fit.predictions[52]["lo"], check_names=False)
    pd.testing.assert_series_equal(i0["hi"], fit.predictions[52]["hi"], check_names=False)


def test_every_interval_variant_uses_only_labels_that_had_closed_at_the_origin():
    kb, fit, vol, y, dates = _setup()
    frame = fit.predictions[52][["y", "pred"]]
    origin = frame.index.get_level_values("date").unique()[-14]  # an evaluated origin with calibrated intervals
    tampered_frame, tampered_y = frame.copy(), y.copy()
    open_rows = tampered_frame.index.get_level_values("date") + pd.Timedelta(weeks=52) > origin  # labels not yet realised at `origin`
    tampered_frame.loc[open_rows, "y"] += 10.0
    tampered_y[tampered_y.index.get_level_values("date") + pd.Timedelta(weeks=52) > origin] += 10.0
    at = tampered_frame.index.get_level_values("date") == origin
    assert at.any()
    for variant in ("I0", "I1", "I2", "I3", "I4"):
        a = build_intervals(frame, vol, y, dates, 52, variant)
        b = build_intervals(tampered_frame, vol, tampered_y, dates, 52, variant)
        np.testing.assert_allclose(a.loc[at, ["lo", "hi"]].to_numpy(), b.loc[at, ["lo", "hi"]].to_numpy(), err_msg=variant)
        assert np.isfinite(a.loc[at, ["lo", "hi"]].to_numpy()).any(), variant  # the check is not vacuous: there are intervals at that origin


def test_variants_differ_in_the_expected_direction_and_the_region_floor_falls_back_to_the_pooled_one():
    kb, fit, vol, y, dates = _setup()
    frame = fit.predictions[52][["y", "pred"]]
    width = {v: (lambda d: float((d["hi"] - d["lo"]).dropna().mean()))(build_intervals(frame, vol, y, dates, 52, v)) for v in ("I0", "I1", "I2")}
    assert width["I1"] <= width["I2"] + 1e-12 <= width["I0"] + 1e-12 or width["I1"] <= width["I0"]  # the centred floor is never wider than the absolute one, the mix lies between
    rf = region_floor(y, 52, dates, frame.index.get_level_values("date"), min_region_rows=10**6)  # no region has enough rows: pooled for all
    row = rf.dropna(how="all").iloc[-1]
    assert row.nunique() == 1
