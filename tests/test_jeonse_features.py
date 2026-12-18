import numpy as np
import pandas as pd

from kbforecast.engine import PRUNED_FEATURES, fit_engine, model_columns
from kbforecast.features import build_features
from kbforecast.jeonse_features import CROSS_INDEX, OWN_UNPRUNED, SENTIMENT_RESTORED, _run_length, column_sets, extra_features
from kbforecast.kb_panel import KBPanel
from tests.synthetic import make_panel


def _kb():
    return make_panel(extra_cities=20)


def test_after_swap_target_the_plain_features_are_jeonse_and_the_jeonse_group_is_the_sale_index():
    kb = _kb()
    swapped = build_features(kb.swap_target())
    plain = build_features(kb)
    L_j, L_s = np.log(kb.jeonse), np.log(kb.sale)
    wide = lambda fs, name: fs.X[name].unstack("region").reindex(columns=kb.sale.columns)  # noqa: E731
    # the target of the swapped panel is the jeonse index: its own 13-week return is the jeonse 13-week return
    pd.testing.assert_frame_equal(wide(swapped, "r13"), (L_j - L_j.shift(13)).astype("float32"), check_names=False, check_freq=False, atol=1e-5, rtol=1e-5)
    # ... and the "jeonse group" is the OTHER index, i.e. the sale index: jr13 is the sale 13-week return
    pd.testing.assert_frame_equal(wide(swapped, "jr13"), (L_s - L_s.shift(13)).astype("float32"), check_names=False, check_freq=False, atol=1e-5, rtol=1e-5)
    # rc26 = (other index return) - (own return) = sale - jeonse; sj_dev156 is built from log(target) - log(other), the opposite sign of the sale model's
    np.testing.assert_allclose(wide(swapped, "rc26").to_numpy(), (wide(swapped, "jr26") - wide(swapped, "r26")).to_numpy(), atol=1e-5, equal_nan=True)
    sj_swapped = (L_j - L_s)
    sj_plain = (L_s - L_j)
    dev = lambda sj: (sj - sj.rolling(156, min_periods=78).mean()).astype("float32")  # noqa: E731
    pd.testing.assert_frame_equal(wide(swapped, "sj_dev156"), dev(sj_swapped), check_names=False, check_freq=False, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(wide(swapped, "sj_dev156").to_numpy(), -wide(plain, "sj_dev156").to_numpy(), atol=1e-4, equal_nan=True)


def test_the_jeonse_group_is_not_in_any_production_model_and_the_pruned_features_are_still_computed():
    fs = build_features(_kb().swap_target())
    cols = model_columns(fs)
    assert not set(CROSS_INDEX) & set(cols)  # excluded from the sale and the jeonse model alike
    assert set(OWN_UNPRUNED + SENTIMENT_RESTORED) & PRUNED_FEATURES and not (set(OWN_UNPRUNED + SENTIMENT_RESTORED) & PRUNED_FEATURES) - {c for c in fs.X.columns}  # computed, just not used


def test_column_sets_each_add_one_family_to_the_v8_columns():
    kb = _kb().swap_target()
    fs = build_features(kb)
    extra = extra_features(fs, kb.hierarchy)
    sets = column_sets(fs, extra)
    base = model_columns(fs)
    assert sets["v8"] == base
    for name in ("own", "sentiment", "cross_index", "relative"):
        assert sets[name][: len(base)] == base and len(sets[name]) > len(base)
        assert len(set(sets[name])) == len(sets[name])
    assert set(sets["cross_index"]) - set(base) == set(CROSS_INDEX)  # exactly the cross-index family
    assert not (set(sets["own"]) & set(CROSS_INDEX)) and not (set(sets["relative"]) & set(SENTIMENT_RESTORED))  # families do not leak into each other


def test_the_extra_features_use_only_values_up_to_their_own_date():
    kb = _kb().swap_target()
    cut = kb.sale.index[300]
    short = KBPanel(kb.sale.loc[:cut], kb.jeonse.loc[:cut], {k: v.loc[:cut] for k, v in kb.sentiment.items()}, kb.hierarchy, "x", ())
    full = extra_features(build_features(kb), kb.hierarchy)
    part = extra_features(build_features(short), kb.hierarchy)
    a = full.xs(cut, level="date").sort_index(axis=1)
    b = part.xs(cut, level="date").sort_index(axis=1)
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-5)
    run = _run_length(pd.DataFrame({"a": [1, 1, 1, -1, -1, 0, 1]}, dtype=float))
    assert run["a"].tolist() == [1, 2, 3, -1, -2, 0, 1]


def test_jeonse_research_options_leave_the_sale_model_and_the_default_untouched():
    kb = make_panel(extra_cities=60)
    kw = dict(anchors=(13,), first_origin="2013-01-07", refit_every=52, eval_step=4)
    default = fit_engine(kb, **kw)
    assert default.settings["research_options"] == {}
    ridge = fit_engine(kb, model_kind="ridge", **kw)
    assert ridge.settings["research_options"] == {"model_kind": "ridge"} and not np.allclose(ridge.predictions[13]["pred"].to_numpy(), default.predictions[13]["pred"].to_numpy())
    again = fit_engine(kb, **kw)
    np.testing.assert_allclose(again.predictions[13]["pred"].to_numpy(), default.predictions[13]["pred"].to_numpy())  # no hidden state between runs
    recent = fit_engine(kb, half_life_weeks=80.0, **kw)
    windowed = fit_engine(kb, train_window_weeks=150, **kw)
    assert recent.settings["research_options"] == {"half_life_weeks": 80.0} and windowed.settings["research_options"] == {"train_window_weeks": 150}
    assert not np.allclose(recent.predictions[13]["pred"].to_numpy(), default.predictions[13]["pred"].to_numpy())
    scaled = fit_engine(kb, ridge_alpha_scale=3.0, **kw)
    assert scaled.settings["research_options"] == {"ridge_alpha_scale": 3.0}
    try:
        fit_engine(kb, columns=["not_a_feature"], **kw)
        raise AssertionError("an unknown column must be refused")
    except ValueError:
        pass


def test_weights_and_windows_use_only_labels_closed_at_the_refit_origin():
    from kbforecast.evaluation import WFConfig, walk_forward
    from kbforecast.features import make_targets

    kb = make_panel()
    fs = build_features(kb)
    h = 13
    seen = []

    def spy(Xtr, ytr, Xp, sample_weight=None):
        seen.append((Xtr.index.get_level_values("date").max(), Xp.index.get_level_values("date").min(), None if sample_weight is None else (sample_weight.min(), sample_weight.max())))
        return np.zeros(len(Xp))

    cfg = WFConfig(horizon=h, first_origin="2013-01-07", eval_step=2, refit_every=26, min_train_rows=100, half_life_weeks=52.0, train_window_weeks=200)
    walk_forward(fs, fs.groups["own"], spy, cfg)
    assert seen
    for last_train, first_eval, w in seen:
        assert last_train + pd.Timedelta(weeks=h) <= first_eval  # purge unchanged
        assert 0 < w[0] < w[1] <= 1.0 + 1e-12  # newest training row has weight ~1, older rows less
    default_seen = []
    walk_forward(fs, fs.groups["own"], lambda Xtr, ytr, Xp: (default_seen.append(1), np.zeros(len(Xp)))[1], WFConfig(horizon=h, first_origin="2013-01-07", eval_step=2, refit_every=26, min_train_rows=100))
    assert default_seen  # the default call signature (no sample_weight) still works for any model function
