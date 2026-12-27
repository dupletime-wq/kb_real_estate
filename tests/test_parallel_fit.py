"""Fitting the anchors in separate processes must give exactly the sequential result; the helper that chooses the worker count must be careful."""
import dataclasses
import warnings

import numpy as np
import pytest

from kbforecast import engine
from kbforecast.engine import fit_engine, recommended_workers
from kbforecast.overlay import load_base_rate, load_cd91
from tests.synthetic import make_panel

KW = dict(first_origin="2013-01-07", refit_every=52, eval_step=4)


def _same(a, b):
    assert a.anchors == b.anchors and list(a.predictions) == list(b.predictions) and a.settings == b.settings and a.columns == b.columns
    for h in a.anchors:
        for name in ("predictions", "baselines", "contributions"):
            x, y = getattr(a, name)[h], getattr(b, name)[h]
            assert x.index.equals(y.index) and list(x.columns) == list(y.columns)
            assert np.array_equal(x.to_numpy(dtype=float), y.to_numpy(dtype=float), equal_nan=True), f"{name}[{h}] differs"
    assert a.overlay == b.overlay and a.last_date == b.last_date and a.log_price.equals(b.log_price)


def test_parallel_anchor_fit_equals_the_sequential_fit_exactly():
    kb = make_panel(extra_cities=10)
    anchors = (13, 26, 78)  # two tree-model anchors and a ridge-only one
    rates = dict(rate=load_base_rate(None), cd=load_cd91(None))  # the Seoul rate overlay: its per-anchor information must survive the merge
    sequential = fit_engine(kb, anchors=anchors, **rates, **KW)
    parallel = fit_engine(kb, anchors=anchors, workers=2, **rates, **KW)
    assert sorted(sequential.overlay) == [13, 26] and sorted(parallel.overlay) == [13, 26]  # 78 weeks is beyond the overlay's reach
    _same(sequential, parallel)


def test_parallel_fit_with_a_progress_callback_and_the_swapped_jeonse_panel():
    kb = make_panel(extra_cities=6).swap_target()
    calls = []
    sequential = fit_engine(kb, anchors=(13, 52), target="jeonse", **KW)
    parallel = fit_engine(kb, anchors=(13, 52), target="jeonse", workers=2, progress=lambda d, t, m: calls.append((d, t)), **KW)
    _same(sequential, parallel)
    assert calls[0] == (0, 2) and calls[-1] == (2, 2)


def test_a_failing_process_pool_falls_back_to_the_same_sequential_result(monkeypatch):
    kb = make_panel(extra_cities=6)

    class Broken:
        def __init__(self, *a, **k):
            raise OSError("no processes here")

    monkeypatch.setattr(engine, "ProcessPoolExecutor", Broken)
    reference = fit_engine(kb, anchors=(13, 26), **KW)
    with pytest.warns(RuntimeWarning, match="순차로 다시 학습"):
        fallback = fit_engine(kb, anchors=(13, 26), workers=2, **KW)
    _same(reference, fallback)


def test_workers_are_started_without_fork(monkeypatch):
    """This process may already run OpenMP threads (the Streamlit server does): forking it can hang, so only forkserver or spawn are acceptable."""
    asked = []
    real = engine.multiprocessing.get_context
    monkeypatch.setattr(engine.multiprocessing, "get_context", lambda method=None: (asked.append(method), real(method))[1])
    fit_engine(make_panel(extra_cities=10), anchors=(13, 26), workers=2, **KW)
    assert asked and set(asked) <= {"forkserver", "spawn"}


def test_one_worker_or_one_anchor_stays_in_process(monkeypatch):
    monkeypatch.setattr(engine, "_fit_engine_parallel", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not use processes")))
    kb = make_panel(extra_cities=10)
    fit_engine(kb, anchors=(13,), workers=4, **KW)
    fit_engine(kb, anchors=(13, 78), workers=1, **KW)


def test_recommended_workers_respects_cpus_tree_anchors_and_memory(monkeypatch, tmp_path):
    monkeypatch.setattr(engine.os, "cpu_count", lambda: 8)
    meminfo = tmp_path / "meminfo"
    real_open = open

    def with_memory(mb):
        meminfo.write_text(f"MemTotal: {mb * 2 * 1024} kB\nMemAvailable: {mb * 1024} kB\n", encoding="utf-8")
        monkeypatch.setattr("builtins.open", lambda path, *a, **k: real_open(meminfo if path == "/proc/meminfo" else path, *a, **k))

    with_memory(16_000)
    assert recommended_workers() == 4 and recommended_workers((13, 26)) == 2 and recommended_workers((78, 104)) == 1  # capped by 4, by the tree anchors, none needed
    with_memory(3_000)
    assert recommended_workers() == 2  # (3000 - 1200) // 700
    with_memory(2_000)
    assert recommended_workers() == 1  # not enough memory for two workers: in process
    monkeypatch.setattr(engine.os, "cpu_count", lambda: 1)
    with_memory(16_000)
    assert recommended_workers() == 1
