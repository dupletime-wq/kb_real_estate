"""A running Streamlit process must not keep using `kbforecast` modules from before a code update.

Streamlit Community Cloud pulls a new commit into the running process and re-runs the app script, but it does not restart Python, and
modules that were already imported stay in `sys.modules`. After the v8 update the new `streamlit_app.py` therefore called the v7
`fit_engine` that was still in memory and failed immediately after the workbook was uploaded:

    TypeError: fit_engine() got an unexpected keyword argument 'target'

The app now compares the package's own code signature (recorded when it was imported) with the files on disk before it imports anything
from it, and drops the stale modules when they differ.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import types
from pathlib import Path

import pytest

import kbforecast
import kbforecast.engine
from tests.synthetic import make_panel

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def _kb_modules() -> dict[str, types.ModuleType]:
    return {n: m for n, m in sys.modules.items() if n == "kbforecast" or n.startswith("kbforecast.")}


@pytest.fixture()
def restore_modules():
    """The guard replaces `kbforecast*` in sys.modules; put the originals back so other tests keep seeing the objects they imported."""
    saved = _kb_modules()
    yield saved
    for name in list(_kb_modules()):
        del sys.modules[name]
    sys.modules.update(saved)


def _import_app(name: str = "streamlit_app_under_test") -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, APP)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)  # `main()` only runs when the file is the entry point, so this just executes the imports and the guard
    finally:
        sys.modules.pop(name, None)
    return module


def _v7_fit_engine(kb, macro_weekly=None, anchors=(13, 26, 52), first_origin=None, refit_every=39, eval_step=2, use_macro=False, rate=None, cd=None,
                   progress=None, overlay_max_horizon=52, observed_only=True):
    """What the process still held after the update: the engine before the `target` argument existed."""
    raise AssertionError("never reached: the call below fails on its signature")


# ----------------------------------------------------------------------------- the failure
def test_the_stale_engine_fails_exactly_like_the_deployed_app():
    with pytest.raises(TypeError, match="unexpected keyword argument 'target'"):
        _v7_fit_engine(None, None, use_macro=False, rate=None, cd=None, progress=None, target="sale")


def test_a_stale_package_in_a_running_process_is_replaced_before_the_app_uses_it(monkeypatch, restore_modules):
    stale_engine = kbforecast.engine
    monkeypatch.setattr(stale_engine, "fit_engine", _v7_fit_engine)
    monkeypatch.delattr(kbforecast, "__code_signature__")  # the v7 package did not record a signature
    assert "target" not in inspect.signature(sys.modules["kbforecast.engine"].fit_engine).parameters

    app = _import_app()

    fresh = sys.modules["kbforecast.engine"]
    assert fresh is not stale_engine, "the stale engine module is still the one the app imports from"
    assert app.fit_engine is fresh.fit_engine and app.fit_engine is not _v7_fit_engine
    assert "target" in inspect.signature(app.fit_engine).parameters  # the call in get_engine() is valid again
    assert sys.modules["kbforecast"].__code_signature__ == kbforecast.code_signature()


def test_a_package_changed_on_disk_after_it_was_imported_is_replaced(monkeypatch, restore_modules):
    monkeypatch.setattr(kbforecast, "__code_signature__", "signature-of-the-files-before-the-pull")
    before = sys.modules["kbforecast.engine"]
    app = _import_app()
    assert sys.modules["kbforecast.engine"] is not before and app.fit_engine is sys.modules["kbforecast.engine"].fit_engine


def test_an_up_to_date_package_is_left_alone(restore_modules):
    before = _kb_modules()
    app = _import_app()
    after = _kb_modules()
    # importing the app may load modules that were not imported yet (report, indicators, ...); the ones already loaded must be the same objects
    assert before.keys() <= after.keys() and all(after[n] is before[n] for n in before), "modules were reloaded although nothing changed"
    assert app.fit_engine is kbforecast.engine.fit_engine


# ----------------------------------------------------------------------------- the signature
def test_the_app_and_the_package_compute_the_same_signature(restore_modules):
    app = _import_app()
    assert app._disk_code_signature() == kbforecast.code_signature() == kbforecast.__code_signature__


def test_the_signature_changes_with_content_size_and_modification_time_and_ignores_other_files(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "sub" / "b.py").write_text("y = 2\n", encoding="utf-8")
    base = kbforecast.code_signature(pkg)
    assert base == kbforecast.code_signature(pkg)
    (pkg / "notes.txt").write_text("not code", encoding="utf-8")
    (pkg / "sub" / "data.csv").write_text("a,b\n", encoding="utf-8")
    assert kbforecast.code_signature(pkg) == base  # only source files count
    stat = (pkg / "a.py").stat()
    os.utime(pkg / "a.py", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    touched = kbforecast.code_signature(pkg)
    assert touched != base  # a pulled file gets a new modification time
    (pkg / "sub" / "b.py").write_text("y = 22\n", encoding="utf-8")
    edited = kbforecast.code_signature(pkg)
    assert edited not in (base, touched)
    (pkg / "sub" / "c.py").write_text("", encoding="utf-8")
    assert kbforecast.code_signature(pkg) not in (base, touched, edited)  # a new file counts too


# ----------------------------------------------------------------------------- the app still runs normally
def test_the_app_reaches_the_engine_when_nothing_is_stale(monkeypatch, tmp_path):
    """No module is dropped in a normal process, so patches on kbforecast.* stay in place and the app calls fit_engine with `target`."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    (tmp_path / "20261214_주간시계열.xlsx").write_bytes(b"placeholder: the parser is replaced by the synthetic panel")
    monkeypatch.chdir(tmp_path)
    panel = make_panel(extra_cities=3)
    monkeypatch.setattr("kbforecast.kb_panel.parse_kb_panel", lambda data: panel)
    seen: dict = {}

    def spy(model_kb, *args, **kwargs):
        seen["kwargs"] = kwargs
        raise RuntimeError("stop here: the call itself is what is under test")

    monkeypatch.setattr("kbforecast.engine.fit_engine", spy)
    monkeypatch.delenv("ECOS_API_KEY", raising=False)
    st.cache_data.clear()
    at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    [c for c in at.sidebar.checkbox if c.label.startswith("KB 데이터허브")][0].uncheck()
    [c for c in at.sidebar.checkbox if c.label == "로컬 샘플 파일 사용"][0].check().run()
    st.cache_data.clear()
    assert seen and seen["kwargs"]["target"] == "sale" and "progress" in seen["kwargs"]
    assert any("stop here" in e.value for e in at.exception)  # the error is the spy's, not an unexpected-keyword TypeError
