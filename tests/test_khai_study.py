"""The pre-registered adoption rules of the K-HAI study, applied mechanically (scripts/validate_khai.py::_verdict)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("validate_khai", Path(__file__).resolve().parents[1] / "scripts" / "validate_khai.py")
vk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vk)


def _table(cand="X", seoul52=4.0, seoul26=1.0, seoul104=1.0, post2020=2.0, all_regions=0.0, phases=(2.0, 3.0, 1.0, 0.5)):
    rows = []
    def add(h, s, p, v):
        rows.append({"candidate": cand, "horizon": h, "set": s, "period": p, "improve_vs_baseline_pct": v})
    add(52, "서울 28개 전체", "all", seoul52); add(26, "서울 28개 전체", "all", seoul26); add(104, "서울 28개 전체", "all", seoul104); add(52, "서울 28개 전체", "2020+", post2020)
    for h in vk.HORIZONS:
        add(h, "전국 전체", "all", all_regions)
    for name, v in zip(("2014-2019", "2020-2021", "2022-2023", "2024+"), phases):
        add(52, "서울 28개 전체", name, v)
    return pd.DataFrame(rows)


def test_a_candidate_that_meets_every_preregistered_criterion_is_flagged():
    v = vk._verdict(_table(), "X")
    assert v["meets_all_criteria"] and v["c1_primary_52w_ge_3pct"] and v["c2_direction_26_or_104"] and v["c3_all_regions_not_worse_than_1pct"] and v["c4_post2020_not_worse"]


def test_each_criterion_blocks_adoption_on_its_own():
    cases = {
        "c1_primary_52w_ge_3pct": dict(seoul52=2.9),
        "c2_direction_26_or_104": dict(seoul26=-1.0, seoul104=-0.5),
        "c3_all_regions_not_worse_than_1pct": dict(all_regions=-1.5),
        "c4_post2020_not_worse": dict(post2020=-0.1),
        "c5_at_least_3_of_4_phases_ok": dict(phases=(-3.0, -2.0, 4.0, 4.0)),
        "c6_no_phase_worse_than_5pct": dict(phases=(6.0, 6.0, 6.0, -5.0)),
    }
    for failing, kwargs in cases.items():
        v = vk._verdict(_table(**kwargs), "X")
        assert v[failing] is False and v["meets_all_criteria"] is False, failing
    assert vk._verdict(_table(phases=(-1.0, 3.0, 1.0, 0.5)), "X")["c5_at_least_3_of_4_phases_ok"]  # parity (within 1%) counts as ok
    assert vk._verdict(_table(seoul52=3.0), "X")["c1_primary_52w_ge_3pct"]  # exactly the threshold passes


def test_the_availability_lag_files_are_not_mixed_up_and_the_baseline_is_always_loaded(tmp_path):
    import pickle

    for name in ("K0_lag0_r39", "K1a_lag120_r39", "K1a_lag90_r39", "K1a_lag120_r26"):
        (tmp_path / f"{name}.pkl").write_bytes(pickle.dumps({"predictions": {}}))
    got = vk._load_all(tmp_path, 39, 120)
    assert set(got) == {"K0", "K1a"} and "K1a_lag90" not in got
    assert set(vk._load_all(tmp_path, 39, 90)) == {"K0", "K1a"} and set(vk._load_all(tmp_path, 26, 120)) == {"K1a"}
