"""Which model variants the weekly forward log runs.

Only candidates that were *selected for forward validation* are listed as enabled; research candidates are not run every week. Each
candidate maps to `fit_engine` keyword overrides for the targets it applies to. The default enabled set is the five combinations
v8 has been logging: sale and jeonse x current, plus the corrections-off reference and the jeonse centred-floor interval candidate.

`forward_candidates.json` (repository root) selects the enabled names and may add a one-line reason; it is read by scripts/run_weekly.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from .engine import ENGINE_VERSION

TARGETS = ("sale", "jeonse")
CONFIG_FILE = Path(__file__).resolve().parents[1] / "forward_candidates.json"

# name -> (variant label in the log, fit_engine overrides, targets it applies to, one-line description)
CANDIDATES: dict[str, tuple[str, dict, tuple[str, ...], str]] = {
    "current": (ENGINE_VERSION, {}, TARGETS, "the engine as it is"),
    "off": (f"{ENGINE_VERSION}-off", {"drift_shrink": 0.0, "robust_intervals": False}, TARGETS, "v8 corrections switched off (reference)"),
    "jeonse-centered": (f"{ENGINE_VERSION}-jeonse-centered", {"interval_floor_centered": True}, ("jeonse",), "jeonse 52+ week floor around the average return"),
}
DEFAULT_ENABLED = ("current", "off", "jeonse-centered")


def enabled_candidates(config_file: Path | None = None) -> list[str]:
    """Names from `forward_candidates.json` ("enabled"), or the default set if the file is missing. Unknown names are an error."""
    path = config_file or CONFIG_FILE
    names = list(DEFAULT_ENABLED)
    if path.exists():
        names = list(json.loads(path.read_text(encoding="utf-8")).get("enabled", names))
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        raise ValueError(f"unknown forward candidate(s) {unknown}; known: {sorted(CANDIDATES)}")
    return names


def plan(targets=TARGETS, names: list[str] | None = None) -> list[tuple[str, str, str, dict]]:
    """[(target, candidate name, variant label, overrides)] for every enabled candidate that applies to a requested target."""
    out = []
    for target in targets:
        for name in names if names is not None else enabled_candidates():
            label, overrides, applies, _ = CANDIDATES[name]
            if target in applies:
                out.append((target, name, label, dict(overrides)))
    return out
