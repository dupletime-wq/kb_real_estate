"""Content hashes that identify a forecast's model specification and its input data.

`model_spec_hash` identifies the *model*: engine version, features, hyper-parameters, correction and interval settings, schedule, seeds and the
data policy. It does not change when a new origin arrives, when the rate series moves or when a coefficient is re-estimated.

`input_snapshot_hash` identifies the *inputs a run used*: the KB prices, sentiment indices and observation masks (the workbook plus any hub
weeks, hashed by content, so a changed value on the same date changes the hash), the rate series, and any extra external feature data. The
KB part (`common_input_hash`) is separated from the candidate-specific part (`extra_input_hash`), so two models that share the KB inputs but
use different external features can still be recognised as sharing a common raw data snapshot.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

DATA_POLICY_VERSION = "kb-panel-v1: observed-only labels; carry-forward gap fill limited to 2 weeks; non-positive prices are missing"


def canonical_hash(obj: Any) -> str:
    """SHA-256 of a JSON-serialisable object with sorted keys (floats rounded to 12 digits so a re-read of a CSV gives the same hash)."""

    def norm(x: Any) -> Any:
        if isinstance(x, float):
            return None if not np.isfinite(x) else round(x, 12)
        if isinstance(x, dict):
            return {str(k): norm(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        if isinstance(x, (set, frozenset)):
            return sorted(norm(v) for v in x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return norm(float(x))
        if isinstance(x, (pd.Timestamp,)):
            return x.isoformat()
        return x

    return hashlib.sha256(json.dumps(norm(obj), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def frame_content_hash(frame: pd.DataFrame | pd.Series | None) -> str | None:
    """Hash of values, index and column labels (NaN positions included). None for None / empty input."""
    if frame is None or len(frame) == 0:
        return None
    df = frame.to_frame() if isinstance(frame, pd.Series) else frame
    digest = hashlib.sha256()
    digest.update(json.dumps([str(c) for c in df.columns], ensure_ascii=False).encode("utf-8"))
    digest.update(json.dumps([str(i) for i in df.index], ensure_ascii=False).encode("utf-8") if not isinstance(df.index, pd.DatetimeIndex) else df.index.values.astype("int64").tobytes())
    values = df.astype("float64").to_numpy() if all(pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) for t in df.dtypes) else df.astype(str).to_numpy()
    digest.update(np.ascontiguousarray(values).tobytes() if values.dtype != object else json.dumps(values.tolist(), ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def panel_content_hash(kb: Any) -> str:
    """Hash of everything the KB panel feeds the models: sale and jeonse indices, observation masks, the sentiment frames and the hierarchy."""
    parts: dict[str, Any] = {
        "sale": frame_content_hash(kb.sale), "jeonse": frame_content_hash(kb.jeonse),
        "sentiment": {k: frame_content_hash(v) for k, v in sorted(kb.sentiment.items())},
        "observed": None if kb.observed is None else {k: frame_content_hash(v) for k, v in sorted(kb.observed.items())},
        "hierarchy": [str(k) for k in kb.hierarchy.index],
        "policy": DATA_POLICY_VERSION,
    }
    return canonical_hash(parts)


def rate_content_hash(*series: Any, as_of: pd.Timestamp | None = None) -> str | None:
    """Hash of RateSeries inputs; None if none were used. With `as_of`, only observations up to that date count: values the series gained
    after a forecast's origin cannot have influenced it, so a later refresh of the rate files must not make the same forecast look new."""
    used = [s for s in series if s is not None]
    if not used:
        return None
    parts = []
    for s in used:
        frame = s.frame if as_of is None else s.frame[pd.to_datetime(s.frame["date"]) <= pd.Timestamp(as_of)]
        known = s.known_through if as_of is None else min(pd.Timestamp(s.known_through), pd.Timestamp(as_of))
        parts.append({"frame": frame_content_hash(frame), "known_through": known})
    return canonical_hash(parts)


def input_snapshot(kb: Any, rate: Any = None, cd: Any = None, extra_inputs: dict[str, Any] | None = None, as_of: pd.Timestamp | None = None) -> dict[str, str | None]:
    """{"common_input_hash", "rate_input_hash", "extra_input_hash", "input_snapshot_hash"} for one run; `as_of` (default: the panel's last week,
    which is the forecast origin) is the date up to which rate observations count."""
    common = panel_content_hash(kb)
    rates = rate_content_hash(rate, cd, as_of=as_of if as_of is not None else kb.sale.index.max())
    extra = canonical_hash(extra_inputs) if extra_inputs else None
    return {
        "common_input_hash": common, "rate_input_hash": rates, "extra_input_hash": extra,
        "input_snapshot_hash": canonical_hash({"common": common, "rate": rates, "extra": extra}),
    }
