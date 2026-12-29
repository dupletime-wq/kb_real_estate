"""Everything the Seoul / Gyeonggi screen needs from the weekly nationwide fit, so the app can draw every chart without training.

The engine and the signal rules are fitted on the whole country (training on the capital area alone was measurably worse: the 104-week mean
absolute error for Seoul rose from 8.0 to 11.9 points). Kept in the file: the model's own outputs for the capital-area series, and the figures
that pool the whole country (validation rows, the statistical comparison, the signal table, the downturn-warning record). Not kept: index
levels and realised returns. The app reads prices from the data hub and recomputes outcomes and the naive baselines from them.

The file is a numpy `.npz` read with `allow_pickle=False`, so downloading it cannot run code.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import ENGINE_VERSION, EngineFit, validation_summary
from .features import make_targets
from .kb_panel import KBPanel

PROVINCES = ("서울특별시", "경기도")
AGGREGATES = ("전국", "수도권")
TARGETS = ("sale", "jeonse")
HORIZONS = (13, 26, 52, 104)
FORMAT = 1  # raise when the file's contents change, so that the weekly run rebuilds it even for a week it already has


def view_regions(hierarchy: pd.DataFrame) -> list[str]:
    return [k for k in hierarchy.index if hierarchy.at[k, "province"] in PROVINCES or k in AGGREGATES]


def view_spec(spec: dict) -> dict:
    """The hub region map cut down to the regions on screen, so loading the panel takes a fraction of the requests."""
    regions = [r for r in spec["regions"] if r["province"] in PROVINCES or r["key"] in AGGREGATES]
    scopes = {r["sentiment_scope"] for r in regions} | {r["province"] for r in regions if r["province"] in PROVINCES}
    proxy = {s: base for s, base in spec["sentiment_proxy"].items() if s in scopes}
    needed = (scopes - set(proxy)) | set(proxy.values())
    return {**spec, "regions": regions, "sentiment_codes": {s: c for s, c in spec["sentiment_codes"].items() if s in needed}, "sentiment_proxy": proxy}


def panel_at(kb: KBPanel, origin: pd.Timestamp) -> KBPanel:
    """The panel as it stood at `origin` (the hub may already show a newer week than the weekly run used)."""
    cut = lambda frame: frame[frame.index <= origin]
    if cut(kb.sale).empty or cut(kb.sale).index.max() != origin:
        raise ValueError(f"데이터허브 자료가 계산 기준일({origin.date()})까지 없습니다")
    observed = None if kb.observed is None else {k: cut(v) for k, v in kb.observed.items()}
    return KBPanel(cut(kb.sale), cut(kb.jeonse), {k: cut(v) for k, v in kb.sentiment.items()}, kb.hierarchy, kb.fingerprint, kb.warnings, observed)


# ----------------------------------------------------------------------------- frames <-> JSON
def _frame_out(frame: pd.DataFrame) -> dict:
    dates = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
    text = frame.copy()
    for c in dates:
        text[c] = text[c].dt.strftime("%Y-%m-%d")
    return {"data": json.loads(text.to_json(orient="split", force_ascii=False, double_precision=10)), "dates": dates}


def _frame_in(spec: dict) -> pd.DataFrame:
    data = spec["data"]
    frame = pd.DataFrame(data["data"], index=data["index"], columns=data["columns"])
    for c in frame.columns:
        if c in spec["dates"]:
            frame[c] = pd.to_datetime(frame[c])
        elif frame[c].isna().all():
            frame[c] = frame[c].astype(float)
    return frame


# ----------------------------------------------------------------------------- writing
def write(path: str | Path, kb: KBPanel, fits: dict[str, EngineFit], signal_table: pd.DataFrame, family: dict[str, pd.DataFrame], downturn_record: dict,
          forward: dict) -> None:
    regions = view_regions(kb.hierarchy)
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {"format": FORMAT, "engine": ENGINE_VERSION, "origin": str(kb.sale.index.max().date()), "regions": regions, "targets": {}}
    for target, fit in fits.items():
        entry = {"anchors": list(fit.anchors), "columns": fit.columns, "settings": fit.settings, "overlay": {str(h): v for h, v in fit.overlay.items()},
                 "use_macro": fit.use_macro, "predictions": {}, "contributions": {},
                 "national": _frame_out(validation_summary(fit, None, horizons=tuple(h for h in HORIZONS if h in fit.anchors))),
                 "family": _frame_out(family[target])}
        for h in fit.anchors:
            key = f"{target}_{h}"
            frame = fit.predictions[h]
            frame = frame[frame.index.get_level_values("region").isin(regions)]
            columns = [c for c in frame.columns if c != "y"]  # realised returns are recomputed from the prices
            entry["predictions"][str(h)] = columns
            arrays[f"{key}_date"] = frame.index.get_level_values("date").to_numpy().astype("datetime64[D]").astype(np.int32)
            arrays[f"{key}_region"] = pd.Index(regions).get_indexer(frame.index.get_level_values("region")).astype(np.int16)
            arrays[f"{key}_value"] = frame[columns].to_numpy(dtype=np.float32)
            arrays[f"{key}_histmean"] = fit.baselines[h]["hist_mean"].reindex(frame.index).to_numpy(dtype=np.float32)
            contrib = fit.contributions.get(h)
            if contrib is not None and not contrib.empty:
                entry["contributions"][str(h)] = _frame_out(contrib.loc[contrib.index.isin(regions)])
        meta["targets"][target] = entry
    meta["forward"] = forward  # scored against the whole country, unlike what the app could recompute
    meta["signals"] = _frame_out(signal_table.loc[signal_table.index.isin(regions)])
    meta["downturn"] = {**{k: downturn_record[k] for k in ("test", "flagged_fell_pct", "others_fell_pct", "test_dates")}, "table": _frame_out(downturn_record["table"])}
    arrays["meta"] = np.array(json.dumps(meta, ensure_ascii=False, default=float))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def read_meta(source: bytes | str | Path) -> dict | None:
    try:
        with np.load(io.BytesIO(source) if isinstance(source, bytes) else source, allow_pickle=False) as data:
            return json.loads(str(data["meta"]))
    except (OSError, ValueError, KeyError):
        return None


def is_current(path: str | Path, week: pd.Timestamp) -> bool:
    meta = read_meta(path)
    return bool(meta) and meta["origin"] == str(week.date()) and meta["engine"] == ENGINE_VERSION and meta.get("format") == FORMAT


# ----------------------------------------------------------------------------- reading
@dataclass(frozen=True)
class Bundle:
    kb: KBPanel  # the capital-area panel, cut at the origin of the fits
    fits: dict[str, EngineFit]
    signal_table: pd.DataFrame
    national: dict[str, pd.DataFrame]
    family: dict[str, pd.DataFrame]
    downturn: dict
    forward: dict


def read(source: bytes | str | Path, kb: KBPanel) -> Bundle:
    """Rebuild the engine fits from the file and the hub panel `kb`."""
    meta = read_meta(source)
    if meta is None:
        raise ValueError("계산 결과 파일을 읽을 수 없습니다")
    if meta["engine"] != ENGINE_VERSION or meta.get("format") != FORMAT:
        raise ValueError(f"계산 결과의 엔진 버전({meta['engine']})이 앱({ENGINE_VERSION})과 다릅니다")
    kb = panel_at(kb, pd.Timestamp(meta["origin"]))
    missing = [r for r in meta["regions"] if r not in kb.sale.columns]
    if missing:
        raise ValueError(f"데이터허브 자료에 없는 지역이 있습니다: {', '.join(missing[:5])}")
    names = np.array(meta["regions"], dtype=object)
    fits, national, family = {}, {}, {}
    with np.load(io.BytesIO(source) if isinstance(source, bytes) else source, allow_pickle=False) as data:
        for target, entry in meta["targets"].items():
            model = kb if target == "sale" else kb.swap_target()
            prices = model.sale[meta["regions"]]
            log_price = np.log(prices.where(prices > 0))
            observed = None if model.observed is None else model.observed["sale"][meta["regions"]]
            r26 = (log_price - log_price.shift(26)).stack(future_stack=True)
            predictions, baselines, contributions = {}, {}, {}
            for h in entry["anchors"]:
                key = f"{target}_{h}"
                index = pd.MultiIndex.from_arrays([pd.DatetimeIndex(data[f"{key}_date"].astype("datetime64[D]")), names[data[f"{key}_region"]]], names=["date", "region"])
                frame = pd.DataFrame(data[f"{key}_value"].astype(float), index=index, columns=entry["predictions"][str(h)])
                frame.insert(0, "y", make_targets(log_price, h, observed).reindex(index).to_numpy(dtype=float))
                predictions[h] = frame
                baselines[h] = pd.DataFrame({"rw": 0.0, "drift26": r26.reindex(index).to_numpy(dtype=float) * (h / 26), "hist_mean": data[f"{key}_histmean"].astype(float)}, index=index)
                contrib = entry["contributions"].get(str(h))
                contributions[h] = _frame_in(contrib) if contrib else pd.DataFrame()
            fits[target] = EngineFit(log_price, tuple(entry["anchors"]), entry["columns"], predictions, baselines, contributions, kb.hierarchy, kb.fingerprint,
                                     log_price.index[-1], entry["use_macro"], entry["settings"], {int(h): v for h, v in entry["overlay"].items()})
            national[target], family[target] = _frame_in(entry["national"]), _frame_in(entry["family"])
    record = dict(meta["downturn"])
    record["table"] = _frame_in(record["table"])
    return Bundle(kb, fits, _frame_in(meta["signals"]), national, family, record, meta["forward"])
