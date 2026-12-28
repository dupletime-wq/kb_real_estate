"""The precomputed Seoul / Gyeonggi results the light screen shows, so that the app itself trains nothing.

The engine and the signal rules are still fitted on the whole country (training on the capital area alone was measurably worse: e.g. the
104-week mean absolute error for Seoul rose from 8.0 to 11.9 points); only what is *kept* is limited to Seoul and Gyeonggi. The file holds
derived values (verdicts, forecast returns, 26-week changes, error statistics), no index levels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import selection, signals
from .engine import ENGINE_VERSION, EngineFit, forecast_region
from .kb_panel import KBPanel

PROVINCES = ("서울특별시", "경기도")
HORIZONS = (13, 26, 52, 104)
BUNDLED = Path(__file__).resolve().parents[1] / "snapshot" / "latest.json"


def targets(kb: KBPanel) -> list[str]:
    return [c for c in kb.sale.columns if kb.hierarchy.at[c, "province"] in PROVINCES]


def accuracy(fit: EngineFit, regions: list[str], horizons: tuple[int, ...] = HORIZONS) -> dict:
    """Walk-forward error of the engine on `regions`: mean absolute error (points), direction hit rate and 90% interval coverage."""
    out = {}
    for h in horizons:
        frame = fit.predictions[h]
        frame = frame[frame.index.get_level_values("region").isin(regions)].dropna(subset=["y", "pred"])
        if frame.empty:
            continue
        banded = frame.dropna(subset=["lo", "hi"])
        out[str(h)] = {"mae": round(float((frame["pred"] - frame["y"]).abs().mean() * 100), 2),
                       "no_change_mae": round(float(frame["y"].abs().mean() * 100), 2),
                       "direction_pct": round(float((np.sign(frame["pred"]) == np.sign(frame["y"])).mean() * 100), 1),
                       "coverage_pct": round(float(((banded["y"] >= banded["lo"]) & (banded["y"] <= banded["hi"])).mean() * 100), 1) if len(banded) else None,
                       "from": str(frame.index.get_level_values("date").min().date()), "to": str(frame.index.get_level_values("date").max().date())}
    return out


def build(kb: KBPanel, fit: EngineFit, table: pd.DataFrame | None = None) -> dict:
    table = signals.signal_table(kb) if table is None else table
    regions = targets(kb)
    cities = [c for c in signals.training_regions(kb) if c in set(regions)]
    logp, logj = signals._log_price(kb, "sale", regions), signals._log_price(kb, "jeonse", regions)
    change = lambda frame: np.expm1(frame.iloc[-1] - frame.iloc[-1 - selection.WEEKS]) * 100
    sale26, jeonse26 = change(logp), change(logj)
    rank = sale26.reindex(cities).rank(ascending=False, method="min")
    origin = kb.sale.index.max()
    out = {}
    for region in regions:
        if region not in table.index:
            continue
        row = table.loc[region]
        item = {"province": kb.hierarchy.at[region, "province"], "level": kb.hierarchy.at[region, "level"], "verdict": signals.verdict(row),
                "price_known": bool(row["price_known"])}
        for rule in ("model", "price"):
            since = row[rule + "_since"]
            item[rule] = {"hold": bool(row[rule + "_hold"]), "since": None if pd.isna(since) else str(pd.Timestamp(since).date())}
        for name, series in (("sale26_pct", sale26), ("jeonse26_pct", jeonse26)):
            item[name] = None if pd.isna(series.get(region)) else round(float(series[region]), 2)
        item["rank"] = None if pd.isna(rank.get(region, np.nan)) else int(rank[region])
        try:
            steps = forecast_region(fit, region, max(HORIZONS)).anchor_table.set_index("h")
            item["forecast"] = {str(h): [round(float(steps.at[h, c]), 2) for c in ("pred_pct", "lo_pct", "hi_pct")] for h in HORIZONS if h in steps.index}
        except (KeyError, ValueError):
            item["forecast"] = {}
        out[region] = item
    stats = {p: accuracy(fit, [c for c in cities if kb.hierarchy.at[c, "province"] == p]) for p in PROVINCES}
    return {"origin": str(origin.date()), "engine": ENGINE_VERSION, "ranked": int(rank.notna().sum()), "regions": out, "accuracy": stats}


def write(snapshot: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path: str | Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_current(path: str | Path, week: pd.Timestamp) -> bool:
    found = read(path)
    return bool(found) and found.get("origin") == str(week.date()) and found.get("engine") == ENGINE_VERSION


def newest(*snapshots: dict | None) -> dict | None:
    found = [s for s in snapshots if s and s.get("regions")]
    return max(found, key=lambda s: s["origin"]) if found else None
