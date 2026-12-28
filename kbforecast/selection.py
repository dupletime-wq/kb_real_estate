"""Which regions to buy: rank city / gu by their last 26 weeks of sale-index change. Never an input of the forecast.

Validated in validation_runs/history_1986 (scripts/research_selection.py): on KB monthly indices the top fifth by 6-month change rose faster than the
average region over the following year, with the lookback chosen on 1987-2008 and scored on 2009-2026.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .kb_panel import KBPanel
from .signals import _log_price, signal_table, training_regions, verdict

WEEKS, TOP_SHARE = 26, 0.2
RECORD = Path(__file__).resolve().parents[1] / "validation_runs" / "history_1986" / "selection.json"
GROUPS = ("전체", "수도권", "서울", "지방")


def record(path: Path = RECORD) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def area(kb: KBPanel, region: str) -> str:
    """'서울', '수도권' (Incheon / Gyeonggi) or '지방', from the region's chain of parents."""
    seen, name = set(), region
    while isinstance(name, str) and name in kb.hierarchy.index and name not in seen:
        seen.add(name)
        if name.startswith("서울"):
            return "서울"
        if name.startswith(("경기", "인천")):
            return "수도권"
        name = kb.hierarchy.at[name, "parent"]
    return "지방"


def ranking(kb: KBPanel, signals_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per city / gu with an observed price now and 26 weeks ago, best first: change, rank share and the buy / sell verdict."""
    cities = training_regions(kb)
    logp = _log_price(kb, "sale", cities)
    change = (logp.iloc[-1] - logp.iloc[-1 - WEEKS]).dropna()
    jeonse = _log_price(kb, "jeonse", cities)
    table = signal_table(kb, cities) if signals_table is None else signals_table
    out = pd.DataFrame({"sale_pct": np.expm1(change) * 100, "jeonse_pct": np.expm1(jeonse.iloc[-1] - jeonse.iloc[-1 - WEEKS]).reindex(change.index) * 100})
    out["rank"] = out["sale_pct"].rank(ascending=False, method="min").astype(int)
    out["top"] = out["sale_pct"].rank(pct=True) > 1 - TOP_SHARE
    out["area"] = [area(kb, r) for r in out.index]
    out["verdict"] = [verdict(table.loc[r]) for r in out.index]
    return out.sort_values("sale_pct", ascending=False)


def write_selection_log(ranked: pd.DataFrame, kb: KBPanel, log_dir: str | Path) -> tuple[Path | None, str]:
    """Append-only record of the ranking at the latest origin, next to the signal log."""
    import hashlib

    last = kb.sale.index.max()
    path = Path(log_dir) / "selection" / f"{last.date().isoformat()}_{hashlib.sha256(kb.fingerprint.encode()).hexdigest()[:10]}.csv"
    recorded = sorted(path.parent.glob(f"{last.date().isoformat()}_*.csv"))
    if recorded:
        return None, f"이미 기록됨: {recorded[0].name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = ranked.rename_axis("region").reset_index()
    frame.insert(0, "origin", last.date().isoformat())
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(path)
    return path, f"순위 기록 완료: {path.name} ({len(frame)}개 지역)"
