"""Observed weekly sale signals for the dashboard and forward comparisons."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .engine import EngineFit
from .kb_panel import KBPanel
from .relative_price import APPLIED, FALLBACK

PAIRS = (
    (("강남구", "서초구"), ("과천시", "분당구")),
    (("송파구", "강동구"), ("하남시", "구리시")),
    (("마포구", "서대문구"), ("고양시", "김포시")),
    (("구로구", "금천구"), ("광명시", "안양시")),
    (("노원구", "도봉구"), ("의정부시", "남양주시")),
)
DESTINATIONS = {area for _, areas in PAIRS for area in areas}
HORIZON = 52
MIN_ORIGINS = 25
WEIGHT = 0.5


def _observed(kb: KBPanel, names: list[str]) -> pd.DataFrame:
    prices = kb.sale.reindex(columns=names)
    if kb.observed is not None:
        prices = prices.where(kb.observed["sale"].reindex_like(prices))
    return np.log(prices.where(prices > 0))


def apply_diffusion(fit: EngineFit, kb: KBPanel) -> EngineFit:
    """Pool slope across destinations, admitting residuals only at maturity."""
    if fit.settings.get("target", "sale") != "sale" or HORIZON not in fit.anchors:
        raise ValueError("경기 확산 보정에는 매매 52주 예측이 필요합니다.")
    names = ["경기도"] + [area for leaders, _ in PAIRS for area in leaders]
    returns = _observed(kb, names).diff(HORIZON)
    signals = {}
    for leaders, areas in PAIRS:
        gap = returns[list(leaders)].mean(axis=1, skipna=False) - returns["경기도"]
        for area in areas:
            signals[area] = gap

    df = fit.predictions[HORIZON].copy()
    selected = df.index.get_level_values("region").isin(DESTINATIONS)
    sample = df.loc[selected]
    x = pd.DataFrame(signals).stack().reindex(sample.index)
    residual = sample["y"] - sample["pred"]
    valid = np.isfinite(x) & np.isfinite(residual)
    sums = pd.DataFrame({"xx": x * x, "xy": x * residual}).loc[valid]
    history = sums.groupby(level="date").sum().sort_index().cumsum()
    history["count"] = np.arange(1, len(history) + 1)
    history.index += pd.Timedelta(weeks=HORIZON)
    closed = history.reindex(sample.index.get_level_values("date"), method="ffill")
    closed.index = sample.index
    status = np.select(
        [~np.isfinite(x), closed["count"].fillna(0) < MIN_ORIGINS, closed["xx"] <= 0],
        [f"{FALLBACK}:no_signal", f"{FALLBACK}:insufficient_origins", f"{FALLBACK}:zero_denominator"],
        default=APPLIED,
    )
    beta = closed["xy"] / closed["xx"].where(closed["xx"] > 0)
    delta = (WEIGHT * x * beta).where(status == APPLIED, 0.0)
    if "pred_raw" not in df:
        df["pred_raw"] = df["pred"]
    df["rp_status"] = ""
    df["rp_adjustment"] = 0.0
    df.loc[selected, "rp_status"] = status
    df.loc[selected, "rp_adjustment"] = delta
    df.loc[selected, "pred"] = sample["pred"] + delta
    spec = {"pairs": PAIRS, "weeks": HORIZON, "min_origins": MIN_ORIGINS, "weight": WEIGHT}
    return replace(fit, predictions={**fit.predictions, HORIZON: df}, settings={**fit.settings, "diffusion": spec})


def reversal_state(kb: KBPanel, region: str) -> tuple[str, float] | None:
    """Current direction and log percentage points from a qualifying recent extreme."""
    price = _observed(kb, [region])[region].tail(20) * 100
    if len(price) < 20 or pd.isna(price.iloc[-1]):
        return None
    # Allow one holiday in the history, never substitute the current observation.
    history = price.ffill(limit=1)
    if history.isna().any():
        return None
    for sign, direction in ((1, "하락"), (-1, "상승")):
        signed = sign * history
        peak = signed.tail(7).max()
        qualifying = (signed.diff(13) >= 0.3) & price.notna()
        move = peak - signed.iloc[-1]
        if move >= 0.05 and signed.where(qualifying).tail(7).max() == peak:
            return direction, float(move)
    return "", 0.0
