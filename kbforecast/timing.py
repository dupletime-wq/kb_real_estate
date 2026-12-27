"""Causal weekly turning alerts. Positive = sell, negative = buy, zero = no new alert."""

import numpy as np
import pandas as pd

from .kb_panel import KBPanel

SELL, BUY = 1, -1
WINDOW = 13


def observed_prices(kb: KBPanel, regions: list[str]) -> pd.DataFrame:
    prices = kb.sale[regions]
    if kb.observed is not None:
        prices = prices.where(kb.observed["sale"].reindex_like(prices).fillna(False))
    return prices.where(prices > 0)


def spaced_alerts(candidates: np.ndarray) -> np.ndarray:
    """Throttle each direction independently, including after an intervening reversal."""
    alerts = np.zeros_like(candidates)
    for col in range(candidates.shape[1]):
        last = {SELL: -WINDOW, BUY: -WINDOW}
        for week in np.flatnonzero(candidates[:, col]):
            side = candidates[week, col]
            if week - last[side] >= WINDOW:
                alerts[week, col] = side
                last[side] = week
    return alerts


def turning_alerts(raw: pd.DataFrame) -> pd.DataFrame:
    """Observed prices on a complete weekly grid. Rebuild all alerts from the supplied vintage."""
    if not (raw.index.diff().dropna() == pd.Timedelta(weeks=1)).all():
        raise ValueError(
            "매매 신호에는 누락된 주를 포함한 주간 날짜 인덱스가 필요합니다."
        )
    price = raw.ffill(limit=1)
    delta = price.diff()
    candidates = np.zeros(raw.shape, dtype=np.int8)
    for side in (SELL, BUY):
        signed = side * price
        extreme = signed.eq(signed.rolling(WINDOW).max())
        recent = extreme.shift(2).rolling(3).max().eq(1)
        two = (side * delta < 0) & (side * delta.shift() < 0)
        candidates[(recent & two & raw.notna()).to_numpy()] = side
    return pd.DataFrame(spaced_alerts(candidates), index=raw.index, columns=raw.columns)
