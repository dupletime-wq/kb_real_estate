"""Technical indicators as buy / sell states, each with its record on 2019-2026 (scripts/research_indicators.py). Reference only.

Parameters are the ones chosen per indicator on 2009-2018. Each is a two-state machine like kbforecast.signals. Classic "sell when overbought"
readings of RSI and Bollinger are deliberately absent: they lost money on this index in both periods.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .kb_panel import KBPanel
from .signals import _log_price, current, states_from
from .timing import turning_alerts

RECORD = Path(__file__).resolve().parents[1] / "validation_runs" / "indicators_20261221" / "results.json"
LABELS = {
    "sma_price": "이동평균(26주) 돌파", "sma_cross": "이동평균 교차(4·26주)", "ema_cross": "지수이동평균 교차(4·26주)",
    "macd_signal": "MACD(26·52·9) 신호선", "macd_zero": "MACD(19·39) 0선", "trix_zero": "TRIX(26) 0선", "rsi_trend": "RSI(26) 추세(20·80)",
    "bollinger_breakout": "볼린저(52주·2σ) 돌파", "donchian": "52주 신고가·신저가", "stochastic": "스토캐스틱(52주)", "ichimoku": "일목균형표(9·26·52)",
    "momentum": "4주 등락률(가격 규칙)", "weekly_turn_alert": "주간 전환 알림", "reversal_7w": "7주 반전 지표",
}


def _ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def lines(p: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every indicator line the rules read, from log prices `p` (dates × regions). The charts draw exactly these."""
    sma = lambda n: p.rolling(n, min_periods=n).mean()
    std = lambda n: p.rolling(n, min_periods=n).std()
    high = lambda n: p.rolling(n, min_periods=n).max()
    low = lambda n: p.rolling(n, min_periods=n).min()
    macd = _ema(p, 26) - _ema(p, 52)
    delta = p.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 26, adjust=False, min_periods=26).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 26, adjust=False, min_periods=26).mean()
    tenkan, kijun = (high(9) + low(9)) / 2, (high(26) + low(26)) / 2
    return {
        "sma4": sma(4), "sma26": sma(26), "sma52": sma(52), "ema4": _ema(p, 4), "ema26": _ema(p, 26),
        "macd": macd, "macd_signal": _ema(macd, 9), "macd_zero": _ema(p, 19) - _ema(p, 39),
        "trix": _ema(_ema(_ema(p, 26), 26), 26).diff(),
        "rsi": 100 * up / (up + down).replace(0, np.nan),
        "bb_upper": sma(52) + 2 * std(52), "bb_lower": sma(52) - 2 * std(52), "high52": high(52), "low52": low(52),
        "stochastic": 100 * (p - low(52)) / (high(52) - low(52)).replace(0, np.nan),
        "tenkan": tenkan, "kijun": kijun, "span_a": (tenkan + kijun) / 2, "span_b": (high(52) + low(52)) / 2,
    }


def conditions(kb: KBPanel, regions: list[str]) -> tuple[pd.DatetimeIndex, dict]:
    """(dates, name -> (sell, buy) boolean arrays). A week without an observed price fires nothing."""
    logp = _log_price(kb, "sale", regions)
    p = logp.ffill(limit=4)
    seen = logp.notna().to_numpy()
    v = lines(p)
    out: dict = {}

    def add(name, sell, buy):
        sell, buy = np.asarray(sell), np.asarray(buy)
        out[name] = (sell & seen, buy & seen & ~sell)

    def band(name, diff, b):
        v = diff.to_numpy()
        add(name, v < -b, v > b)

    with np.errstate(invalid="ignore"):
        band("sma_price", p - v["sma26"], 0.005)
        band("sma_cross", v["sma4"] - v["sma26"], 0.005)
        band("ema_cross", v["ema4"] - v["ema26"], 0.005)
        band("macd_signal", v["macd"] - v["macd_signal"], 0.001)
        band("macd_zero", v["macd_zero"], 0.002)
        band("trix_zero", v["trix"], 0.0002)
        rsi = v["rsi"].to_numpy()
        add("rsi_trend", rsi < 20, rsi > 80)
        add("bollinger_breakout", p < v["bb_lower"], p > v["bb_upper"])
        add("donchian", p < v["low52"].shift(1), p > v["high52"].shift(1))
        k = v["stochastic"].to_numpy()
        add("stochastic", k < 20, k > 80)
        a, b = v["span_a"], v["span_b"]
        add("ichimoku", (p < np.minimum(a, b)) & (v["tenkan"] < v["kijun"]), (p > np.maximum(a, b)) & (v["tenkan"] > v["kijun"]))
        change = (p - p.shift(4)).to_numpy()
        add("momentum", change < -0.01, change > 0.005)
        alerts = turning_alerts(np.exp(logp)).to_numpy()
        add("weekly_turn_alert", alerts == 1, alerts == -1)
        scaled = logp.ffill(limit=1) * 100
        fired = {}
        for sign in (1, -1):
            signed = sign * scaled
            peak = signed.rolling(7, min_periods=7).max()
            qualifying = (signed.diff(13) >= 0.3) & logp.notna()
            fired[sign] = ((peak - signed) >= 0.2) & (signed.where(qualifying).rolling(7, min_periods=1).max() == peak)
        add("reversal_7w", fired[1], fired[-1])
    return p.index, out


def indicator_states(kb: KBPanel, regions: list[str]) -> dict[str, pd.DataFrame]:
    dates, rules = conditions(kb, regions)
    return {name: pd.DataFrame(states_from(sell, buy), index=dates, columns=regions) for name, (sell, buy) in rules.items()}


def region_table(kb: KBPanel, region: str, record: Path = RECORD) -> pd.DataFrame:
    """One row per indicator: state now, since when, and what that indicator did on 2019-2026 over all city / gu."""
    results = json.loads(record.read_text(encoding="utf-8"))["results"] if record.exists() else {}
    rows = []
    for name, states in indicator_states(kb, [region]).items():
        now = current(states).loc[region]
        past = results.get(name, {})
        rows.append({"지표": LABELS[name], "지금": "매수·보유" if now["hold"] else "매도·관망",
                     "전환일": None if pd.isna(now["since"]) else now["since"].date(),
                     "검증 연수익(%)": past.get("annual_pct"), "최대 낙폭(%)": past.get("max_drawdown_pct"), "싸게 되산 비율(%)": past.get("rebought_cheaper_pct")})
    return pd.DataFrame(rows).sort_values("검증 연수익(%)", ascending=False, na_position="last").reset_index(drop=True)
