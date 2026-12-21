"""Rule-based technical signals on a single price series, each validated on its own forward returns."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


ALPHA = 0.05  # Holm-adjusted threshold of the single pre-specified test
MIN_INDEPENDENT_EVENTS = 10  # fewer non-overlapping events: judgement withheld


@dataclass(frozen=True)
class IndicatorResult:
    frame: pd.DataFrame
    passed_summary: pd.DataFrame
    passed_events: pd.DataFrame
    summary: pd.DataFrame | None = None  # every signal with its status, not only the ones that passed
    period: dict | None = None  # the weeks that were actually evaluated


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_indicator_frame(series: pd.Series) -> pd.DataFrame:
    value = series.astype(float)
    frame = pd.DataFrame({"date": value.index, "value": value.to_numpy(dtype=float)})
    frame["ma13"] = value.rolling(13, min_periods=8).mean().to_numpy()
    frame["ma26"] = value.rolling(26, min_periods=13).mean().to_numpy()
    frame["ma52"] = value.rolling(52, min_periods=26).mean().to_numpy()
    bb_mid = value.rolling(20, min_periods=12).mean()
    bb_std = value.rolling(20, min_periods=12).std()
    frame["bb_mid"] = bb_mid.to_numpy()
    frame["bb_upper"] = (bb_mid + 2 * bb_std).to_numpy()
    frame["bb_lower"] = (bb_mid - 2 * bb_std).to_numpy()
    ema12 = value.ewm(span=12, adjust=False).mean()
    ema26 = value.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    frame["macd"] = macd.to_numpy()
    frame["macd_signal"] = macd.ewm(span=9, adjust=False).mean().to_numpy()
    frame["rsi14"] = _rsi(value, 14).to_numpy()
    high9 = value.rolling(9, min_periods=9).max()
    low9 = value.rolling(9, min_periods=9).min()
    tenkan = (high9 + low9) / 2
    high26 = value.rolling(26, min_periods=26).max()
    low26 = value.rolling(26, min_periods=26).min()
    kijun = (high26 + low26) / 2
    high52 = value.rolling(52, min_periods=52).max()
    low52 = value.rolling(52, min_periods=52).min()
    frame["tenkan"] = tenkan.to_numpy()
    frame["kijun"] = kijun.to_numpy()
    frame["span_a"] = ((tenkan + kijun) / 2).to_numpy()
    frame["span_b"] = ((high52 + low52) / 2).to_numpy()
    rolling_mean = value.rolling(26, min_periods=13).mean()
    rolling_std = value.rolling(26, min_periods=13).std()
    frame["zscore26"] = ((value - rolling_mean) / rolling_std.replace(0, np.nan)).to_numpy()
    frame["momentum13"] = value.pct_change(13).to_numpy()
    return frame


def _indicator_definitions(indicators: pd.DataFrame) -> list[tuple[str, str, str, pd.Series]]:
    value = indicators["value"]
    prev_macd = indicators["macd"].shift(1)
    prev_signal = indicators["macd_signal"].shift(1)
    return [
        ("Bollinger", "하단 이탈", "bullish", value <= indicators["bb_lower"]),
        ("Bollinger", "상단 돌파", "bearish", value >= indicators["bb_upper"]),
        (
            "MACD",
            "상향 교차",
            "bullish",
            (indicators["macd"] > indicators["macd_signal"]) & (prev_macd <= prev_signal),
        ),
        (
            "MACD",
            "하향 교차",
            "bearish",
            (indicators["macd"] < indicators["macd_signal"]) & (prev_macd >= prev_signal),
        ),
        ("RSI", "과매도", "bullish", indicators["rsi14"] <= 35),
        ("RSI", "과열", "bearish", indicators["rsi14"] >= 65),
        (
            "Ichimoku",
            "구름 상단 우위",
            "bullish",
            (value > indicators[["span_a", "span_b"]].max(axis=1)) & (indicators["tenkan"] > indicators["kijun"]),
        ),
        (
            "Ichimoku",
            "구름 하단 약세",
            "bearish",
            (value < indicators[["span_a", "span_b"]].min(axis=1)) & (indicators["tenkan"] < indicators["kijun"]),
        ),
        ("Z-score", "저평가", "bullish", indicators["zscore26"] <= -1.5),
        ("Z-score", "고평가", "bearish", indicators["zscore26"] >= 1.5),
        (
            "Momentum",
            "13주 모멘텀 전환",
            "bullish",
            (indicators["momentum13"] > 0) & (indicators["momentum13"].shift(1) <= 0),
        ),
        (
            "Momentum",
            "13주 모멘텀 둔화",
            "bearish",
            (indicators["momentum13"] < 0) & (indicators["momentum13"].shift(1) >= 0),
        ),
    ]


def _non_overlapping(valid: pd.Series, spacing: int) -> np.ndarray:
    """Positions of signal weeks kept so that no two kept signals are closer than `spacing` weeks: their forward-return windows then do not overlap."""
    kept, last = [], -10**9
    for pos in np.flatnonzero(valid.to_numpy()):
        if pos - last >= spacing:
            kept.append(pos)
            last = pos
    return np.asarray(kept, dtype=int)


def _holm(p_values: list[float]) -> list[float]:
    """Holm step-down over the whole list (a missing p counts as 1 in the ordering and stays missing)."""
    m = len(p_values)
    raw = np.array([1.0 if not np.isfinite(p) else p for p in p_values])
    adjusted, running = np.empty(m), 0.0
    for rank, i in enumerate(np.argsort(raw, kind="stable")):
        running = max(running, min(1.0, (m - rank) * raw[i]))
        adjusted[i] = running
    return [float(adjusted[i]) if np.isfinite(p_values[i]) else float("nan") for i in range(m)]


def evaluate_indicators(series: pd.Series, horizon: int) -> IndicatorResult:
    """Each signal is judged by one pre-specified test: a one-sided t-test that the mean signed forward return is above ZERO, on signal weeks thinned so
    that their forward windows do not overlap (overlapping windows would make the usual p-value far too small). Holm correction over all signals;
    significant means Holm p < 0.05. Fewer than 10 non-overlapping signals: judgement withheld. The hit rate is shown but does not decide anything.

    This is significance against zero, not evidence of predictive power beyond the market: in a rising market a bullish signal can be "significant"
    simply because prices rose after any week. `excess_vs_market_pct` (mean signed forward return of the signal weeks minus that of all weeks with a
    known outcome, in percentage points) is shown next to it as a descriptive reference; it is not tested and does not decide anything."""
    indicators = compute_indicator_frame(series)
    forward_horizon = min(13, horizon)
    future_return = indicators["value"].shift(-forward_horizon) / indicators["value"] - 1.0
    summary_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    masks: dict[tuple[str, str], pd.Series] = {}

    for indicator, signal_name, direction, mask in _indicator_definitions(indicators):
        valid = mask.fillna(False) & future_return.notna()
        signal_returns = future_return.loc[valid]
        signed_all = -signal_returns if direction == "bearish" else signal_returns
        hit = signal_returns < 0 if direction == "bearish" else signal_returns > 0
        sample_size = int(valid.sum())
        sign = -1.0 if direction == "bearish" else 1.0
        market_mean = float(future_return.mean()) if future_return.notna().any() else np.nan
        independent = signed_all.iloc[np.searchsorted(np.flatnonzero(valid.to_numpy()), _non_overlapping(valid, forward_horizon))] if sample_size else signed_all
        n_nonoverlap = int(len(independent))
        p_primary = np.nan
        if n_nonoverlap >= MIN_INDEPENDENT_EVENTS and independent.std(ddof=1) > 0:
            try:
                p_primary = float(stats.ttest_1samp(independent, 0.0, alternative="greater").pvalue)
            except TypeError:  # old scipy without `alternative`
                t = stats.ttest_1samp(independent, 0.0)
                p_primary = float(t.pvalue / 2.0 if t.statistic > 0 else 1 - t.pvalue / 2.0)
        summary_rows.append(
            {
                "indicator": indicator,
                "signal": signal_name,
                "direction": "상승 기대" if direction == "bullish" else "하락/둔화 경계",
                "samples": sample_size,
                "nonoverlapping_events": n_nonoverlap,
                "hit_rate_pct": float(hit.mean() * 100.0) if sample_size else 0.0,
                "mean_forward_return_pct": float(signal_returns.mean() * 100.0) if sample_size else np.nan,
                "excess_vs_market_pct": float(sign * (signal_returns.mean() - market_mean) * 100.0) if sample_size else np.nan,
                "p_value": p_primary,
            }
        )
        masks[(indicator, signal_name)] = mask.fillna(False)
    p_holm = _holm([r["p_value"] for r in summary_rows])
    for row, p in zip(summary_rows, p_holm):
        row["p_holm"] = p
        row["status"] = ("판단 보류(표본 부족)" if row["nonoverlapping_events"] < MIN_INDEPENDENT_EVENTS or not np.isfinite(row["p_value"])
                         else "통계적으로 유의" if p < ALPHA else "근거 부족")
        row["passed"] = row["status"] == "통계적으로 유의"
        if row["passed"]:
            direction = "bearish" if row["direction"] != "상승 기대" else "bullish"
            signal_dates = indicators.loc[masks[(row["indicator"], row["signal"])], ["date", "value"]].copy()
            signal_dates["indicator"], signal_dates["signal"], signal_dates["direction"] = row["indicator"], row["signal"], direction
            event_rows.append(signal_dates)

    summary = pd.DataFrame(summary_rows)
    passed_summary = (
        summary.loc[summary["passed"]]
        .sort_values(["p_holm", "nonoverlapping_events"], ascending=[True, False])
        .reset_index(drop=True)
    )
    passed_events = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame()
    dates = indicators["date"]
    evaluated = dates[future_return.notna()]
    period = {"series_start": dates.iloc[0], "series_end": dates.iloc[-1], "forward_weeks": forward_horizon, "tests": len(summary_rows),
              "eval_start": evaluated.iloc[0] if len(evaluated) else None, "eval_end": evaluated.iloc[-1] if len(evaluated) else None,
              "weeks": int(future_return.notna().sum())}
    return IndicatorResult(frame=indicators, passed_summary=passed_summary, passed_events=passed_events, summary=summary, period=period)
