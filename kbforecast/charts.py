"""Plotly figures for the dashboard: indicator lines with their buy / sell turns, and bar charts for what used to be tables only.

The indicator lines are the ones the rules read (`indicator_signals.lines`) and the triangles are those rules' own state changes, so a chart
and the signal table cannot disagree. Lines are computed on the whole history and then cut to the window shown.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import indicator_signals
from .kb_panel import KBPanel
from .signals import _log_price, current

INK, MUTED = "#263238", "#9a9a9a"
BLUE, ORANGE, VIOLET = "#2a78d6", "#f47230", "#6a4ce2"
BUY, SELL = "#008300", "#d63b3b"
HOLD_CELL, WAIT_CELL = "#2e8b57", "#f4c7c3"  # they differ in lightness too, for readers who cannot tell the hues apart
VERDICT_COLORS = {"매수·보유": HOLD_CELL, "매도·관망": "#e57373", "엇갈림": "#eda100"}


def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified", dragmode=False,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
    return fig


def _window(frame, weeks: int | None):
    return frame if weeks is None else frame.iloc[-weeks:]


def _line(x, y, name: str, color: str, width: float = 1.5, dash: str | None = None, **kwargs) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width, dash=dash), **kwargs)


def _turns(state: pd.Series, at: pd.Series, weeks: int | None, legend: bool) -> list[go.Scatter]:
    """▲ where the rule turned to holding and ▼ where it turned away, drawn at the height of the line `at`."""
    turned = state.astype(int).diff()
    out = []
    for value, symbol, color, label in ((1, "triangle-up", BUY, "매수 전환"), (-1, "triangle-down", SELL, "매도 전환")):
        dates = _window(turned, weeks)
        dates = dates.index[dates == value]
        out.append(go.Scatter(x=dates, y=at.reindex(dates), mode="markers", name=label, legendgroup=label, showlegend=legend,
                              marker=dict(symbol=symbol, color=color, size=12, line=dict(color="#ffffff", width=1))))
    return out


def indicator_data(kb: KBPanel, region: str) -> tuple[pd.Series, dict[str, pd.Series], dict[str, pd.Series]]:
    """(index level, indicator lines, rule states) of the panel's "sale" frame for one region."""
    logp = _log_price(kb, "sale", [region]).ffill(limit=4)
    lines = {name: frame[region] for name, frame in indicator_signals.lines(logp).items()}
    states = {name: frame[region] for name, frame in indicator_signals.indicator_states(kb, [region]).items()}
    return np.exp(logp[region]), lines, states


def trend_figure(price: pd.Series, lines: dict[str, pd.Series], states: dict[str, pd.Series], weeks: int | None) -> go.Figure:
    """Price with moving averages, then MACD, TRIX, RSI and stochastic, each with the turns of its rule."""
    titles = ("지수·이동평균 4·26·52주 (▲▼ 4·26 교차)", "MACD 26·52·9 (▲▼ 신호선 교차)", "TRIX 26 (▲▼ 0선)", "RSI 26 (기준 20·80)", "스토캐스틱 52주 (기준 20·80)")
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, row_heights=[0.40, 0.20, 0.14, 0.13, 0.13], vertical_spacing=0.045, subplot_titles=titles)
    x = _window(price, weeks).index
    w = lambda s: _window(s, weeks).to_numpy()
    fig.add_trace(_line(x, w(price), "지수", INK, 2.5), row=1, col=1)
    for name, label, color in (("sma4", "4주 이평", BLUE), ("sma26", "26주 이평", ORANGE), ("sma52", "52주 이평", VIOLET)):
        fig.add_trace(_line(x, w(np.exp(lines[name])), label, color), row=1, col=1)
    for trace in _turns(states["sma_cross"], price, weeks, True):
        fig.add_trace(trace, row=1, col=1)

    histogram = (lines["macd"] - lines["macd_signal"]) * 100
    fig.add_trace(go.Bar(x=x, y=w(histogram), name="MACD - 신호선", marker_color=np.where(w(histogram) >= 0, "#9ccc9c", "#f0a6a0"), showlegend=False), row=2, col=1)
    fig.add_trace(_line(x, w(lines["macd"] * 100), "MACD", BLUE, 2), row=2, col=1)
    fig.add_trace(_line(x, w(lines["macd_signal"] * 100), "MACD 신호선", ORANGE), row=2, col=1)
    for trace in _turns(states["macd_signal"], lines["macd"] * 100, weeks, False):
        fig.add_trace(trace, row=2, col=1)

    trix = lines["trix"] * 100
    fig.add_trace(_line(x, w(trix), "TRIX 기울기", BLUE, 2, showlegend=False), row=3, col=1)
    for trace in _turns(states["trix_zero"], trix, weeks, False):
        fig.add_trace(trace, row=3, col=1)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1), row=3, col=1)

    for row, name, label in ((4, "rsi", "RSI"), (5, "stochastic", "스토캐스틱")):
        fig.add_trace(_line(x, w(lines[name]), label, BLUE, 2, showlegend=False), row=row, col=1)
        for level in (20, 80):
            fig.add_hline(y=level, line=dict(color=MUTED, width=1, dash="dot"), row=row, col=1)
        fig.update_yaxes(range=[-6, 106], tickvals=[20, 50, 80], row=row, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    fig.update_yaxes(title_text="%/주", row=3, col=1)
    _layout(fig, 1150)
    fig.update_layout(margin=dict(t=80), legend=dict(y=1.035), bargap=0)
    return fig


def band_figure(price: pd.Series, lines: dict[str, pd.Series], weeks: int | None) -> go.Figure:
    """Bollinger bands with the 52-week high / low, and the Ichimoku cloud."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        subplot_titles=("볼린저 52주·2σ · 52주 최고·최저", "일목균형표 9·26·52 (음영 = 구름대)"))
    x = _window(price, weeks).index
    e = lambda name: _window(np.exp(lines[name]), weeks).to_numpy()
    fig.add_trace(_line(x, e("bb_upper"), "볼린저 상단", "rgba(42,120,214,0.45)", 1), row=1, col=1)
    fig.add_trace(_line(x, e("bb_lower"), "볼린저 하단", "rgba(42,120,214,0.45)", 1, fill="tonexty", fillcolor="rgba(42,120,214,0.10)"), row=1, col=1)
    fig.add_trace(_line(x, e("high52"), "52주 최고", ORANGE, 1.2, "dot"), row=1, col=1)
    fig.add_trace(_line(x, e("low52"), "52주 최저", VIOLET, 1.2, "dot"), row=1, col=1)
    fig.add_trace(_line(x, _window(price, weeks).to_numpy(), "지수", INK, 2.5, legendgroup="price"), row=1, col=1)
    fig.add_trace(_line(x, e("span_a"), "선행 A", "rgba(154,154,154,0.6)", 1), row=2, col=1)
    fig.add_trace(_line(x, e("span_b"), "선행 B", "rgba(154,154,154,0.6)", 1, fill="tonexty", fillcolor="rgba(154,154,154,0.25)"), row=2, col=1)
    fig.add_trace(_line(x, e("tenkan"), "전환선", BLUE, 1.2), row=2, col=1)
    fig.add_trace(_line(x, e("kijun"), "기준선", ORANGE, 1.2), row=2, col=1)
    fig.add_trace(_line(x, _window(price, weeks).to_numpy(), "지수", INK, 2.5, legendgroup="price", showlegend=False), row=2, col=1)
    _layout(fig, 640)
    fig.update_layout(margin=dict(t=90), legend=dict(y=1.07))
    return fig


def timeline_figure(states: dict[str, pd.Series], labels: dict[str, str], order: list[str], weeks: int | None) -> go.Figure:
    """One row per rule: green weeks = buy / hold, pale red weeks = sell / wait. `order` runs from the top row down."""
    names = [n for n in order if n in states]
    z = np.array([_window(states[n], weeks).astype(int).to_numpy() for n in names])
    x = _window(states[names[0]], weeks).index
    now = current(pd.DataFrame({n: states[n] for n in names}))
    y = [f"{labels.get(n, n)}  {'● 보유' if now.at[n, 'hold'] else '○ 관망'}" for n in names]
    fig = go.Figure(go.Heatmap(x=x, y=y, z=z, zmin=0, zmax=1, colorscale=[[0, WAIT_CELL], [0.5, WAIT_CELL], [0.5, HOLD_CELL], [1, HOLD_CELL]], showscale=False, ygap=3,
                               customdata=np.where(z == 1, "매수·보유", "매도·관망"), hovertemplate="%{x|%Y-%m-%d} · %{y}<br>%{customdata}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=80 + 27 * len(names), margin=dict(l=10, r=10, t=10, b=10), dragmode=False)
    return fig


def _bars(labels: list, values: np.ndarray, colors, height: int, unit: str = "%", error: dict | None = None) -> go.Figure:
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors, error_x=error,
                           text=[f"{v:+.1f}{unit}" for v in values], textposition="inside", insidetextanchor="start"))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), bargap=0.25)
    return fig


def momentum_figure(top: pd.DataFrame, selected: str) -> go.Figure:
    """26-week change of the leading regions, coloured by their buy / sell verdict (`top`: rows of selection.ranking)."""
    labels = [f"▶ {r}" if r == selected else str(r) for r in top.index]
    fig = _bars(labels, top["sale_pct"].to_numpy(dtype=float), [VERDICT_COLORS.get(v, MUTED) for v in top["verdict"]], 60 + 24 * len(top))
    fig.update_traces(customdata=top["verdict"].to_numpy(), hovertemplate="%{y}: %{x:+.1f}% · %{customdata}<extra></extra>")
    return fig


def horizon_figure(table: pd.DataFrame) -> go.Figure:
    """Forecast cumulative return by horizon with its 90% interval (`table`: h, pred_pct, lo_pct, hi_pct)."""
    pred, lo, hi = (table[c].to_numpy(dtype=float) for c in ("pred_pct", "lo_pct", "hi_pct"))
    fig = go.Figure(go.Bar(x=[f"{int(h)}주" for h in table["h"]], y=pred, marker_color=np.where(pred >= 0, BUY, SELL), opacity=0.8,
                           error_y=dict(type="data", symmetric=False, array=np.nan_to_num(hi - pred), arrayminus=np.nan_to_num(pred - lo), color=INK, thickness=1),
                           customdata=np.c_[lo, hi], hovertemplate="%{x}: %{y:+.2f}% (구간 %{customdata[0]:+.1f} ~ %{customdata[1]:+.1f}%)<extra></extra>"))
    fig.add_trace(go.Scatter(x=[f"{int(h)}주" for h in table["h"]], y=pred, mode="text", text=[f"{v:+.1f}%" for v in pred], textposition="middle right", showlegend=False, hoverinfo="skip"))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="누적 변화율(%)", showlegend=False)
    return fig


def ranked_forecast_figure(view: pd.DataFrame, selected: str) -> go.Figure:
    """Every listed region's forecast return, best first (`view`: 지역, 예측 수익률(%), 하단(%), 상단(%))."""
    data = view.sort_values("예측 수익률(%)", ascending=False)
    values = data["예측 수익률(%)"].to_numpy(dtype=float)
    labels = [f"▶ {r}" if r == selected else str(r) for r in data["지역"]]
    colors = [INK if r == selected else (BUY if v >= 0 else SELL) for r, v in zip(data["지역"], values)]
    return _bars(labels, values, colors, max(260, 60 + 20 * len(data)))


def error_figure(table: pd.DataFrame, columns: dict[str, str]) -> go.Figure:
    """Mean absolute error of the model next to the naive baselines, by horizon (`table`: rows of one region set from validation_table)."""
    fig = go.Figure()
    x = [f"{int(h)}주" for h in table["예측 기간(주)"]]
    for (column, label), color in zip(columns.items(), (BLUE, ORANGE, MUTED, VIOLET)):
        if column in table:
            fig.add_trace(go.Bar(x=x, y=table[column], name=label, marker_color=color, text=[f"{v:.1f}" for v in table[column]], textposition="outside"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), barmode="group", yaxis_title="평균오차(%p, 낮을수록 좋음)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    return fig
