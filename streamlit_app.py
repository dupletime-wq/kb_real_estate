from __future__ import annotations

from pathlib import Path
import hashlib
import json
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from plotly.subplots import make_subplots
import streamlit as st

from kbforecast.engine import ENGINE_VERSION, EngineFit, fit_engine, forecast_region, recommended_workers, validation_summary
from kbforecast.hub import HubData, HubReport, extend_kb_panel, fetch_hub
from kbforecast.hub_panel import REGIONS as HUB_REGIONS, load_hub_panel
from kbforecast import bundle, charts, downturn, indicator_signals, selection, signals
from kbforecast.timing import SELL, observed_prices, turning_alerts
from kbforecast.indicators import IndicatorResult, evaluate_indicators
from kbforecast.kb_panel import KBPanel, parse_kb_panel, seoul_region_keys
from kbforecast.macro import ecos_api_key, load_macro, macro_weekly
from kbforecast.relative_momentum import HORIZONS as RM_HORIZONS, apply_relative_momentum_interval, candidate_path, late_surge
from kbforecast.sale_signals import DESTINATIONS, HORIZON, apply_diffusion, reversal_state
from kbforecast.report import validation_table
from kbforecast.stat_validation import display_table, forward_status, run_family
from kbforecast.overlay import RateSeries, load_base_rate, load_cd91, scenario_adjustments

APP_TITLE = "KB 부동산 시세 예측 대시보드"
BUNDLE_URL = "https://raw.githubusercontent.com/dupletime-wq/kb_real_estate/app-bundle/bundle.npz"
CACHE_DIR = Path(".cache")
HUB_TTL_SECONDS = 6 * 3600
HORIZONS = (13, 26, 52, 104)
PROVINCE_ORDER = (
    "서울특별시", "경기도", "인천광역시", "부산광역시", "대구광역시", "대전광역시", "울산광역시", "(구)광주광역시",
    "전남광주통합특별시", "세종특별자치시", "강원특별자치도", "충청북도", "충청남도", "전북특별자치도",
    "(구)전라남도", "경상북도", "경상남도", "제주도",
)


# ----------------------------------------------------------------------------- data / engine plumbing
@st.cache_data(show_spinner=False)
def load_panel(file_bytes: bytes) -> KBPanel:
    return parse_kb_panel(file_bytes)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_latest_panel() -> KBPanel:
    """The whole weekly panel straight from the KB data hub, shared by every visitor for six hours. Errors are not cached."""
    return load_hub_panel()


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_view_panel() -> KBPanel:
    """The Seoul / Gyeonggi part of the weekly panel from the data hub (about a third of the requests of the whole panel)."""
    return load_hub_panel(spec=bundle.view_spec(json.loads(HUB_REGIONS.read_text(encoding="utf-8"))))


@st.cache_data(show_spinner=False, ttl=3600)
def load_bundle_bytes() -> bytes:
    """This week's nationwide fit, as published by the weekly run. Errors are not cached."""
    response = requests.get(BUNDLE_URL, timeout=30)
    response.raise_for_status()
    return response.content


@st.cache_data(show_spinner=False, ttl=3600)
def read_bundle(content: bytes, _kb: KBPanel, fingerprint: str) -> bundle.Bundle:
    return bundle.read(content, _kb)


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def load_rate(api_key: str) -> RateSeries:
    return load_base_rate(api_key or None)


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def load_cd(api_key: str) -> RateSeries:
    return load_cd91(api_key or None)


def _hub_data(kb: KBPanel) -> HubData:
    """Hub download (about 1~2 minutes) cached on disk for a few hours."""
    path = CACHE_DIR / "hub_raw.pkl"
    try:
        if path.exists() and time.time() - path.stat().st_mtime < HUB_TTL_SECONDS:
            return pickle.loads(path.read_bytes())
    except Exception:
        pass
    hub = fetch_hub(kb.hierarchy)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(hub))
    except Exception:
        pass
    return hub


def extend_with_hub(kb: KBPanel) -> tuple[KBPanel, HubReport | None, str | None]:
    """Append the weeks KB 데이터허브 has published after the workbook. Never raises: on any problem the workbook is used as is."""
    store = st.session_state.setdefault("hub_ext", {})
    if kb.fingerprint in store:
        return store[kb.fingerprint]
    try:
        with st.status("KB 데이터허브에서 워크북 이후의 최신 주간 자료를 확인하는 중입니다 (1~2분, 이후 캐시).", expanded=False) as status:
            extended, report = extend_kb_panel(kb, _hub_data(kb))
            status.update(label=report.message, state="complete" if report.applied else "error")
        result: tuple[KBPanel, HubReport | None, str | None] = (extended, report, None if report.applied else report.message)
    except Exception as exc:  # noqa: BLE001 - the workbook alone is always a valid input
        result = (kb, None, f"KB 데이터허브 자료를 가져오지 못해 업로드한 파일만 사용합니다 ({exc})")
    store[kb.fingerprint] = result
    return result


def _engine_cache_path(fingerprint: str, target: str, use_macro: bool, rate: RateSeries | None, cd: RateSeries | None = None) -> Path:
    macro_tag = "macro" if use_macro else "base"
    rate_tag = f"rate{rate.known_through:%Y%m%d}" if rate is not None else "norate"
    if cd is not None:
        rate_tag += f"cd{cd.known_through:%Y%m%d}"
    tag = hashlib.sha1(fingerprint.encode()).hexdigest()[:12]  # includes the hub extension date
    return CACHE_DIR / f"engine_{tag}_{target}_{macro_tag}_{rate_tag}_{ENGINE_VERSION}.pkl"


def _load_engine_from_disk(path: Path) -> EngineFit | None:
    try:
        if path.exists():
            return pickle.loads(path.read_bytes())
    except Exception:
        return None
    return None


def _save_engine_to_disk(path: Path, fit: EngineFit) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(fit))
    except Exception:
        pass  # read-only filesystems just skip the persistent cache


def get_engine(
    kb: KBPanel, target: str, use_macro: bool, api_key: str, rate: RateSeries | None = None, cd: RateSeries | None = None
) -> tuple[EngineFit | None, list[str]]:
    """Fit (or reuse) the pooled engine for this workbook. Returns (fit, warnings)."""
    key = (kb.fingerprint, target, use_macro, rate.known_through if rate is not None else None, cd.known_through if cd is not None else None)
    store = st.session_state.setdefault("engine_fits", {})
    if key in store:
        return store[key], []
    warnings: list[str] = []
    path = _engine_cache_path(kb.fingerprint, target, use_macro, rate, cd)
    fit = _load_engine_from_disk(path)
    if fit is None:
        model_kb = kb if target == "sale" else kb.swap_target()
        macro_w = None
        if use_macro:
            macro, problems = load_macro(api_key, cache_dir=CACHE_DIR / "ecos")
            warnings.extend(problems)
            if macro:
                macro_w = macro_weekly(macro, model_kb.sale.index)
            else:
                use_macro = False
        with st.status("전국 패널 예측 엔진을 학습하고 검증하는 중입니다 (파일당 최초 1회, 여러 CPU가 있으면 약 1분, 아니면 2~4분).", expanded=True) as status:
            bar = st.progress(0.0, text="준비 중")

            def progress(done: int, total: int, message: str) -> None:
                bar.progress(min(1.0, done / max(total, 1)), text=message)

            fit = fit_engine(model_kb, macro_w, use_macro=use_macro, rate=rate, cd=cd, progress=progress, target=target, workers=recommended_workers())
            status.update(label="예측 엔진 준비 완료", state="complete", expanded=False)
        _save_engine_to_disk(path, fit)
    store[key] = fit
    return fit, warnings


# ----------------------------------------------------------------------------- formatting helpers
def _format_pct(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):,.{digits}f}%"


def _format_value(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):,.{digits}f}"


def _series(kb: KBPanel, target: str, region: str) -> pd.Series:
    panel = kb.sale if target == "sale" else kb.jeonse
    return panel[region].dropna()


def region_groups(kb: KBPanel) -> dict[str, list[str]]:
    h = kb.hierarchy
    groups: dict[str, list[str]] = {}
    agg = [k for k in h.index[h["level"] == "agg"]]
    groups["집계 지수 (전국·수도권 등)"] = agg
    for province in PROVINCE_ORDER:
        keys = [k for k in h.index if (h.loc[k, "province"] == province or k == province) and h.loc[k, "level"] != "agg"]
        keys = [k for k in keys if k in kb.sale.columns and kb.sale[k].notna().sum() >= 120]
        if keys:
            groups[province] = keys
    return groups


# ----------------------------------------------------------------------------- charts
def make_forecast_chart(history: pd.Series, path: pd.DataFrame, y_title: str, candidate: pd.DataFrame | None = None) -> go.Figure:
    history = history.tail(420)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines", name="실제 지수", line=dict(color="#263238", width=2)))
    fig.add_trace(go.Scatter(x=path["date"], y=path["p90"], mode="lines", line=dict(color="rgba(30,136,229,0)"), hoverinfo="skip", showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=path["date"], y=path["p10"], mode="lines", name="예측구간", fill="tonexty",
            fillcolor="rgba(30,136,229,0.16)", line=dict(color="rgba(30,136,229,0)"),
        )
    )
    fig.add_trace(go.Scatter(x=path["date"], y=path["p50"], mode="lines", name="예측 중앙값", line=dict(color="#1e88e5", width=3)))
    if candidate is not None and not candidate.empty:
        fig.add_trace(go.Scatter(x=candidate["date"], y=candidate["level"], mode="lines", name="상대 모멘텀 후보 경로(실험)", line=dict(color="#e65100", width=3, dash="dash")))
    fig.update_layout(
        height=470, margin=dict(l=20, r=20, t=40, b=20), hovermode="x unified", yaxis_title=y_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def make_comparison_chart(kb: KBPanel) -> go.Figure:
    names = [n for n in ("전국", "수도권", "서울특별시", "강북14개구", "강남11개구") if n in kb.sale.columns]
    rows = []
    for name in names:
        s = kb.sale[name].dropna()
        rows.append(
            {
                "region": name,
                "13주 변화율": (s.iloc[-1] / s.iloc[-14] - 1) * 100 if len(s) > 14 else np.nan,
                "52주 변화율": (s.iloc[-1] / s.iloc[-53] - 1) * 100 if len(s) > 53 else np.nan,
            }
        )
    data = pd.DataFrame(rows).melt(id_vars="region", var_name="period", value_name="ret")
    colors = {"13주 변화율": "#00897b", "52주 변화율": "#f9a825"}
    fig = go.Figure()
    for period, group in data.groupby("period"):
        fig.add_trace(
            go.Bar(x=group["region"], y=group["ret"], name=period, marker_color=colors.get(period, "#546e7a"),
                   text=[_format_pct(v, 2) for v in group["ret"]], textposition="outside")
        )
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=30, b=20), barmode="group", yaxis_title="변화율",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    return fig


def make_contribution_chart(contrib: pd.Series) -> go.Figure:
    contrib = contrib.sort_values()
    colors = ["#c62828" if v < 0 else "#2e7d32" for v in contrib.values]
    fig = go.Figure(go.Bar(x=contrib.values, y=contrib.index, orientation="h", marker_color=colors,
                           text=[f"{v:+.2f}%p" for v in contrib.values], textposition="outside"))
    span = float(np.abs(contrib.values).max()) or 1.0
    fig.update_traces(cliponaxis=False)
    fig.update_layout(height=280, margin=dict(l=20, r=60, t=20, b=20), xaxis_title="예측 수익률 기여도 (%p)",
                      xaxis_range=[min(0.0, float(contrib.min())) - span * 0.25, max(0.0, float(contrib.max())) + span * 0.25])
    return fig


def make_sentiment_chart(kb: KBPanel, region: str) -> go.Figure | None:
    if not kb.sentiment:
        return None
    scope = kb.hierarchy.loc[region, "sentiment_scope"] if region in kb.hierarchy.index else "전국"
    labels = {"buyer": "매수우위지수", "sale_txn": "매매거래활발지수", "jeonse_supply": "전세수급지수", "jeonse_txn": "전세거래활발지수"}
    fig = make_subplots(rows=2, cols=2, subplot_titles=[labels[k] for k in labels if k in kb.sentiment], vertical_spacing=0.16)
    for i, key in enumerate([k for k in labels if k in kb.sentiment]):
        frame = kb.sentiment[key]
        if scope not in frame.columns:
            continue
        s = frame[scope].dropna().tail(156)
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", showlegend=False, line=dict(width=2)), row=i // 2 + 1, col=i % 2 + 1)
    fig.update_layout(height=430, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def make_technical_chart(history: pd.Series, ind: IndicatorResult) -> go.Figure:
    indicators = ind.frame.tail(420)
    passed = ind.passed_summary
    events = ind.passed_events.copy()
    active = set(passed["indicator"]) if not passed.empty else set()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["value"], name="지수", line=dict(color="#263238", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["ma13"], name="MA13", line=dict(color="#7e57c2", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["ma26"], name="MA26", line=dict(color="#5d4037", width=1)), row=1, col=1)
    if "Bollinger" in active:
        fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["bb_upper"], name="Bollinger 상단", line=dict(color="rgba(0,137,123,0.45)", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["bb_lower"], name="Bollinger 하단", line=dict(color="rgba(0,137,123,0.45)", width=1),
                                 fill="tonexty", fillcolor="rgba(0,137,123,0.08)"), row=1, col=1)
    if "Ichimoku" in active:
        fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["span_a"], name="Ichimoku Span A", line=dict(color="#ef6c00", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["span_b"], name="Ichimoku Span B", line=dict(color="#6d4c41", width=1)), row=1, col=1)
    if not events.empty:
        events = events.loc[events["date"] >= indicators["date"].min()]
        for direction, symbol, color, label in (("bullish", "triangle-up", "#2e7d32", "통과 상승 신호"), ("bearish", "triangle-down", "#c62828", "통과 경계 신호")):
            sub = events.loc[events["direction"] == direction]
            if not sub.empty:
                fig.add_trace(go.Scatter(x=sub["date"], y=sub["value"], mode="markers", name=label,
                                         marker=dict(symbol=symbol, color=color, size=9), text=sub["indicator"] + " " + sub["signal"]), row=1, col=1)
    fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["macd"], name="MACD (12·26·9)", line=dict(color="#1565c0", width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["macd_signal"], name="MACD Signal", line=dict(color="#ef6c00", width=1)), row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=20, r=20, t=35, b=20), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig.update_yaxes(title_text="KB 가격지수", row=1, col=1)
    fig.update_yaxes(title_text="MACD", row=2, col=1)
    return fig


def _style() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; }
        .app-note { padding: .75rem .9rem; border: 1px solid #d7dee8; border-radius: 8px; background: #f8fafc; color: #334155; font-size: .92rem; }
        div[data-testid="stMetric"] { border: 1px solid #e2e8f0; border-radius: 8px; padding: .75rem .85rem; background: #fff; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------- tabs
def _overlay_note(fit: EngineFit, region: str, horizon: int) -> None:
    """Explain the Seoul policy-rate adjustment for the selected region's forecast (only shown when it applies)."""
    if not fit.overlay:
        return
    anchor = min(fit.anchors, key=lambda a: abs(a - horizon))
    info = fit.overlay.get(anchor)
    if region not in seoul_region_keys(fit.hierarchy):
        return
    if info is None:
        limit = fit.settings.get("overlay_max_horizon")
        if limit is not None and anchor > limit:
            st.caption(f"서울 금리 보정은 {limit}주 이하 예측에만 적용합니다. {anchor}주 예측은 보정 없이 모델 예측 그대로입니다 (과거 검증에서 이 기간에는 보정이 오차를 줄이지 못했습니다).")
        return
    try:
        live = fit.predictions[anchor].xs(fit.last_date, level="date").loc[region]
    except KeyError:
        return
    adj = float(live.get("overlay", 0.0)) * 100

    def pp(v: float) -> str:
        return "확인 불가" if pd.isna(v) else f"{v:+.2f}%p"

    cd_text = f", CD91 {pp(info['cd_change_26w'])}" if info.get("cd_known_through") else ""
    st.info(
        f"**서울 금리 보정** · 최근 26주 기준금리 {pp(info['rate_change_26w'])}{cd_text} (자료 {info['rate_source']}, {info['rate_known_through']}까지) → "
        f"{anchor}주 예측 수익률에 **{adj:+.2f}%p** 반영 (부호는 '금리↑ → 수익률↓'로 제한, 기준금리와 CD91의 26주 변화를 표준화해 평균). "
        "과거 검증에서 서울 평균오차를 3~4% 줄였지만 통계적 유의성은 약합니다(단측 p≈0.1). '예측 근거' 탭과 '검증' 탭에서 보정 전후를 볼 수 있습니다."
    )


def _drift_note(fit: EngineFit, region: str, horizon: int) -> None:
    """Explain the jeonse upward-bias correction for the selected region's forecast (only shown when the fit applies it)."""
    drift = fit.settings.get("drift") or {}
    anchor = min(fit.anchors, key=lambda a: abs(a - horizon))
    if not drift or anchor < drift["from_horizon"]:
        return
    if region in seoul_region_keys(fit.hierarchy):
        st.caption("전세 상승 편향 보정은 서울 시리즈에는 적용하지 않습니다(최근 상승세를 되돌릴 위험).")
        return
    try:
        live = fit.predictions[anchor].xs(fit.last_date, level="date").loc[region]
    except KeyError:
        return
    adj = float(live.get("drift_adj", 0.0)) * 100
    st.info(
        f"**전세 상승 편향 보정** · {anchor}주 예측 수익률에 **{adj:+.2f}%p** 반영 (그 시점까지 확정된 전국 패널 평균 수익률의 {drift['shrink']:.0%}를 차감). "
        "전세 모델이 과거의 높은 상승률을 계속 이어 붙여 상승폭을 과대 예측하던 편향을 줄이려는 것으로, 과거 검증(전국 평균오차)에서 26·52·104주 각각 약 13%·23%·29% 줄었습니다. "
        "다만 개선은 2014–19년에 집중되었고, 전세가 급등한 2020–21년에는 26·52주 오차가 오히려 약 8–10% 커졌습니다. 보정 전후 비교는 '검증' 탭에 있습니다."
    )


def _four_year_scenarios(series: pd.Series, region: str) -> None:
    """4-year (208-week) planning arithmetic under stated annual growth assumptions. Not a forecast, no probabilities attached."""
    with st.expander("4년 가정 시나리오 (예측이 아님)"):
        st.caption(
            "4년(208주) 예측은 검증 표본이 부족해 앱에서 제공하지 않습니다(독립적인 4년 구간이 2개 안팎, 전국 패널에서는 과거 평균수익률 기준선보다 나을 근거가 없음). "
            "대신 아래는 **직접 정한 연 변화율을 현재 지수에 복리로 적용한 단순 계산**입니다. 어느 시나리오가 얼마나 일어날 법한지(확률)는 이 앱이 알려주지 않습니다."
        )
        c1, c2, c3 = st.columns(3)
        up = c1.number_input("상승 가정 (연 %)", value=4.0, step=0.5, format="%.1f")
        flat = c2.number_input("정체 가정 (연 %)", value=0.0, step=0.5, format="%.1f")
        down = c3.number_input("하락 가정 (연 %)", value=-4.0, step=0.5, format="%.1f")
        last = float(series.iloc[-1])
        rows = []
        for name, g in (("상승", up), ("정체", flat), ("하락", down)):
            row = {"시나리오": name, "연 변화율(가정, %)": g}
            for year in (1, 2, 3, 4):
                row[f"{year}년 뒤 지수"] = last * (1 + g / 100.0) ** year
            row["4년 누적(%)"] = ((1 + g / 100.0) ** 4 - 1) * 100.0
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("연 변화율(가정, %)", "1년 뒤 지수", "2년 뒤 지수", "3년 뒤 지수", "4년 뒤 지수", "4년 누적(%)")})
        past = (series / series.shift(208) - 1).dropna() * 100.0
        if len(past) >= 52:
            st.caption(
                f"참고(과거 실제 기록, {region}): 지난 4년 구간 수익률은 최소 {past.min():+.1f}% – 중앙값 {past.median():+.1f}% – 최대 {past.max():+.1f}% "
                f"(겹치는 구간이 많아 독립 표본 수는 아주 적습니다). 가정을 정할 때의 눈금으로만 쓰세요."
            )


def _rate_scenario(fit: EngineFit, region: str, horizon: int, rate: RateSeries | None, cd: RateSeries | None = None) -> None:
    """Seoul-only what-if: how the policy-rate term would evolve if the base rate follows a hypothetical path."""
    if not fit.overlay or rate is None or region not in seoul_region_keys(fit.hierarchy):
        return
    anchors = [h for h in HORIZONS if h in fit.overlay]
    slopes = {h: fit.overlay[h]["slope"] for h in anchors}
    try:
        raw = {h: float(fit.predictions[h].xs(fit.last_date, level="date").loc[region, "pred_raw"]) for h in anchors}
    except KeyError:
        return
    with st.expander("기준금리 시나리오 시뮬레이션 (서울)"):
        current = float(rate.frame.sort_values("date")["value"].iloc[-1])
        c1, c2 = st.columns(2)
        terminal = c1.number_input("최종 기준금리 (%)", min_value=1.0, max_value=7.0, value=max(3.75, current), step=0.25, format="%.2f")
        gap = c2.slider("인상 간격 (주, 1회 0.25%p)", min_value=4, max_value=26, value=7, help="금통위는 연 8회(약 6~7주 간격)입니다.")
        candidates = sorted({round(current, 2), 3.5, 3.75, 4.0, round(terminal, 2)})
        runs = {c: scenario_adjustments(rate, c, gap, slopes, raw, cd=cd) for c in candidates}
        anchor = min(anchors, key=lambda a: abs(a - horizon))
        fig = go.Figure()
        for c, run in runs.items():
            name = f"{c:.2f}%" + (" (현재 유지)" if abs(c - current) < 1e-9 else "")
            fig.add_trace(go.Scatter(x=run["timeline"].index, y=run["timeline"][f"adj_{anchor}"], mode="lines", name=name,
                                     line=dict(width=3 if abs(c - terminal) < 1e-9 else 1.5)))
        fig.update_layout(height=320, margin=dict(l=20, r=20, t=30, b=20), yaxis_title=f"{anchor}주 예측에 더해지는 금리 보정 (%p)",
                          hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, width="stretch")
        rows = []
        for c, run in runs.items():
            info = run["summary"][anchor]
            rows.append({
                "최종 금리(%)": c, "기준금리 26주 변화 최대(%p)": run["peak_base_delta26"],
                "보정 최대 하락(%p)": info["peak_adjustment_pp"], "그 시점": info["peak_date"].date(),
                "보정 소멸 시점": run["fade_date"].date() if run["peak_base_delta26"] > 0 else None,
                "보정 전 예측(%)": info["raw_return_pct"], "보정 최대 시 예측(%)": info["return_at_peak_pct"],
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("최종 금리(%)", "기준금리 26주 변화 최대(%p)", "보정 최대 하락(%p)", "보정 전 예측(%)", "보정 최대 시 예측(%)")})
        st.caption(
            "**이 시뮬레이션이 말해주는 것과 아닌 것.** 보정 항은 '기준금리 *26주 변화*'에 비례하므로, 같은 속도로 올리는 동안에는 최종 금리가 3.5%든 3.75%든 4.0%든 "
            "최대 하락폭이 같고 (높을수록 하락 압력이 더 오래 지속), 인상을 멈추고 26주가 지나면 보정이 0으로 돌아갑니다. 금리 *수준*의 누적 효과는 이 모형에 들어 있지 않습니다. "
            "'보정 최대 시 예측'은 그 시점에도 다른 요인은 지금 예측(보정 전)과 같다고 둔 단순 합산이며 모형을 다시 학습한 예측이 아닙니다. 계수는 과거 몇 차례 금리 사이클에서 추정되어 불확실합니다(p≈0.1)."
        )


def _indicator_tab(series: pd.Series, horizon: int) -> None:
    ind = evaluate_indicators(series, min(13, horizon))
    period = ind.period or {}
    if period.get("eval_start") is not None:
        st.caption(
            f"실제 평가기간: {period['eval_start'].date()} – {period['eval_end'].date()} (선행수익률이 확정된 {period['weeks']:,}주, 선행 {period['forward_weeks']}주). "
            f"시리즈는 {period['series_start'].date()} – {period['series_end'].date()}이고 마지막 {period['forward_weeks']}주는 결과가 없어 평가에서 빠집니다. "
            f"과거 백테스트이며 같은 자료로 {period['tests']}개 신호를 함께 검정했습니다."
        )
    if ind.passed_summary.empty:
        st.info("이번 데이터와 검증 기준에서 통계적으로 유의한 기술지표 신호가 없습니다. 차트에는 가격 흐름과 보조 이동평균만 표시합니다.")
    names = {"indicator": "지표", "signal": "신호", "direction": "검증 방향", "samples": "표본 수", "nonoverlapping_events": "비중첩 신호 수", "hit_rate_pct": "적중률(%)",
             "mean_forward_return_pct": "평균 선행수익률(%)", "excess_vs_market_pct": "시장 평균 대비 초과(%p)", "p_value": "원본 p(단측)", "p_holm": "Holm 보정 p", "status": "판정"}
    config = {"적중률(%)": st.column_config.NumberColumn(format="%.1f"), "평균 선행수익률(%)": st.column_config.NumberColumn(format="%.3f"),
              "시장 평균 대비 초과(%p)": st.column_config.NumberColumn(format="%.3f"), "원본 p(단측)": st.column_config.NumberColumn(format="%.4f"), "Holm 보정 p": st.column_config.NumberColumn(format="%.4f")}
    if ind.summary is not None and not ind.summary.empty:
        with st.expander("모든 신호의 판정 보기", expanded=ind.passed_summary.empty):
            st.dataframe(ind.summary.drop(columns=["passed"]).rename(columns=names), width="stretch", hide_index=True, column_config=config)
            st.caption("**판정은 '평균 0 대비 유의성'입니다.** 선행 구간이 겹치지 않는 신호(비중첩 신호)만 모아 '평균 선행수익률이 0보다 크다'는 단측 t검정 하나로 하고, 신호 전체에 Holm 보정을 합니다(보정 p < 0.05가 유의). "
                       f"비중첩 신호 {10}개 미만이면 판단을 보류합니다. 이것은 **시장 평균을 넘어서는 예측력의 증거가 아닙니다**: 상승장에서는 아무 주에나 사도 평균 수익률이 0보다 큽니다. "
                       "'시장 평균 대비 초과(%p)'는 신호가 있던 주의 평균 선행수익률에서 전체 주의 평균을 뺀 참고값이며 검정하지 않았습니다. 적중률도 참고용입니다.")
    if not ind.passed_summary.empty:
        st.dataframe(ind.passed_summary.drop(columns=["passed"]).rename(columns=names), width="stretch", hide_index=True, column_config=config)
    st.plotly_chart(make_technical_chart(series, ind), width="stretch")


def _statistics_section(fit: EngineFit, kb: KBPanel, pre: bundle.Bundle | None = None) -> None:
    """Fixed family of comparisons with block sign-flip p-values, Holm correction and 95% intervals (a walk-forward backtest, not a forward result)."""
    target = fit.settings.get("target", "sale")
    store = st.session_state.setdefault("stat_family", {})
    key = (fit.kb_fingerprint, str(fit.last_date), target, ENGINE_VERSION)
    if pre is not None:  # these compare errors pooled over the whole country
        store[key] = pre.family[target]
    if key not in store:
        with st.spinner("통계 검증을 계산하는 중입니다."):
            store[key] = run_family(fit, kb, target)
    frame = store[key]
    st.markdown("#### 통계 검증 (과거 백테스트)")
    st.warning(
        "아래는 **과거 자료를 시점마다 다시 학습해 맞혀 본 백테스트**입니다. 모델·보정·후보를 같은 자료로 연구하며 골랐으므로 선택 편향이 있고, "
        "실제 미래 예측의 성적(전향 검증)이 아닙니다."
    )
    info = forward_status("forecast_log", kb) if pre is None else pre.forward
    st.caption(f"전향 검증(기록한 예측의 실제 결과): 기록 {info['logged']:,}행 중 결과가 확정된 행 {info['matured']:,}개, 원점 {info['origins']}개. "
               + ("확정된 결과가 없어 아직 보여 드릴 성적이 없습니다." if not info["matured"] else "별도로 `scripts/forecast_log.py score`로 집계합니다."))
    shown = display_table(frame)
    st.dataframe(shown, width="stretch", hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.2f") for c in ("기준 MAE(%p)", "비교 MAE(%p)", "개선율(%) · 검정 표본", "95% 하한(%)", "95% 상한(%)", "전체 표본 개선율(%) · 참고")
    } | {c: st.column_config.NumberColumn(format="%.4f") for c in ("원본 p", "Holm 보정 p", "Holm 단계 임계값", "검정 가능 최소 p", "시작점별 p 최소", "시작점별 p 최대", "DM p(전체 표본·보조)")})
    st.caption(
        f"검정군 {len(frame)}개와 주 지표(원점별 지역 평균 절대오차)·주 검정은 실행 전에 고정했고 결과에 따라 바꾸지 않았습니다. "
        "**검정 표본**: 예측 기간만큼 떨어진(결과 구간이 겹치지 않는) 기준일만 모아 쓰고, 개선율·95% 구간(부트스트랩)·p값·방향 판정은 모두 이 같은 표본으로 계산합니다. "
        "**전체 표본 개선율**은 모든 기준일을 쓴 참고값이며 판정에 쓰지 않습니다(기준일 사이 결과가 겹쳐 같은 정보를 반복해 셉니다). "
        "검정은 부호반전 검정이고 시작 기준일에 따라 표본이 달라지므로 가능한 모든 시작점의 p 범위와 방향 일치율을 함께 보였습니다(유리한 시작점을 고르지 않음). "
        "Holm 보정은 검정군 전체에 적용하며 단계 임계값을 표시합니다. **통계적으로 유의**: Holm 보정 p < 0.05. **근거 부족**: 검정은 가능했지만 유의하지 않음. "
        "**표본 부족**: 차이가 0이 아닌 유효 블록이 적어 검정 가능 최소 p가 0.05를 넘음 — 우열을 판단하지 않습니다. DM p는 전체 표본 기준 보조 정보입니다."
    )


def _validation_tab(fit: EngineFit, kb: KBPanel, region: str, horizon: int, pre: bundle.Bundle | None = None) -> None:
    seoul = tuple(sorted(seoul_region_keys(kb.hierarchy)))
    national = None if pre is None else pre.national[fit.settings.get("target", "sale")]
    table, cols = validation_table(fit, region, seoul, HORIZONS, national)
    if table.empty:
        st.info("검증 결과가 없습니다.")
        return
    mine = table[table["대상"] == f"{region} (선택 지역)"]
    if not mine.empty:
        st.markdown(f"**{region}: 모델과 단순 기준선의 과거 평균오차**")
        st.plotly_chart(charts.error_figure(mine, {"모델 평균오차(%p)": "모델", "추세연장 평균오차(%p)": "추세연장", "무변화 평균오차(%p)": "무변화",
                                                   "과거 평균수익률 평균오차(%p)": "과거 평균수익률"}), width="stretch")
    st.dataframe(
        table[cols], width="stretch", hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in cols[3:]} | {"구간 적중률": st.column_config.NumberColumn(format="%.1f%%")},
    )
    _statistics_section(fit, kb, pre)
    if fit.overlay:
        seoul_rows = table[(table["대상"] == "서울 28개 지역 평균") & table["raw_model_MAE_pp"].notna()].copy() if "raw_model_MAE_pp" in table else table.iloc[0:0]
        if not seoul_rows.empty:
            seoul_rows["보정 효과(%)"] = (seoul_rows["모델 평균오차(%p)"] / seoul_rows["raw_model_MAE_pp"] - 1) * 100
            st.markdown("**서울 금리 보정 전/후 (서울 28개 지역 평균 오차, %p)**")
            st.dataframe(
                seoul_rows[["예측 기간(주)", "raw_model_MAE_pp", "모델 평균오차(%p)", "보정 효과(%)"]].rename(
                    columns={"raw_model_MAE_pp": "보정 전", "모델 평균오차(%p)": "보정 후"}
                ),
                width="stretch", hide_index=True,
                column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("보정 전", "보정 후", "보정 효과(%)")},
            )
            st.caption(
                "보정은 서울 시리즈의 과거 검증 잔차를 '기준금리와 CD91의 26주 변화(표준화 평균)'에 회귀한 단일 계수(≤0)로 만듭니다. 각 시점에서는 그때까지 라벨이 확정된 잔차만 씁니다. "
                "개선은 금리 인상기(2022–23)에 집중되어 있고 통계적으로는 단측 p≈0.1 수준이라, 경제적 판단(서울의 유동성 민감도)에 근거해 적용한 것입니다."
            )
    drift_rows = table[table["pre_drift_MAE_pp"].notna()].copy() if (fit.settings.get("drift") and "pre_drift_MAE_pp" in table) else table.iloc[0:0]
    if not drift_rows.empty:
        drift_rows["보정 효과(%)"] = (drift_rows["모델 평균오차(%p)"] / drift_rows["pre_drift_MAE_pp"] - 1) * 100
        st.markdown("**전세 상승 편향 보정 전/후 (평균오차, %p)**")
        st.dataframe(
            drift_rows[["대상", "예측 기간(주)", "pre_drift_MAE_pp", "모델 평균오차(%p)", "보정 효과(%)"]].rename(columns={"pre_drift_MAE_pp": "보정 전", "모델 평균오차(%p)": "보정 후"}),
            width="stretch", hide_index=True,
            column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("보정 전", "보정 후", "보정 효과(%)")},
        )
        st.caption("서울 시리즈는 보정하지 않으므로 '서울 28개 지역 평균'의 보정 전후는 같습니다. 개선은 주로 2014–19년에 나타났고 2020–21년 급등기에는 오히려 오차가 커졌습니다(README 참고).")
    first, last = table["from"].min().date(), table["to"].max().date()
    robust = fit.settings.get("robust_intervals") or {}
    st.caption(
        f"매 시점마다 그 시점까지의 데이터만으로 다시 학습해 미래를 예측하고 실제와 비교한 결과입니다 (walk-forward, {first} ~ {last}). "
        "평균오차는 예측 기간 누적 수익률의 절대오차(%p)이며, '추세연장'은 최근 26주 상승률을 그대로 이어 붙인 단순 기준선입니다. "
        "예측구간의 목표 적중률은 모든 기간에서 90%입니다(각 시점에 이미 실현된 잔차의 5%·95% 분위로 계산). "
        + (
            f"{robust['from_horizon']}주 이상에서는 변동성에 작은 상수(주간 {robust['vol_buffer']})를 더해 쓰고(완충), 그 시점까지 확정된 모든 같은 기간 수익률 절댓값의 90분위수를 최소 반폭으로 둡니다. "
            "이 설정은 같은 과거 자료에서 후보를 비교해 고른 것이라 실제 성능은 이보다 낮을 수 있습니다. "
            if robust else ""
        )
        + "'구간 적중률'은 실제로 들어온 비율이라 목표보다 낮으면 낮은 대로 표시합니다. 구간 평균 폭과 90% 구간점수(낮을수록 좋음, 폭 + 벗어난 거리에 대한 벌점)를 함께 보세요. "
        "검증에는 시점·목표 시점 가격이 모두 실제 관측인 표본만 쓰는 것이 기본입니다."
    )


def _rank_tab(fit: EngineFit, kb: KBPanel, horizon: int, region: str = "") -> None:
    anchor = min(fit.anchors, key=lambda a: abs(a - horizon))
    pred = fit.predictions[anchor]
    try:
        live = pred.xs(fit.last_date, level="date")
    except KeyError:
        st.info("최신 시점 예측이 없습니다.")
        return
    live = live.dropna(subset=["pred"])
    table = pd.DataFrame(
        {
            "지역": live.index,
            "예측 수익률(%)": (np.exp(live["pred"]) - 1) * 100,
            "하단(%)": (np.exp(live["lo"].fillna(live["pred"])) - 1) * 100,
            "상단(%)": (np.exp(live["hi"].fillna(live["pred"])) - 1) * 100,
        }
    )
    table["구분"] = table["지역"].map(lambda k: kb.hierarchy.loc[k, "level"] if k in kb.hierarchy.index else "")
    table["시도"] = table["지역"].map(lambda k: (kb.hierarchy.loc[k, "province"] or "") if k in kb.hierarchy.index else "")
    level_names = {"agg": "집계", "province": "시도", "group": "서울 권역", "gu": "구·군", "city": "시"}
    table["구분"] = table["구분"].map(level_names).fillna("")
    kinds = st.multiselect("지역 구분", sorted(table["구분"].unique()), default=[k for k in ("구·군", "시") if k in set(table["구분"])])
    view = table[table["구분"].isin(kinds)] if kinds else table
    st.plotly_chart(charts.ranked_forecast_figure(view, region), width="stretch")
    st.dataframe(view.sort_values("예측 수익률(%)", ascending=False), width="stretch", hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("예측 수익률(%)", "하단(%)", "상단(%)")})
    st.caption(f"{anchor}주 후 누적 수익률 예측(기준일 {fit.last_date.date()}). 하단·상단은 예측구간입니다.")


# ----------------------------------------------------------------------------- main
CHART_WINDOWS = {"3년": 156, "5년": 260, "10년": 520, "전체": None}


def show_charts(kb: KBPanel, region: str, target: str = "sale") -> None:
    """Moving averages, MACD and the other indicators as charts, with the turns of each rule."""
    name = "매매지수" if target == "sale" else "전세지수"
    model_kb = kb if target == "sale" else kb.swap_target()
    if region not in model_kb.sale.columns or model_kb.sale[region].notna().sum() < 60:
        st.caption("이 지역은 지표를 그릴 자료가 부족합니다.")
        return
    price, lines, states = charts.indicator_data(model_kb, region)
    st.subheader(f"{region} {name} 차트 · 이동평균 · MACD · TRIX · RSI")
    weeks = CHART_WINDOWS[st.radio("차트 기간", list(CHART_WINDOWS), index=1, horizontal=True, key="chart_window")]
    st.plotly_chart(charts.trend_figure(price, lines, states, weeks), width="stretch", config={"displayModeBar": False})
    st.plotly_chart(charts.band_figure(price, lines, weeks), width="stretch", config={"displayModeBar": False})
    record = json.loads(indicator_signals.RECORD.read_text(encoding="utf-8"))["results"] if indicator_signals.RECORD.exists() else {}
    order = sorted(states, key=lambda n: -record.get(n, {}).get("annual_pct", float("-inf")))
    st.markdown("**지표별 매수·매도 상태** · 초록 = 매수·보유, 분홍 = 매도·관망 (검증 성적이 좋은 지표가 위)")
    st.plotly_chart(charts.timeline_figure(states, indicator_signals.LABELS, order, weeks), width="stretch", config={"displayModeBar": False})
    if target == "sale":
        st.caption("참고용입니다. 지표 설정은 2009–2018년에서 고르고 2019–2026년 시·구에서 채점했습니다. 가격 규칙보다 통계적으로 나은 지표는 없었고, 화살표는 지난 뒤에 확정되는 전환점입니다.")
    else:
        st.caption("매매지수에서 고른 규칙을 전세지수에 그대로 적용한 그림입니다. 전세에서는 검증하지 않았습니다.")


def show_trade_signal(kb: KBPanel, region: str, precomputed: pd.DataFrame | None = None) -> None:
    """Buy / sell verdict of the two rules of kbforecast/signals.py, with what they did on 2019-2026."""
    store = st.session_state.setdefault("trade_signals", {})
    key = (kb.fingerprint, str(kb.sale.index.max()), signals.RULE)
    if precomputed is not None:  # the model rule is trained on the whole country, which a capital-only panel cannot redo
        store[key] = precomputed
    if key not in store:
        store[key] = signals.signal_table(kb)
    table = store[key]
    st.markdown(f"**매수·매도 신호 · {region}**")
    if region not in table.index:
        st.caption("이 지역은 신호를 만들 자료가 없습니다.")
        return
    row = table.loc[region]
    verdict = signals.verdict(row)

    def side(prefix):
        since = row[prefix + "_since"]
        state = "매수·보유" if row[prefix + "_hold"] else "매도·관망"
        return f"{state} (전환 신호 없음)" if pd.isna(since) else f"{state} ({since.date()}부터, {int(row[prefix + '_weeks'])}주째)"

    text = f"**{verdict}** · 모델 규칙: {side('model')} · 가격 규칙: {side('price')}"
    {"매수·보유": st.success, "매도·관망": st.error, "엇갈림": st.warning}[verdict](text)
    if not row["price_known"]:
        st.warning("이번 주 매매지수 실측값이 없어 이번 주 판단은 갱신되지 않았습니다.")
    t = signals.TRACK
    st.caption(f"2019–2026년 시·구 검증(신호 4주 뒤 거래, 매도·매수 때마다 비용 2%): 모델 규칙 연 {t['model']['annual_pct']:.1f}%, 가격 규칙 연 {t['price_only']['annual_pct']:.1f}%, "
               f"계속 보유 연 {t['always_hold']['annual_pct']:.1f}%. 평균 최대 낙폭은 {t['model']['max_drawdown_pct']:.0f}% · {t['price_only']['max_drawdown_pct']:.0f}% 대 "
               f"{t['always_hold']['max_drawdown_pct']:.0f}%. **이득은 대부분 2022–2023년 급락을 피한 데서 나왔고**, 2012–2018년에는 보유와 거의 같았습니다. 통계적으로 확정된 우위가 아닙니다. "
               "지수 기준이라 실거래가·세금·대출은 반영하지 않습니다. 아래 주간 '실험 신호'는 같은 검증에서 계속 보유보다 낮았습니다(연 1.6%).")
    show_charts(kb, region)
    show_selection(kb, region, table, capital_only=precomputed is not None)
    with st.expander("지표별 신호 표 (검증 성적 포함)"):
        listing = indicator_signals.region_table(kb, region)
        holding = int((listing["지금"] == "매수·보유").sum())
        st.write(f"{len(listing)}개 지표 중 매수·보유 {holding}개, 매도·관망 {len(listing) - holding}개")
        st.dataframe(listing, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ("검증 연수익(%)", "최대 낙폭(%)", "싸게 되산 비율(%)")})
        st.caption("참고용입니다. 설정은 2009–2018년에서 고르고 2019–2026년 시·구에서 채점했습니다(계속 보유 연 2.6%, 낙폭 13%). 가격 규칙보다 통계적으로 나은 지표는 없었습니다. "
                   "RSI·볼린저를 '과열이면 매도'로 읽는 방식은 두 기간 모두 손해여서 뺐고, 차트의 표준 MACD(12·26·9)·TRIX 교차는 너무 자주 뒤집혀 거래비용을 빼면 수익이 거의 없었습니다.")
    with st.expander("전국 신호 현황" if precomputed is None else "서울·경기 신호 현황"):
        view = table.loc[signals.training_regions(kb)].copy()
        view["판정"] = view.apply(signals.verdict, axis=1)
        st.write(" · ".join(f"{k} {v}곳" for k, v in view["판정"].value_counts().items()))
        recent = view[(view["model_weeks"] <= 8) | (view["price_weeks"] <= 8)]
        st.caption(f"최근 8주 안에 신호가 바뀐 시·구 {len(recent)}곳")
        state = {True: "매수·보유", False: "매도·관망"}
        st.dataframe(pd.DataFrame({"지역": recent.index, "판정": recent["판정"].to_numpy(), "모델": recent["model_hold"].map(state).to_numpy(),
                                   "모델 전환일": pd.to_datetime(recent["model_since"]).dt.date.to_numpy(), "가격": recent["price_hold"].map(state).to_numpy(),
                                   "가격 전환일": pd.to_datetime(recent["price_since"]).dt.date.to_numpy()}), width="stretch", hide_index=True)


def show_selection(kb: KBPanel, region: str, table: pd.DataFrame, capital_only: bool = False) -> None:
    """Where to buy: the region's place in the 26-week ranking, and the current top fifth."""
    store = st.session_state.setdefault("selection", {})
    key = (kb.fingerprint, str(kb.sale.index.max()))
    if key not in store:
        store[key] = selection.ranking(kb, table.loc[signals.training_regions(kb)])
    ranked = store[key]
    if region in ranked.index:
        row = ranked.loc[region]
        st.write(f"**지역 선택** · 최근 26주 매매지수 {row['sale_pct']:+.1f}% · 시·구 {len(ranked)}곳 중 {row['rank']}위" + (" · **상위 20%**" if row["top"] else ""))
    st.markdown("**어디를 살까: 최근 26주 상승률 상위 지역** · 색 = 판정(초록 매수·보유, 빨강 매도·관망, 노랑 엇갈림)")
    groups = ("전체", "서울") if capital_only else selection.GROUPS
    group = st.radio("권역", groups, horizontal=True, key="selection_group_capital" if capital_only else "selection_group")
    pool = ranked if group == "전체" else ranked[ranked["area"].isin(["서울", "수도권"] if group == "수도권" else [group])]
    st.plotly_chart(charts.momentum_figure(pool.head(15), region), width="stretch")
    top = pool.head(max(1, round(len(pool) * selection.TOP_SHARE)))
    with st.expander("상위 20% 표 (전세 변화율 포함)"):
        st.dataframe(pd.DataFrame({"지역": top.index, "26주 매매(%)": top["sale_pct"].to_numpy(), "26주 전세(%)": top["jeonse_pct"].to_numpy(), "매수·매도 판정": top["verdict"].to_numpy()}),
                 width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ("26주 매매(%)", "26주 전세(%)")})
    result = selection.record()
    if result:
        monthly = result["results"]["momentum"]["confirm city_gu 2009-2026"]
        st.caption(f"검증(월간 지수, 시·구 2009~2026): 상위 20% 지역은 이후 1년 동안 평균 지역보다 연 {monthly['excess_pct_per_year']:+.1f}%p 더 올랐고 "
                   f"{monthly['years_top_beats_average']}개 해에서 앞섰습니다. 2021·2022년처럼 시장이 꺾이는 해에는 뒤졌습니다. "
                   "조사 기반 KB 지수라 실거래에서는 효과가 더 작을 수 있습니다. 매년 갈아타면 거래비용과 단기 양도세가 이익을 넘을 수 있으니, 살 지역을 고를 때 쓰세요.")
        if capital_only:
            capital = result["robustness_posthoc_city_gu"]["momentum"]["group capital_area_only"]
            st.caption(f"위 순위는 서울·경기 안의 순위입니다. 수도권 안에서만 골랐을 때의 검증 효과는 더 작습니다: 연 {capital['excess_pct_per_year']:+.1f}%p "
                       f"({capital['years_top_beats_average']}개 해에서 앞섬, 결과를 본 뒤 나눠 본 참고값).")


def show_timing(kb: KBPanel, region: str) -> None:
    raw = observed_prices(kb, [region])
    alerts = turning_alerts(raw)[region]
    history = alerts[alerts != 0]
    st.markdown("**매매 타이밍 · 실험 신호**")
    if history.empty:
        st.caption("현재 자료에서 확인된 매매 신호가 없습니다.")
    else:
        last = history.index[-1]
        weeks = (alerts.index[-1] - last).days // 7
        side = "매도" if history.iloc[-1] == SELL else "매수"
        if weeks == 0:
            st.info(f"이번 주 {side} 신호 · {last.date()}")
        else:
            st.write(f"마지막 신호는 {side} · {last.date()} · {weeks}주 경과")
            st.caption("이번 주 새 신호는 없습니다. 과거 신호의 효력이 현재까지 검증된 것은 아닙니다.")
    if pd.isna(raw.iloc[-1, 0]):
        st.warning("이번 주 매매지수 실측값이 없어 새 신호를 판단할 수 없습니다.")
    with st.expander("매매 신호 이력과 기준"):
        st.caption("2~4주 전 13주 최고점 또는 최저점을 기록한 뒤 2주 연속 반대로 움직이면 각각 매도 또는 매수 신호를 표시합니다. "
                   "같은 방향은 직전 알림에서 13주가 지나야 다시 표시합니다. 예측값에는 반영하지 않습니다.")
        st.caption("과거 자료에서 선택한 규칙으로 잘못된 신호가 많습니다. 새 자료를 불러올 때마다 전체 이력을 다시 계산합니다.")
        if not history.empty:
            table = history.iloc[::-1].map({SELL: "매도", -SELL: "매수"}).rename("신호").to_frame()
            table.index = table.index.date
            st.dataframe(table.rename_axis("발생일"), width="stretch")


def show_sale_signals(kb: KBPanel, fit: EngineFit, region: str, horizon: int) -> None:
    show_timing(kb, region)
    state = reversal_state(kb, region)
    if state is None:
        st.caption("전환 신호 · 관측 자료 부족")
    elif not state[0]:
        st.caption("최근 7주 반전 지표 · 해당 없음")
    else:
        direction, move = state
        level = "추세 변화" if move >= 0.20 else "전환 경계" if move >= 0.10 else "전환 주의"
        extreme = "고점" if direction == "하락" else "저점"
        st.warning(f"{direction} {level} · 최근 7주 {extreme} 대비 {move:.3f}% {direction}")
        st.caption("13주간 0.3% 이상 움직인 뒤의 반전입니다. 로그 변화율 기준이며 예측값에는 반영하지 않습니다.")

    if horizon == HORIZON and region in DESTINATIONS and HORIZON in fit.anchors:
        candidate = apply_diffusion(fit, kb).predictions[HORIZON]
        key = (fit.last_date, region)
        if key not in candidate.index or candidate.at[key, "rp_status"] != "applied":
            st.caption("경기 확산 후보 · 자료 부족으로 기본 예측 사용")
            return
        row = candidate.loc[key]
        level = np.exp(fit.log_price.at[fit.last_date, region] + row["pred"])
        st.info(f"경기 확산 후보 · 52주 후 지수 {level:,.2f} "
                f"(기본 예측 대비 로그수익률 {row['rp_adjustment'] * 100:+.2f}%p)")
        st.caption("서울 연계 지역과 경기도의 52주 상승률 차이를 반영한 실험값입니다. 차트와 예측구간은 기본 모델 기준입니다.")


def relative_momentum_path(kb: KBPanel, fit: EngineFit, region: str) -> pd.DataFrame | None:
    """Candidate path (weeks 52-104) for the chart, only where both the 52- and 104-week candidates were applied."""
    if region not in seoul_region_keys(kb.hierarchy) or not {52, 104} <= set(fit.anchors):
        return None
    candidate, _ = apply_relative_momentum_interval(fit, kb)
    key = (fit.last_date, region)
    if any(key not in candidate.predictions[h].index or candidate.predictions[h].at[key, "rp_status"] != "applied" for h in (52, 104)):
        return None
    return candidate_path(candidate, region)


def show_downturn_flag(kb: KBPanel, fit: EngineFit, region: str, horizon: int, record: dict | None = None) -> None:
    """Warning level of the region next to the forecast: a rule on the data up to the origin, never an input of the forecast."""
    store = st.session_state.setdefault("downturn", {})
    key = (kb.fingerprint, str(kb.sale.index.max()), ENGINE_VERSION)
    if key not in store:
        flags = downturn.downturn_flags(kb)
        store[key] = (flags, record or downturn.evaluate_flags(kb, flags))
    flags, evaluated = store[key]
    last = flags.index.get_level_values("date").max()
    if (last, region) not in flags.index:
        st.caption("하락 전환 경고 · 관측 자료 부족")
        return
    row = flags.loc[(last, region)]
    level = int(row["level"])
    hist = evaluated["table"]["fell_pct"].to_dict()
    test = evaluated["test"]
    if level == 0:
        ratio = f"직전 9주의 {row['pace4'] / row['pace_prev'] * 100:.0f}%" if row["pace_prev"] > 0 else "직전 9주는 상승이 아니었음"
        st.caption(f"하락 전환 경고 · 해당 없음 (최근 13주 {row['r13'] * 100:+.1f}%, 최근 4주 속도는 {ratio})")
    else:
        text = {1: "상승 중이지만 속도가 절반 아래로 둔화", 2: "상승 둔화에 심리지표(매수우위·거래활발)도 함께 하락", 3: "최근 13주 하락 중"}[level]
        (st.error if level == 3 else st.warning)(f"하락 전환 경고 {level}단계 · {downturn.LEVELS[level]}: {text} (최근 13주 {row['r13'] * 100:+.1f}%)")
        st.caption(f"과거 같은 단계였던 사례 중 이후 26주 수익률이 음수였던 비율 {hist.get(level, float('nan')):.0f}% (전 지역·전 기간 풀링, 사례 {int(evaluated['table'].loc[level, 'n']):,}건). "
                   + ("이 비율은 하락이 이미 진행 중이라는 사실을 거의 그대로 반영합니다. " if level == 3 else
                      f"'상승 중' 기준일끼리 2단계와 그 외를 비교하면 이후 26주 하락 비율이 {evaluated['flagged_fell_pct']:.0f}% 대 {evaluated['others_fell_pct']:.0f}%였지만 검정에서 유의하지 않아(부호반전 p={test['p']:.2f}, 검정 표본 {evaluated['test_dates']}개 기준일) 근거가 약합니다. ")
                   + "예측값에는 반영하지 않았고 참고 신호입니다. 규칙은 결과를 보기 전에 고정했고 이후 조정하지 않았습니다.")
    cur = flags.xs(last, level="date")
    with st.expander("전국 경고 현황" if record is None else "서울·경기 경고 현황"):
        st.write(" · ".join(f"{downturn.LEVELS[k]} {int((cur['level'] == k).sum())}개" for k in sorted(downturn.LEVELS)))
        hot = cur[cur["level"] >= 2].assign(지역=lambda x: x.index, 단계=lambda x: x["label"], **{"최근 13주(%)": lambda x: x["r13"] * 100})
        if horizon in fit.anchors:
            live = fit.predictions[horizon].xs(fit.last_date, level="date")["pred"]
            hot[f"엔진 {horizon}주 예측(%)"] = (np.expm1(live.reindex(hot.index)) * 100).to_numpy()
        st.dataframe(hot.sort_values(["level", "r13"], ascending=[False, True]).drop(columns=["decel", "sentiment", "level", "label", "r13", "pace4", "pace_prev"]).reset_index(drop=True), width="stretch", hide_index=True)


def show_relative_momentum(kb: KBPanel, fit: EngineFit, region: str, horizon: int) -> None:
    """Seoul 52- and 104-week candidate next to the engine forecast (an experiment: the chart and the intervals stay those of the base model)."""
    if horizon not in RM_HORIZONS or horizon not in fit.anchors or region not in seoul_region_keys(kb.hierarchy):
        return
    candidate, diagnostics = apply_relative_momentum_interval(fit, kb)
    key = (fit.last_date, region)
    frame = candidate.predictions[horizon]
    if key not in frame.index:
        return
    start = fit.log_price.at[fit.last_date, region]
    base_level, row, live = np.exp(start + fit.predictions[horizon].at[key, "pred"]), frame.loc[key], diagnostics[horizon]["live"]
    cols = st.columns(2)
    cols[0].metric(f"{horizon}주 후 지수 · 엔진 기본 예측", f"{base_level:,.2f}")
    if row["rp_status"] != "applied":
        cols[1].metric("상대 모멘텀 후보", f"{base_level:,.2f}", help="후보를 계산할 수 없어 기본 예측과 같습니다.")
        st.caption(f"상대 모멘텀 후보 · 기본 예측 사용 ({row['rp_status'].split(':')[-1]})")
        return
    cols[1].metric("상대 모멘텀 후보 (실험)", f"{np.exp(start + row['pred']):,.2f}", delta=f"{row['rp_adjustment'] * 100:+.2f}%p")
    if horizon == 104:
        k78 = candidate.predictions[78].loc[key] if 78 in candidate.predictions and key in candidate.predictions[78].index else None
        extra = st.columns(2)
        extra[0].metric("104주 후보 예측구간 (하단 ~ 상단)", f"{np.exp(start + row['lo']):,.1f} ~ {np.exp(start + row['hi']):,.1f}",
                        help="기본 구간의 반폭을 0.8배로 줄여 후보 예측 주위에 놓은 구간입니다(로그수익률 기준).")
        if k78 is not None:
            extra[1].metric("78주 후 후보 지수", f"{np.exp(start + k78['pred']):,.2f}", help="52주와 104주 후보의 누적 로그수익률 평균입니다.")
    if region == "서울특별시" and 52 in candidate.predictions and 104 in candidate.predictions:
        surge = late_surge(candidate.predictions[52].at[key, "pred"], candidate.predictions[104].at[key, "pred"])
        if surge and surge["flag"]:
            st.warning(f"후보 경로가 과거 관측에서 드문 후반부 급등 경로입니다(첫해 {surge['first_year'] * 100:+.1f}%, 둘째해 {surge['second_year'] * 100:+.1f}%). 예측값은 수정하지 않았습니다.")
    if np.isfinite(live["unclipped"]) and abs(live["unclipped"]) > abs(live["adjustment"]) + 1e-12:  # the live row is the one shown above
        st.caption(f"보정이 상한(±{abs(live['adjustment']) * 100:.0f}%p)에 도달해 잘렸습니다(제한 전 {live['unclipped'] * 100:+.1f}%p).")
    if live["out_of_range"]:
        st.warning(f"현재 신호({live['x']:+.3f})가 기울기를 학습한 과거 신호의 최대 크기({live['train_abs_max']:.3f})를 벗어났습니다. 학습 범위 밖의 외삽이므로 후보 값을 특히 조심해서 보세요.")
    st.caption("서울·경기의 104주 상대 모멘텀으로 기본 예측을 보정한 실험값입니다. 차트와 예측구간은 기본 모델 기준입니다.")


def _warn_stale_rates(kb: KBPanel, rate: RateSeries | None, cd: RateSeries | None, hint: str = "ECOS 인증키를 넣으면 최신 자료로 갱신됩니다") -> None:
    stale = [name for name, series in (("기준금리", rate), ("CD91", cd)) if series is not None and series.known_through < kb.last_date]
    if stale:
        st.sidebar.warning(f"{', '.join(stale)} 자료가 지수 기준일보다 오래되어 그 이후 금리 변화는 보정에 들어가지 않습니다 ({hint}).")


def render_results(kb: KBPanel, fit: EngineFit, region: str, horizon: int, target: str, target_label: str, rate: RateSeries | None,
                   cd: RateSeries | None, source_name: str, pre: bundle.Bundle | None = None) -> None:
    """Metrics, charts and tabs for one region. `pre` is set on the precomputed Seoul / Gyeonggi screen."""
    series = _series(kb, target, region)
    latest = float(series.iloc[-1])
    prev13 = float(series.iloc[-14]) if len(series) > 14 else np.nan
    prev52 = float(series.iloc[-53]) if len(series) > 53 else np.nan
    top = st.columns(4)
    top[0].metric("최근 기준일", str(series.index.max().date()), help=f"데이터 시작: {series.index.min().date()}")
    top[1].metric("분석 지역 수", f"{kb.sale.shape[1]:,}개")
    top[2].metric("최근 지수", _format_value(latest, 2))
    top[3].metric("13주 변화율", _format_pct((latest / prev13 - 1) * 100, 2) if pd.notna(prev13) else "-",
                  delta=_format_pct((latest / prev52 - 1) * 100, 2) if pd.notna(prev52) else None,
                  help="큰 숫자는 13주 변화율, 델타는 52주 변화율입니다.")
    st.caption(f"파일 지문: `{kb.fingerprint[:12]}` · 원본: `{source_name}`")
    st.subheader("주요 권역 최근 변화율")
    st.plotly_chart(make_comparison_chart(kb), width="stretch")

    st.subheader(f"{region} {target_label} 예측 결과")
    try:
        fc = forecast_region(fit, region, horizon)
    except (ValueError, KeyError) as exc:
        st.warning(f"이 지역은 예측할 수 없습니다: {exc}")
        fc = None

    tab_names = ["예측", "예측 근거", "검증", "지역 순위", "기술지표"]
    tabs = st.tabs(tab_names)
    with tabs[0]:
        if fc is None:
            st.info("데이터 이력이 충분한 다른 지역을 선택해 주세요.")
        else:
            end = fc.path.iloc[-1]
            cols = st.columns(3)
            cols[0].metric(f"{horizon}주 후 예측 지수", _format_value(end["p50"], 2), delta=_format_pct((end["p50"] / fc.last_value - 1) * 100, 2))
            cols[1].metric("예측구간 (하단 ~ 상단)", f"{_format_value(end['p10'], 1)} ~ {_format_value(end['p90'], 1)}")
            cols[2].metric("기준일", str(fc.origin.date()))
            if target == "sale":
                show_sale_signals(kb, fit, region, horizon)
                show_relative_momentum(kb, fit, region, horizon)
                show_downturn_flag(kb, fit, region, horizon, None if pre is None else pre.downturn)
            overlay = relative_momentum_path(kb, fit, region) if (target == "sale" and horizon == 104) else None
            st.plotly_chart(make_forecast_chart(series, fc.path, f"KB {target_label}", overlay), width="stretch")
            if horizon >= 78:
                st.warning(
                    "104주(2년) 예측은 검증 표본이 적습니다(중첩 없는 원점 5개 안팎). 2~4년 뒤에는 '무변화'가 아니라 '과거 평균 상승률'이 현실적인 비교 기준이며, "
                    "관측값 전용 검증에서 그 기준 대비 개선은 서울 약 18%(평균오차 7.9%p vs 9.7%p), 전국 약 10%(8.6%p vs 9.6%p)이고 전국은 2020년 이후 구간에서 무변화보다 낫지 않았습니다. "
                    "서울은 과소예측 편향(−2.6%p)도 있습니다. "
                    + (
                        "예측구간(목표 90%)은 2014년 이후 검증 전체에서 실제로 서울·전국 모두 약 90% 들어왔지만, 2020–21년 상승기에는 79–86%에 그쳤습니다(검증 탭). "
                        if target == "sale"
                        else "예측구간의 실제 적중률은 검증 탭에서 확인하세요(전세는 구간이 넓게 잡혀 목표 90%보다 높게 나옵니다). "
                    )
                    + "참고용으로만 보세요."
                )
            _overlay_note(fit, region, horizon)
            _drift_note(fit, region, horizon)
            _rate_scenario(fit, region, horizon, rate, cd)
            _four_year_scenarios(series, region)
            st.markdown("**기간별 예측 수익률** · 막대 = 중앙값, 선 = 90% 예측구간")
            st.plotly_chart(charts.horizon_figure(fc.anchor_table), width="stretch")
            with st.expander("기간별 예측 수익률 표", expanded=False):
                st.dataframe(
                    fc.anchor_table.rename(columns={"h": "기간(주)", "pred_pct": "예측 수익률(%)", "lo_pct": "하단(%)", "hi_pct": "상단(%)"}),
                    width="stretch", hide_index=True,
                    column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("예측 수익률(%)", "하단(%)", "상단(%)")},
                )
    with tabs[1]:
        anchor = min(fit.anchors, key=lambda a: abs(a - horizon))
        contrib = fit.contributions.get(anchor)
        if contrib is None or contrib.empty or region not in contrib.index:
            st.info("이 지역의 기여도 분해를 계산할 수 없습니다.")
        else:
            st.markdown(f"**{anchor}주 예측에서 각 정보군이 미친 영향** (선형 모형 절반의 분해, 평균 대비 %p)")
            st.plotly_chart(make_contribution_chart(contrib.loc[region]), width="stretch")
            st.caption("양수는 예측을 위로, 음수는 아래로 미는 요인입니다. 블렌드의 다른 절반(트리 모형)은 비선형이라 분해하지 않았습니다.")
        fig = make_sentiment_chart(kb, region)
        if fig is not None:
            st.markdown("**KB 심리지표 (최근 3년, 해당 지역이 속한 권역 기준)**")
            st.plotly_chart(fig, width="stretch")
    with tabs[2]:
        _validation_tab(fit, kb, region, horizon, pre)
    with tabs[3]:
        _rank_tab(fit, kb, horizon, region)
    with tabs[4]:
        _indicator_tab(series, horizon)


def render_precomputed() -> None:
    """Seoul / Gyeonggi with every chart, from the weekly nationwide fit: nothing is trained in the app."""
    try:
        with st.spinner("이번 주 계산 결과와 서울·경기 자료를 불러오는 중입니다 (처음 한 번 수십 초)."):
            content = load_bundle_bytes()
            view = load_view_panel()
            pre = read_bundle(content, view, view.fingerprint)
    except Exception as exc:  # noqa: BLE001 - any hub or download problem leaves the nationwide screen available
        st.error(f"이번 주 계산 결과를 불러오지 못했습니다: {exc}")
        st.info("저장소의 Actions에서 weekly-signals 실행이 끝났는지 확인하세요. 바로 보려면 왼쪽에서 '전국 분석'을 고르세요 (몇 분 걸립니다).")
        return
    kb = pre.kb
    groups = region_groups(kb)
    order = [g for g in bundle.PROVINCES if g in groups] + [g for g in groups if g not in bundle.PROVINCES]
    with st.sidebar:
        st.header("분석 설정")
        target_label = st.selectbox("분석 지표", ["매매지수", "전세지수"], index=0, key="pre_target")
        target = "sale" if target_label == "매매지수" else "jeonse"
        horizon = st.selectbox("예측 기간", list(HORIZONS), index=1, format_func=lambda v: f"{v}주", key="pre_horizon")
        group = st.selectbox("권역", order, key="pre_group")
        region = st.selectbox("지역", groups[group], index=0, key="pre_region")
    st.caption(f"서울·경기 · 기준일 {kb.last_date.date()} · 매주 전국 자료로 미리 학습한 결과를 씁니다. 여기서는 학습하지 않습니다.")
    if (pd.Timestamp.now().normalize() - kb.last_date).days > 24:
        st.warning("계산 결과가 3주 넘게 갱신되지 않았습니다. 저장소의 Actions 실행 기록을 확인하세요.")
    rate = load_rate(ecos_api_key()) if target == "sale" else None
    cd = load_cd(ecos_api_key()) if target == "sale" else None
    _warn_stale_rates(kb, rate, cd, "보정은 주간 실행 때 저장소의 금리 자료로 계산합니다")
    if target == "sale":
        show_trade_signal(kb, region, pre.signal_table)
    else:
        show_charts(kb, region, target)
    render_results(kb, pre.fits[target], region, horizon, target, target_label, rate, cd, "KB 데이터허브", pre)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="KB", layout="wide")
    _style()
    st.title(APP_TITLE)
    with st.sidebar:
        mode = st.radio("화면", ("서울·경기 (바로 열림)", "전국 분석 (직접 학습, 수 분)"), key="mode",
                        help="서울·경기 화면은 매주 전국 자료로 미리 학습한 결과를 씁니다. 전국 분석은 이 서버에서 직접 학습하며 파일을 올릴 수 있습니다.")
    if mode.startswith("서울"):
        render_precomputed()
        return
    st.markdown(
        """
        <div class="app-note">
        KB 주간 통계(데이터허브에서 자동으로 불러오거나 올린 XLSX)의 전국 지역 전체를 하나의 패널로 학습해 주간 가격지수의 13·26·52·104주 뒤 변화를 예측합니다.
        모든 성능 수치는 과거 시점마다 재학습해 미래를 맞혀 본 walk-forward 검증 결과이며, 투자 권유가 아닙니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("입력")
        uploaded = st.file_uploader("KB 주간시계열 XLSX 업로드 (선택)", type=["xlsx"], help="올리지 않으면 KB 데이터허브의 최신 주간 자료를 자동으로 불러옵니다.")
        use_hub = st.checkbox(
            "올린 파일에 최신 주간 자료 보강", value=True,
            help="업로드한 파일 이후에 KB 데이터허브(data.kbland.kr)가 공개한 주간 가격지수·심리지표를 붙여 예측 기준일을 앞당깁니다. "
                 "지역별로 워크북과 값이 정확히 일치하는 경우에만 사용하며, 실패하면 업로드한 파일만 씁니다. 비공식 공개 API를 사용합니다.",
        )
        sample_path = None
        use_sample = False
        if uploaded is None:
            try:
                sample_path = next(Path(".").glob("*_주간시계열.xlsx"))
                use_sample = st.checkbox("로컬 샘플 파일 사용", value=False)
            except StopIteration:
                sample_path = None
    kb, source_name = None, "KB 데이터허브"
    if uploaded is None and not use_sample:
        try:
            with st.spinner("KB 데이터허브에서 최신 주간 자료를 불러오는 중입니다 (처음 한 번 약 1분, 이후 6시간 동안 바로 열림)."):
                kb = load_latest_panel()
        except Exception as exc:  # noqa: BLE001 - the upload remains the fallback for any hub problem
            st.error(f"KB 데이터허브에서 자료를 불러오지 못했습니다: {exc}")
            st.info("왼쪽에서 KB 주간시계열 XLSX 파일을 올리면 그 파일로 분석합니다.")
            return
    else:
        file_bytes = uploaded.getvalue() if uploaded is not None else sample_path.read_bytes()
        source_name = uploaded.name if uploaded is not None else sample_path.name
        try:
            kb = load_panel(file_bytes)
        except Exception as exc:
            st.error(f"파일을 해석하지 못했습니다: {exc}")
            return
    for message in kb.warnings:
        st.warning(message)
    hub_report, hub_problem = None, None
    if use_hub and not kb.fingerprint.startswith("hub-"):
        kb, hub_report, hub_problem = extend_with_hub(kb)
    if hub_report is not None and hub_report.applied:
        st.info(hub_report.message + f" · 원본 워크북 기준일 {(hub_report.new_dates[0] - pd.Timedelta(weeks=1)).date()}")
    elif hub_problem:
        st.caption(f"KB 데이터허브 보강 미적용: {hub_problem}")

    groups = region_groups(kb)
    with st.sidebar:
        st.header("분석 설정")
        target_label = st.selectbox("분석 지표", ["매매지수", "전세지수"], index=0)
        target = "sale" if target_label == "매매지수" else "jeonse"
        horizon = st.selectbox("예측 기간", list(HORIZONS), index=1, format_func=lambda v: f"{v}주")
        group = st.selectbox("권역", list(groups), index=list(groups).index("서울특별시") if "서울특별시" in groups else 0)
        region = st.selectbox("지역", groups[group], index=0)
        seoul_overlay = st.checkbox(
            "서울 금리 보정 (기준금리·CD91)", value=True, disabled=target != "sale",
            help="서울은 유동성에 더 민감하다는 판단으로, 풀링 예측 위에 서울 시리즈에만 '기준금리·CD91 26주 변화'에 대한 보정(부호 제약)을 더합니다. "
                 "과거 검증에서 오차가 소폭 줄었지만(단측 p≈0.1) 통계적으로 확정된 수준은 아닙니다. 매매지수에만 적용됩니다.",
        )
        with st.expander("고급 (실험)"):
            use_macro = st.checkbox(
                "한국은행 ECOS 거시지표 피처 포함", value=False,
                help="검증에서 예측력이 개선되지 않았고 오히려 과적합 경향이 있어 기본은 끕니다.",
            )
            api_key = st.text_input("ECOS 인증키", value=ecos_api_key(), type="password") if use_macro else ""

    overlay_on = seoul_overlay and target == "sale"
    rate = load_rate(api_key or ecos_api_key()) if overlay_on else None
    cd = load_cd(api_key or ecos_api_key()) if overlay_on else None
    _warn_stale_rates(kb, rate, cd)
    if target == "sale":  # the buy / sell signals need no model training, so they appear before it
        show_trade_signal(kb, region)
    else:
        show_charts(kb, region, target)
    fit, fit_warnings = get_engine(kb, target, use_macro and bool(api_key), api_key, rate, cd)
    for message in fit_warnings:
        st.sidebar.warning(message)

    render_results(kb, fit, region, horizon, target, target_label, rate, cd, source_name)


if __name__ == "__main__":
    main()
