from __future__ import annotations

from pathlib import Path
import hashlib
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from kbforecast import dashboard as dash
from kbforecast.engine import ENGINE_VERSION, EngineFit, fit_engine, forecast_region, validation_summary
from kbforecast.hub import HubData, HubReport, extend_kb_panel, fetch_hub
from kbforecast.indicators import IndicatorResult, evaluate_indicators
from kbforecast.kb_panel import KBPanel, parse_kb_panel, seoul_region_keys
from kbforecast.macro import ecos_api_key, load_macro, macro_weekly
from kbforecast.report import validation_table
from kbforecast.overlay import RateSeries, load_base_rate, load_cd91, scenario_adjustments

APP_TITLE = "KB 부동산 시세 예측 대시보드"
CACHE_DIR = Path(".cache")
HUB_TTL_SECONDS = 6 * 3600
HORIZONS = (13, 26, 52, 104)
VIEWS = ("예측·검증", "전향 검증", "데이터 상태", "보조지표 연구")  # only the first one fits the engine; the others read logs and data files
PROVINCE_ORDER = (
    "서울특별시", "경기도", "인천광역시", "부산광역시", "대구광역시", "대전광역시", "울산광역시", "(구)광주광역시",
    "전남광주통합특별시", "세종특별자치시", "강원특별자치도", "충청북도", "충청남도", "전북특별자치도",
    "(구)전라남도", "경상북도", "경상남도", "제주도",
)


# ----------------------------------------------------------------------------- data / engine plumbing
@st.cache_data(show_spinner=False)
def load_panel(file_bytes: bytes) -> KBPanel:
    return parse_kb_panel(file_bytes)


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
        with st.status("전국 패널 예측 엔진을 학습하고 검증하는 중입니다 (파일당 최초 1회, 약 3~4분).", expanded=True) as status:
            bar = st.progress(0.0, text="준비 중")

            def progress(done: int, total: int, message: str) -> None:
                bar.progress(min(1.0, done / max(total, 1)), text=message)

            fit = fit_engine(model_kb, macro_w, use_macro=use_macro, rate=rate, cd=cd, progress=progress, target=target)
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
def make_forecast_chart(history: pd.Series, path: pd.DataFrame, y_title: str) -> go.Figure:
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
    show_macd = "MACD" in active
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
    if show_macd:
        fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["macd"], name="MACD", line=dict(color="#1565c0", width=1.5)), row=2, col=1)
        fig.add_trace(go.Scatter(x=indicators["date"], y=indicators["macd_signal"], name="MACD Signal", line=dict(color="#ef6c00", width=1)), row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=20, r=20, t=35, b=20), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig.update_yaxes(title_text="KB 가격지수", row=1, col=1)
    if show_macd:
        fig.update_yaxes(title_text="MACD", row=2, col=1)
    else:
        fig.update_yaxes(visible=False, row=2, col=1)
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
        "다만 개선은 2014~19년에 집중되었고, 전세가 급등한 2020~21년에는 26·52주 오차가 오히려 약 8~10% 커졌습니다. 보정 전후 비교는 '검증' 탭에 있습니다."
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
                f"참고(과거 실제 기록, {region}): 지난 4년 구간 수익률은 최소 {past.min():+.1f}% ~ 중앙값 {past.median():+.1f}% ~ 최대 {past.max():+.1f}% "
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


def _validation_tab(fit: EngineFit, kb: KBPanel, region: str, horizon: int) -> None:
    seoul = tuple(sorted(seoul_region_keys(kb.hierarchy)))
    table, cols = validation_table(fit, region, seoul, HORIZONS)
    if table.empty:
        st.info("검증 결과가 없습니다.")
        return
    st.dataframe(
        table[cols], width="stretch", hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in cols[3:]} | {"구간 적중률": st.column_config.NumberColumn(format="%.1f%%")},
    )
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
        st.caption("서울 시리즈는 보정하지 않으므로 '서울 28개 지역 평균'의 보정 전후는 같습니다. 개선은 주로 2014~19년에 나타났고 2020~21년 급등기에는 오히려 오차가 커졌습니다(README 참고).")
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


def _rank_tab(fit: EngineFit, kb: KBPanel, horizon: int) -> None:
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
    st.dataframe(view.sort_values("예측 수익률(%)", ascending=False), width="stretch", hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("예측 수익률(%)", "하단(%)", "상단(%)")})
    st.caption(f"{anchor}주 후 누적 수익률 예측(기준일 {fit.last_date.date()}). 하단·상단은 예측구간입니다.")


# ----------------------------------------------------------------------------- forward validation, data status and research views (no engine fit)
@st.cache_data(show_spinner=False)
def _scored_cached(signature: tuple, kb_fingerprint: str, _kb: KBPanel, _dirs: tuple[str, ...]) -> pd.DataFrame:
    return dash.load_scored([Path(d) for d in _dirs], _kb)


def _forward_view(kb: KBPanel, hub_report: HubReport | None, hub_problem: str | None) -> None:
    st.subheader("전향 검증 — 실제 미래 예측 성적")
    st.info(
        "이 화면의 성적은 **결과가 나오기 전에 기록한 예측**을 이후 실제 관측값으로 채점한 것입니다. '예측·검증' 화면의 과거 백테스트(walk-forward)와는 다릅니다. "
        "후보를 같은 과거 자료에서 고른 선택 편향이 없는 유일한 증거이지만, 성숙한 원점이 적을 때는 우열을 판단하지 마세요."
    )
    dirs = dash.default_log_dirs()
    if not dirs:
        st.warning("전향 기록 디렉터리(`forecast_log/`, `forward_log/`)를 찾지 못했습니다. `scripts/forecast_log.py log` 또는 주간 자동화(docs/weekly_automation.md)로 기록을 만드세요.")
        return
    scored = _scored_cached(dash.log_signature(dirs), kb.fingerprint, kb, tuple(str(d) for d in dirs))
    ov = dash.overview(scored)
    cols = st.columns(4)
    cols[0].metric("성숙한 예측 원점", f"{ov['origins_matured']}개", help="채점된 예측이 있는 원점 수(전체 기록 원점 %d개)" % ov["origins"])
    cols[1].metric("성숙한 예측 건수", f"{ov['matured']:,}")
    cols[2].metric("만기 전 예측", f"{ov['pending']:,}", help=f"채점에서 제외된 무효·소급 건수 {ov['excluded']:,}")
    cols[3].metric("다음 만기일", "-" if ov["next_maturity"] is None else str(pd.Timestamp(ov["next_maturity"]).date()))
    opts = dash.options(scored)
    if not opts:
        st.info("기록된 예측이 없습니다.")
        return
    c1, c2, c3 = st.columns(3)
    target = c1.selectbox("대상", list(opts), format_func=lambda t: dash.TARGET_LABELS.get(t, t), key="fwd_target")
    regions = dash.regions_for(kb, scored, target)
    region = c2.selectbox("지역", regions, index=regions.index("서울특별시") if "서울특별시" in regions else 0, key="fwd_region")
    horizons = opts[target]["horizons"]
    horizon = c3.selectbox("예측 기간", horizons, index=horizons.index(dash.default_horizon(scored, target)), format_func=lambda h: f"{h}주", key="fwd_horizon")
    variants = st.multiselect("비교할 모델", opts[target]["variants"], default=opts[target]["variants"], key="fwd_variants")
    if not variants:
        st.info("비교할 모델을 하나 이상 고르세요.")
        return
    scope = st.radio("집계 범위", ["선택 지역", "서울 28개 시리즈 평균"], horizontal=True, key="fwd_scope")
    seoul = dash.seoul_keys(kb)
    kind = "region" if scope == "선택 지역" else "seoul"
    table = dash.summary_by_variant(scored[scored["variant"].isin(variants)], target, horizon, region, seoul, kind)
    if table.empty:
        nxt = ov["next_maturity"]
        st.info("선택한 조건에서 아직 성숙해 채점된 예측이 없습니다." + (f" 가장 이른 만기일은 {pd.Timestamp(nxt).date()}입니다." if nxt is not None else ""))
    else:
        shown = table.rename(columns={"variant": "모델", "origins": "원점 수", "n": "건수", "MAE_pp": "평균오차(%p)", "bias_pp": "편향(%p)", "no_change_MAE_pp": "무변화 평균오차(%p)",
                                       "direction_hit": "방향 적중률", "interval_coverage": "구간 적중률", "interval_width_pp": "구간 폭(%p)", "winkler90_pp": "구간점수(%p)", "improve_vs_no_change_pct": "무변화 대비 개선(%)", "sample": "표본"})
        st.dataframe(shown, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("평균오차(%p)", "편향(%p)", "무변화 평균오차(%p)", "구간 폭(%p)", "구간점수(%p)", "무변화 대비 개선(%)")}
                     | {"방향 적중률": st.column_config.NumberColumn(format="%.2f"), "구간 적중률": st.column_config.NumberColumn(format="%.2f")})
        if (table["origins"] < dash.MIN_ORIGINS_FOR_INFERENCE).any():
            st.warning(f"**표본 부족**: 성숙한 원점이 {dash.MIN_ORIGINS_FOR_INFERENCE}개 미만이라 모델 간 우열이나 구간 적중률의 높고 낮음을 해석하지 않습니다.")
    cum = dash.cumulative_mae(scored, target, horizon, region, variants, seoul, kind)
    if not cum.empty:
        fig = go.Figure()
        for variant, g in cum.groupby("variant"):
            fig.add_trace(go.Scatter(x=g["target_date"], y=g["cumulative_mae_pp"], mode="lines+markers", name=variant))
        fig.update_layout(title="누적 평균오차(성숙한 원점 기준, %p)", yaxis_title="%p", xaxis_title="만기일", height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    pva = dash.prediction_vs_actual(scored, target, horizon, region, variants)
    if not pva.empty:
        fig = go.Figure()
        for variant, g in pva.groupby("variant"):
            fig.add_trace(go.Scatter(x=g["target_date"], y=g["pred_pct"], mode="lines+markers", name=f"{variant} 예측"))
        done = pva[pva["matured"]].drop_duplicates(["target_date"])
        if not done.empty:
            fig.add_trace(go.Scatter(x=done["target_date"], y=done["y_pct"], mode="markers", name="실현값", marker=dict(color="black", size=9, symbol="diamond")))
        fig.update_layout(title=f"{region} {horizon}주 후 수익률(%): 예측과 실현", yaxis_title="%", xaxis_title="만기일", height=380, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        with st.expander("예측·실현 값"):
            st.dataframe(pva[["variant", "origin", "target_date", "pred_pct", "lo_pct", "hi_pct", "y_pct", "matured", "invalid_reason"]], hide_index=True, width="stretch")


def _status_view(kb: KBPanel, hub_report: HubReport | None, hub_problem: str | None) -> None:
    st.subheader("데이터 상태")
    key = ecos_api_key()
    rows = dash.data_status(kb, load_rate(key), load_cd(key), hub_report, hub_problem)
    icons = {"ok": "✅", "warn": "⚠️", "missing": "⛔", "info": "ℹ️"}
    table = pd.DataFrame([{"상태": icons.get(r["state"], ""), "항목": r["item"], "값": r["value"], "설명": r["note"]} for r in rows])
    st.dataframe(table, hide_index=True, width="stretch")
    summary = dash.automation_status()
    if summary and summary.get("steps"):
        with st.expander("마지막 자동화 실행의 단계별 결과"):
            st.dataframe(pd.DataFrame(summary["steps"])[["name", "status", "seconds", "message"]], hide_index=True, width="stretch")
    st.caption("금리 자료가 KB 자료보다 오래되었으면 최근 금리 변화가 서울 금리 보정에 들어가지 않습니다. 자동 갱신에는 ECOS 인증키가 필요합니다(docs/weekly_automation.md).")


def _research_view(kb: KBPanel, hub_report: HubReport | None, hub_problem: str | None) -> None:
    st.subheader("보조지표 연구 (예측에 사용되지 않음)")
    st.warning(
        "이 화면의 지표는 **연구용 후보**입니다. 운영 모델에는 쓰이지 않으며, 사전 등록한 평가에서 K-HAI가 서울 매매 예측을 개선하지 못했습니다(docs/research_v9_khai.md). "
        "아래 그래프는 현황 참고용이고 예측이 개선되었다는 뜻이 아닙니다."
    )
    khai = dash.khai_series()
    if khai is None:
        st.info("K-HAI 데이터 파일(`data/external/khai_regional_qy.csv`)이 없어 이 화면을 표시하지 않습니다. `python scripts/fetch_external.py khai`로 받을 수 있습니다.")
    else:
        levels = khai.pivot(index="observation_date", columns="region", values="value").sort_index()
        seoul = levels["서울"]
        pct = seoul.rolling(20, min_periods=20).apply(lambda w: float((w <= w[-1]).mean()) * 100, raw=True)
        c = st.columns(3)
        c[0].metric("서울 K-HAI 최신", f"{seoul.iloc[-1]:.1f}", help=f"{seoul.index[-1].date()} 분기 말 기준(발표는 보통 분기 종료 후 약 3개월)")
        c[1].metric("최근 20분기 내 백분위", "-" if pd.isna(pct.iloc[-1]) else f"{pct.iloc[-1]:.0f}%")
        c[2].metric("서울 − 전국", f"{seoul.iloc[-1] - levels['전국'].iloc[-1]:+.1f}")
        fig = go.Figure()
        for name in ("서울", "경기", "인천", "전국"):
            if name in levels:
                fig.add_trace(go.Scatter(x=levels.index, y=levels[name], mode="lines", name=name))
        fig.update_layout(title="K-HAI 장기 추이(높을수록 구입 부담이 큼)", height=380, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        gap = go.Figure()
        for name in ("전국", "경기"):
            if name in levels:
                gap.add_trace(go.Scatter(x=levels.index, y=seoul - levels[name], mode="lines", name=f"서울 − {name}"))
        gap.update_layout(title="서울과 다른 지역의 부담 차이", height=320, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(gap, width="stretch")
        st.caption("출처: 한국주택금융공사, 주택금융통계시스템(HOUSTAT). 최신 개정본이며 당시 공개된 값이 아닐 수 있습니다.")
    sent = go.Figure()
    for name, label in (("buyer", "매수우위지수"), ("jeonse_supply", "전세수급지수")):
        frame = kb.sentiment.get(name)
        if frame is not None and "서울특별시" in frame:
            s = frame["서울특별시"].dropna().iloc[-156:]
            sent.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=f"서울 {label}"))
    if sent.data:
        sent.update_layout(title="KB 심리지표(서울, 최근 3년)", height=320, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(sent, width="stretch")
    api_key = ecos_api_key()
    rate, cd = load_rate(api_key), load_cd(api_key)
    st.caption(f"기준금리 {rate.known_through.date()}까지, CD91 {cd.known_through.date()}까지(출처: {rate.source}). 금리 자료가 오래되면 '변동 없음'이 아니라 '수집되지 않음'입니다.")


# ----------------------------------------------------------------------------- main
def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="KB", layout="wide")
    _style()
    st.title(APP_TITLE)
    st.markdown(
        """
        <div class="app-note">
        KB 주간시계열 XLSX의 전국 지역 전체를 하나의 패널로 학습해 주간 가격지수의 13·26·52·104주 뒤 변화를 예측합니다.
        모든 성능 수치는 과거 시점마다 재학습해 미래를 맞혀 본 walk-forward 검증 결과이며, 투자 권유가 아닙니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("입력")
        uploaded = st.file_uploader("KB 주간시계열 XLSX 업로드", type=["xlsx"])
        use_hub = st.checkbox(
            "KB 데이터허브 최신 주간 자료 보강", value=True,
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
    if uploaded is None and not use_sample:
        st.info("왼쪽에서 `20260420_주간시계열.xlsx`와 같은 KB 주간시계열 파일을 업로드하세요.")
        return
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
    if use_hub:
        kb, hub_report, hub_problem = extend_with_hub(kb)
    if hub_report is not None and hub_report.applied:
        st.info(hub_report.message + f" · 원본 워크북 기준일 {(hub_report.new_dates[0] - pd.Timedelta(weeks=1)).date()}")
    elif hub_problem:
        st.caption(f"KB 데이터허브 보강 미적용: {hub_problem}")

    with st.sidebar:
        view = st.radio("화면", VIEWS, index=0, help="'예측·검증' 화면만 예측 엔진을 학습합니다. 나머지 화면은 기록 파일과 자료 파일만 읽어서 바로 열립니다.")
    if view != VIEWS[0]:
        {"전향 검증": _forward_view, "데이터 상태": _status_view, "보조지표 연구": _research_view}[view](kb, hub_report, hub_problem)
        return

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
    stale = [name for name, series in (("기준금리", rate), ("CD91", cd)) if series is not None and series.known_through < kb.last_date]
    if stale:
        st.sidebar.warning(
            f"{', '.join(stale)} 자료가 워크북 기준일보다 오래되어 그 이후 금리 변화는 보정에 들어가지 않습니다 "
            "(ECOS 인증키를 넣으면 최신 자료로 갱신됩니다)."
        )
    fit, fit_warnings = get_engine(kb, target, use_macro and bool(api_key), api_key, rate, cd)
    for message in fit_warnings:
        st.sidebar.warning(message)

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
            st.plotly_chart(make_forecast_chart(series, fc.path, f"KB {target_label}"), width="stretch")
            if horizon >= 78:
                st.warning(
                    "104주(2년) 예측은 검증 표본이 적습니다(중첩 없는 원점 5개 안팎). 2~4년 뒤에는 '무변화'가 아니라 '과거 평균 상승률'이 현실적인 비교 기준이며, "
                    "관측값 전용 검증에서 그 기준 대비 개선은 서울 약 18%(평균오차 7.9%p vs 9.7%p), 전국 약 10%(8.6%p vs 9.6%p)이고 전국은 2020년 이후 구간에서 무변화보다 낫지 않았습니다. "
                    "서울은 과소예측 편향(−2.6%p)도 있습니다. "
                    + (
                        "예측구간(목표 90%)은 2014년 이후 검증 전체에서 실제로 서울·전국 모두 약 90% 들어왔지만, 2020~21년 상승기에는 79~86%에 그쳤습니다(검증 탭). "
                        if target == "sale"
                        else "예측구간의 실제 적중률은 검증 탭에서 확인하세요(전세는 구간이 넓게 잡혀 목표 90%보다 높게 나옵니다). "
                    )
                    + "참고용으로만 보세요."
                )
            _overlay_note(fit, region, horizon)
            _drift_note(fit, region, horizon)
            _rate_scenario(fit, region, horizon, rate, cd)
            _four_year_scenarios(series, region)
            with st.expander("기간별 예측 수익률", expanded=False):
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
        _validation_tab(fit, kb, region, horizon)
    with tabs[3]:
        _rank_tab(fit, kb, horizon)
    with tabs[4]:
        ind = evaluate_indicators(series, min(13, horizon))
        if ind.passed_summary.empty:
            st.info("이번 데이터와 검증 기준에서 통과한 기술지표 신호가 없습니다. 차트에는 가격 흐름과 보조 이동평균만 표시합니다.")
        else:
            st.dataframe(
                ind.passed_summary.drop(columns=["passed"]).rename(
                    columns={"indicator": "지표", "signal": "신호", "direction": "검증 방향", "samples": "표본 수",
                             "hit_rate_pct": "적중률(%)", "mean_forward_return_pct": "평균 선행수익률(%)", "p_value": "p-value"}
                ),
                width="stretch", hide_index=True,
                column_config={"적중률(%)": st.column_config.NumberColumn(format="%.1f"),
                               "평균 선행수익률(%)": st.column_config.NumberColumn(format="%.3f"),
                               "p-value": st.column_config.NumberColumn(format="%.4f")},
            )
        st.plotly_chart(make_technical_chart(series, ind), width="stretch")


if __name__ == "__main__":
    main()
