"""The default screen: Seoul and Gyeonggi from the precomputed weekly snapshot. Nothing is trained here.

The snapshot comes from the `signal-data` branch the weekly run writes; the copy bundled in the repository is used when that cannot be read.
The only other download is the price history of the region on screen, for its chart.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from . import hub, hub_panel, signals, snapshot

SNAPSHOT_URL = "https://raw.githubusercontent.com/dupletime-wq/kb_real_estate/signal-data/latest.json"
STALE_DAYS = 24
STATE = {True: "매수·보유", False: "매도·관망"}


@st.cache_data(show_spinner=False, ttl=3600)
def load_snapshot() -> dict | None:
    try:
        response = requests.get(SNAPSHOT_URL, timeout=10)
        published = response.json() if response.ok else None
    except (requests.RequestException, ValueError):
        published = None
    return snapshot.newest(published, snapshot.read(snapshot.BUNDLED))


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_history(region: str) -> pd.Series:
    """The region's weekly sale index from the data hub (one request)."""
    spec = json.loads(hub_panel.REGIONS.read_text(encoding="utf-8"))
    entry = next(r for r in spec["regions"] if r["key"] == region)
    data = hub._price_call(hub_panel.full_history(hub.http_getter(retries=2, timeout=30)), hub.PRICE_KINDS["sale"], entry["via"])
    dates = pd.DatetimeIndex(pd.to_datetime(data["날짜리스트"], format="%Y%m%d"))
    item = next(i for i in data["데이터리스트"] if i["지역코드"] == entry["code"])
    return hub._series(item["dataList"], dates).dropna()


def ranking(snap: dict, province: str | None = None) -> pd.DataFrame:
    """City / gu of Seoul and Gyeonggi by their 26-week sale change, best first."""
    rows = [{"지역": name, "시·도": r["province"], "순위": r["rank"], "26주 매매(%)": r["sale26_pct"], "26주 전세(%)": r["jeonse26_pct"], "판정": r["verdict"]}
            for name, r in snap["regions"].items() if r["rank"] is not None and (province is None or r["province"] == province)]
    return pd.DataFrame(rows).sort_values("순위", kind="stable").reset_index(drop=True)


def changed(snap: dict) -> list[str]:
    """Regions where one of the two rules switched in the snapshot's week."""
    return [name for name, r in snap["regions"].items() if snap["origin"] in (r["model"]["since"], r["price"]["since"])]


def chart(history: pd.Series, origin: pd.Timestamp, forecast: dict) -> go.Figure:
    history = history[history.index >= origin - pd.Timedelta(weeks=260)]
    base = float(history.asof(origin))
    steps = sorted(int(h) for h in forecast)
    dates = [origin] + [origin + pd.Timedelta(weeks=h) for h in steps]
    mid, low, high = ([base] + [base * (1 + forecast[str(h)][i] / 100) for h in steps] for i in range(3))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines", name="실제 지수", line=dict(color="#263238", width=2)))
    fig.add_trace(go.Scatter(x=dates, y=high, mode="lines", line=dict(color="rgba(30,136,229,0)"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=dates, y=low, mode="lines", line=dict(color="rgba(30,136,229,0)"), fill="tonexty", fillcolor="rgba(30,136,229,0.16)", name="90% 범위"))
    fig.add_trace(go.Scatter(x=dates, y=mid, mode="lines+markers", name="예측", line=dict(color="#1e88e5", width=2, dash="dash")))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"), yaxis_title="매매지수")
    return fig


def render() -> None:
    snap = load_snapshot()
    if not snap:
        st.error("계산된 결과가 아직 없습니다. 저장소의 Actions에서 weekly-signals를 실행하거나, 왼쪽에서 '상세 분석'을 고르세요.")
        return
    origin = pd.Timestamp(snap["origin"])
    st.caption(f"서울·경기 · 기준일 {origin.date()} · 매주 미리 계산한 결과라 여기서는 학습하지 않습니다.")
    if (pd.Timestamp.now().normalize() - origin).days > STALE_DAYS:
        st.warning("결과가 3주 넘게 갱신되지 않았습니다. 저장소의 Actions 실행 기록을 확인하세요.")
    with st.sidebar:
        province = st.radio("시·도", list(snapshot.PROVINCES), horizontal=True, key="light_province")
        names = [n for n, r in snap["regions"].items() if r["province"] == province]
        region = st.selectbox("지역", names, key="light_region")
    item = snap["regions"][region]

    st.subheader(region)
    side = lambda r: STATE[r["hold"]] + (f" ({r['since']}부터)" if r["since"] else " (전환 신호 없음)")
    box = {"매수·보유": st.success, "매도·관망": st.error, "엇갈림": st.warning}[item["verdict"]]
    box(f"**{item['verdict']}** · 모델 규칙: {side(item['model'])} · 가격 규칙: {side(item['price'])}")
    if not item["price_known"]:
        st.warning("이번 주 매매지수 실측값이 없어 이번 주 판단은 갱신되지 않았습니다.")
    cols = st.columns(3)
    cols[0].metric("최근 26주 매매", "-" if item["sale26_pct"] is None else f"{item['sale26_pct']:+.1f}%")
    cols[1].metric("최근 26주 전세", "-" if item["jeonse26_pct"] is None else f"{item['jeonse26_pct']:+.1f}%")
    cols[2].metric("상승률 순위 (서울·경기)", "-" if item["rank"] is None else f"{item['rank']} / {snap['ranked']}")
    t = signals.TRACK
    st.caption(f"신호의 과거 성적(2019–2026년 전국 시·구, 비용 2% 반영): 모델 연 {t['model']['annual_pct']:.1f}% · 가격 연 {t['price_only']['annual_pct']:.1f}% · "
               f"계속 보유 연 {t['always_hold']['annual_pct']:.1f}%. 이득은 대부분 2022–2023년 급락을 피한 데서 나왔고, 통계적으로 확정된 우위는 아닙니다.")

    forecast = item["forecast"]
    if forecast:
        st.markdown("**가격 예측 (참고)**")
        st.dataframe(pd.DataFrame([{"기간": f"{h}주 뒤", "예상 변화(%)": v[0], "90% 범위 하단(%)": v[1], "상단(%)": v[2]} for h, v in forecast.items()]),
                     width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(format="%+.1f") for c in ("예상 변화(%)", "90% 범위 하단(%)", "상단(%)")})
        errors = snap["accuracy"].get(item["province"], {})
        if errors:
            st.caption(f"{item['province']} 시·구의 과거 평균 오차: " + " · ".join(f"{h}주 {e['mae']:.1f}%p (방향 {e['direction_pct']:.0f}%)" for h, e in errors.items())
                       + ". 예측은 추세가 꺾이는 시점을 늦게 따라가므로 위의 신호를 먼저 보세요.")
        try:
            st.plotly_chart(chart(load_history(region), origin, forecast), width="stretch")
        except Exception as exc:  # noqa: BLE001 - the chart is optional; verdicts and forecasts above do not depend on it
            st.caption(f"지수 차트를 불러오지 못했습니다: {exc}")

    moved = changed(snap)
    with st.expander(f"이번 주에 신호가 바뀐 곳 ({len(moved)}곳)", expanded=bool(moved) and len(moved) <= 10):
        for name in moved:
            r = snap["regions"][name]
            st.write(f"{name} · {r['verdict']} (모델 {STATE[r['model']['hold']]}, 가격 {STATE[r['price']['hold']]})")
    with st.expander("어디를 살까: 최근 26주 상승률 순위"):
        table = ranking(snap, province)
        st.dataframe(table.drop(columns="시·도"), width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%+.1f") for c in ("26주 매매(%)", "26주 전세(%)")})
        st.caption("순위는 서울·경기 안에서 매긴 것입니다. 검증(2009–2026년)에서 수도권 안의 상승률 상위 20%는 이후 1년 평균보다 연 2.1%p 더 올랐습니다. "
                   "거래비용·세금 전 수치이며 시장이 꺾이는 해에는 뒤졌습니다.")
