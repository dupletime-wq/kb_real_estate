"""The fixed family of comparisons whose statistical verdicts the validation screen shows (all walk-forward backtests, not forward results).

The family, the primary metric and the tests are fixed here and in `evaluation.STAT_PLAN` before anything is run; Holm correction is over the whole
family, including comparisons that cannot be run for a given fit (they stay in the count and show "해당 없음"). Forecasts and intervals are not
changed by any of this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import EngineFit
from .evaluation import STAT_PLAN, compare_abs_errors, holm_adjust, holm_thresholds, verdict
from .kb_panel import KBPanel, seoul_region_keys

EVAL_STEP = 2  # the engine's walk-forward origin spacing in weeks
SCOPE_ALL, SCOPE_SEOUL, SCOPE_GYEONGGI = "전국 패널 전체", "서울 28개", "경기 10개 지역"
# (comparison, horizon, scope, targets it exists for): the family, in display order
FAMILY = (
    ("기본 모델 vs 무변화", 52, SCOPE_ALL, ("sale", "jeonse")),
    ("기본 모델 vs 무변화", 104, SCOPE_ALL, ("sale", "jeonse")),
    ("기본 모델 vs 과거 확정 평균수익률", 52, SCOPE_ALL, ("sale", "jeonse")),
    ("기본 모델 vs 과거 확정 평균수익률", 104, SCOPE_ALL, ("sale", "jeonse")),
    ("서울 금리 보정 후 vs 전", 52, SCOPE_SEOUL, ("sale",)),
    ("relative-momentum 후 vs 전", 52, SCOPE_SEOUL, ("sale",)),
    ("relative-momentum 후 vs 전", 104, SCOPE_SEOUL, ("sale",)),
    ("diffusion 후 vs 전", 52, SCOPE_GYEONGGI, ("sale",)),
)


def family_for(target: str) -> list[tuple[str, int, str]]:
    return [(name, h, scope) for name, h, scope, targets in FAMILY if target in targets]


def _pairs(fit: EngineFit, kb: KBPanel, name: str, h: int) -> tuple[pd.Series, pd.Series] | None:
    """(|error| of the new forecast, |error| of the base forecast) on identical rows, or None when the comparison does not exist for this fit."""
    if h not in fit.anchors:
        return None
    df = fit.predictions[h]
    if name == "기본 모델 vs 무변화":
        base = fit.baselines[h]["rw"].reindex(df.index)
        return (df["pred"] - df["y"]).abs(), (base - df["y"]).abs()
    if name == "기본 모델 vs 과거 확정 평균수익률":
        base = fit.baselines[h]["hist_mean"].reindex(df.index)
        return (df["pred"] - df["y"]).abs(), (base - df["y"]).abs()
    if name == "서울 금리 보정 후 vs 전":
        if "pred_raw" not in df or not (df["pred_raw"] != df["pred"]).any():  # no overlay was applied at this horizon
            return None
        seoul = df.index.get_level_values("region").isin(seoul_region_keys(kb.hierarchy))
        return (df["pred"] - df["y"]).abs()[seoul], (df["pred_raw"] - df["y"]).abs()[seoul]
    if name == "relative-momentum 후 vs 전":
        from .relative_momentum import apply_relative_momentum

        try:
            cand, _ = apply_relative_momentum(fit, kb)
        except ValueError:
            return None
        seoul = df.index.get_level_values("region").isin(seoul_region_keys(kb.hierarchy))
        return (cand.predictions[h]["pred"] - df["y"]).abs()[seoul], (df["pred"] - df["y"]).abs()[seoul]
    if name == "diffusion 후 vs 전":
        from .sale_signals import DESTINATIONS, apply_diffusion

        try:
            cand = apply_diffusion(fit, kb)
        except ValueError:
            return None
        inside = df.index.get_level_values("region").isin(DESTINATIONS)
        return (cand.predictions[h]["pred"] - df["y"]).abs()[inside], (df["pred"] - df["y"]).abs()[inside]
    return None


def run_family(fit: EngineFit, kb: KBPanel, target: str = "sale") -> pd.DataFrame:
    """One row per comparison of the fixed family: MAE, improvement and its 95% interval, raw and Holm-adjusted p of the block sign-flip test,
    the supplementary DM p, valid time blocks, the smallest attainable p and the verdict."""
    plan = family_for(target)
    rows = []
    for name, h, scope in plan:
        pair = _pairs(fit, kb, name, h)
        row = {"비교": name, "예측 기간(주)": h, "범위": scope}
        if pair is None:
            row.update(p_raw=float("nan"), min_p=float("nan"), blocks_total=0, blocks_effective=0, origins=0, improvement_pct=float("nan"), 판정="해당 없음")
        else:
            row.update(compare_abs_errors(pair[0], pair[1], h, EVAL_STEP))
        rows.append(row)
    raw = [r["p_raw"] for r in rows]
    for r, p, step in zip(rows, holm_adjust(raw), holm_thresholds(raw)):
        r["p_holm"], r["holm_threshold"] = p, step
        if r.get("판정") != "해당 없음":
            r["판정"] = verdict(r)
    return pd.DataFrame(rows)


DISPLAY = {
    "비교": "비교", "예측 기간(주)": "기간(주)", "범위": "범위", "origins": "검정 표본(비중첩 기준일)", "MAE_base_pp": "기준 MAE(%p)", "MAE_new_pp": "비교 MAE(%p)",
    "improvement_pct": "개선율(%) · 검정 표본", "improve_lo_pct": "95% 하한(%)", "improve_hi_pct": "95% 상한(%)", "improvement_full_pct": "전체 표본 개선율(%) · 참고",
    "p_raw": "원본 p", "p_holm": "Holm 보정 p", "holm_threshold": "Holm 단계 임계값", "blocks_total": "전체 블록", "blocks_effective": "유효 블록(차이≠0)",
    "min_p": "검정 가능 최소 p", "p_offset_min": "시작점별 p 최소", "p_offset_max": "시작점별 p 최대", "direction_agree_pct": "시작점별 방향 일치(%)",
    "dm_p": "DM p(전체 표본·보조)", "판정": "판정",
}


def display_table(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[c for c in DISPLAY if c in frame]].rename(columns=DISPLAY)


def forward_status(log_dir, kb: KBPanel) -> dict:
    """What the forward log holds: recorded rows and how many have matured into a realised result (0 means there is nothing to show yet)."""
    from pathlib import Path

    from .forecastlog import load_log, score_log

    if not Path(log_dir).is_dir():
        return {"logged": 0, "matured": 0, "origins": 0}
    log = load_log(Path(log_dir))
    if log.empty:
        return {"logged": 0, "matured": 0, "origins": 0}
    scored = score_log(log, kb)
    done = scored.dropna(subset=["y"])
    return {"logged": int(len(log)), "matured": int(len(done)), "origins": int(done["origin"].nunique()) if len(done) else 0}
