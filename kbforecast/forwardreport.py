"""Forward-validation results: the CSV / JSON / Markdown files the weekly run publishes.

Everything here reads a *scored* log (`forecastlog.score_log`) and reports only official rows (prospective records, logged before their target
date, observed prices, no rebase) as forward results. A result built on few origins is labelled as insufficient instead of being interpreted:
the same market regime and overlapping horizons make a handful of origins look far more informative than they are.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import ENGINE_VERSION
from .forecastlog import compare_variants, official, recover_log_dir
from .intervals import interval_score
from .kb_panel import KBPanel, seoul_region_keys

MIN_ORIGINS_FOR_INFERENCE = 12  # origins (not rows) before a difference between models is described as anything more than "too early to say"
OUTPUT_FILES = (
    "forward_summary.csv", "forward_by_region.csv", "forward_by_horizon.csv", "forward_by_period.csv", "forward_paired_comparison.csv",
    "forward_interval_summary.csv", "forward_data_quality.json", "forward_report.md",
)


def _metrics(g: pd.DataFrame) -> dict:
    err = g["pred"] - g["y"]
    n = len(g)
    out = {
        "origins": int(g["origin"].nunique()), "matured_n": int(n),
        "MAE_pp": float(err.abs().mean() * 100), "RMSE_pp": float(np.sqrt((err**2).mean()) * 100), "bias_pp": float(err.mean() * 100),
        "direction_hit": float((np.sign(g["pred"]) == np.sign(g["y"])).mean()),
        "rw_MAE_pp": float(g["y"].abs().mean() * 100),
        "interval_coverage": float(((g["y"] >= g["lo"]) & (g["y"] <= g["hi"])).mean()),
        "interval_width_pp": float((g["hi"] - g["lo"]).mean() * 100),
        "interval_median_width_pp": float((g["hi"] - g["lo"]).median() * 100),
        "winkler90_pp": float(interval_score(g["y"], g["lo"], g["hi"]).mean() * 100),
        "below_rate": float((g["y"] < g["lo"]).mean()), "above_rate": float((g["y"] > g["hi"]).mean()),
    }
    out["improvement_vs_no_change_pct"] = float((1 - out["MAE_pp"] / out["rw_MAE_pp"]) * 100) if out["rw_MAE_pp"] else float("nan")
    out["sample"] = "sufficient" if out["origins"] >= MIN_ORIGINS_FOR_INFERENCE else f"insufficient (origins {out['origins']} < {MIN_ORIGINS_FOR_INFERENCE})"
    return out


def _counts(scored: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Forecast counts per key: all, matured (scorable), pending (target date not reached) and invalid (matured but unusable, with reasons)."""
    s = scored.assign(
        _official=scored["y"].notna() & scored["forward_valid"].fillna(False).astype(bool),
        _pending=scored["invalid_reason"].eq("immature"),
    )
    s["_invalid"] = ~s["_official"] & ~s["_pending"]
    g = s.groupby(keys)
    out = g.agg(forecasts=("pred", "size"), matured=("_official", "sum"), pending=("_pending", "sum"), invalid=("_invalid", "sum")).reset_index()
    return out


def _grouped(done: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **_metrics(g)} for k, g in done.groupby(keys)]
    return pd.DataFrame(rows)


def _vs_baselines(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Add each row's MAE improvement (%) over the engine's `current` variant (label = ENGINE_VERSION) and its corrections-`off` variant
    (label = ENGINE_VERSION + "-off") for the same target / horizon / region set; empty where that reference does not exist or is the row itself."""
    out = frame.copy().reset_index(drop=True)
    on = [k for k in keys if k != "variant"]
    if "MAE_pp" not in out:  # nothing has matured yet: only forecast counts exist
        out["MAE_pp"] = np.nan
    for name, label in (("current", ENGINE_VERSION), ("off", f"{ENGINE_VERSION}-off")):
        ref = out.loc[out["variant"] == label, on + ["MAE_pp"]].rename(columns={"MAE_pp": "_ref"})
        merged = out[on + ["variant", "MAE_pp"]].merge(ref, on=on, how="left")
        gain = (1 - merged["MAE_pp"] / merged["_ref"]) * 100
        out[f"improvement_vs_{name}_pct"] = np.where(merged["variant"] != label, gain, np.nan)
    return out


def build_forward_outputs(scored: pd.DataFrame, kb: KBPanel, log_dir: Path | None = None, extra: dict | None = None, compare: list[tuple[str, str]] | None = None) -> dict:
    """{filename: DataFrame | dict | str} for every output file. `compare` lists (base variant, new variant) pairs for the paired table."""
    done = official(scored)
    seoul = seoul_region_keys(kb.hierarchy)
    done = done.assign(set_=np.where(done["region"].isin(seoul), "서울", "그 외"))
    results: dict = {}
    base_keys = ["target", "variant", "horizon"]
    # summary: per target, variant, region set (Seoul / all) and horizon
    parts = []
    for label, sub in (("서울", done[done["region"].isin(seoul)]), ("전체", done)):
        if sub.empty:
            continue
        g = _grouped(sub, base_keys)
        g.insert(2, "set", label)
        parts.append(g)
    summary = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=base_keys + ["set"])
    counts = _counts(scored, base_keys)
    summary = summary.merge(counts, on=base_keys, how="outer") if not summary.empty or not counts.empty else summary
    results["forward_summary.csv"] = _vs_baselines(summary.sort_values(base_keys + (["set"] if "set" in summary else [])).reset_index(drop=True), base_keys + ["set"]) if not summary.empty else summary
    results["forward_by_horizon.csv"] = _grouped(done, base_keys) if not done.empty else pd.DataFrame(columns=base_keys)
    results["forward_by_region.csv"] = _grouped(done, ["target", "variant", "region", "horizon"]) if not done.empty else pd.DataFrame(columns=["target", "variant", "region", "horizon"])
    by_period = done.assign(origin_quarter=done["origin"].dt.to_period("Q").astype(str)) if not done.empty else done.assign(origin_quarter=[])
    results["forward_by_period.csv"] = _grouped(by_period, ["target", "variant", "origin_quarter", "horizon"]) if not done.empty else pd.DataFrame(columns=["target", "variant", "origin_quarter", "horizon"])
    interval_cols = ["target", "variant", "horizon", "origins", "matured_n", "interval_coverage", "interval_width_pp", "interval_median_width_pp", "winkler90_pp", "below_rate", "above_rate", "sample"]
    by_h = results["forward_by_horizon.csv"]
    results["forward_interval_summary.csv"] = by_h[[c for c in interval_cols if c in by_h]] if not by_h.empty else pd.DataFrame(columns=interval_cols)
    pairs = compare or []
    frames = []
    for base, new in pairs:
        paired = compare_variants(scored, kb, base, new)
        if not paired.empty:
            frames.append(paired.assign(base_variant=base, new_variant=new, sample=np.where(paired["origins"] >= MIN_ORIGINS_FOR_INFERENCE, "sufficient", "insufficient")))
    results["forward_paired_comparison.csv"] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["target", "set", "horizon", "origins", "n", "MAE_base", "MAE_new", "MAE_change_pct", "base_variant", "new_variant", "sample"])

    # data quality
    reasons = scored["invalid_reason"].replace("", "scored").value_counts().to_dict() if not scored.empty else {}
    last_data = kb.sale.index.max()
    pending = scored[scored["invalid_reason"] == "immature"]
    quality = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kb_last_date": str(last_data.date()),
        "log_files": int(scored["log_file"].nunique()) if "log_file" in scored else 0,
        "origins": sorted({str(d.date()) for d in scored["origin"]}) if not scored.empty else [],
        "forecasts_logged": int(len(scored)),
        "matured_scored_forward": int(len(done)),
        "pending_not_yet_matured": int(len(pending)),
        "invalid_or_excluded": {k: int(v) for k, v in reasons.items() if k not in ("scored", "immature")},
        "retrospective_or_backfill_rows_excluded": int((~scored["forward_valid"].fillna(False).astype(bool)).sum()) if not scored.empty else 0,
        "rows_with_revised_origin_value": int(scored["origin_revised"].sum()) if "origin_revised" in scored and not scored.empty else 0,
        "next_maturity_date": None if pending.empty else str(pending["target_date"].min().date()),
        "min_origins_for_inference": MIN_ORIGINS_FOR_INFERENCE,
        "origins_with_matured_results": int(done["origin"].nunique()) if not done.empty else 0,
        "inference_allowed": bool(not done.empty and done["origin"].nunique() >= MIN_ORIGINS_FOR_INFERENCE),
        "data_versions": {
            "multiple_input_snapshots_for_same_origin_variant": int(
                scored.groupby(["origin", "target", "variant"])["input_snapshot_hash"].nunique().gt(1).sum()
            ) if "input_snapshot_hash" in scored and not scored.empty else 0
        },
        "log_dir_problems": recover_log_dir(log_dir) if log_dir is not None else [],
    }
    if extra:
        quality.update(extra)
    results["forward_data_quality.json"] = quality
    results["forward_report.md"] = _markdown(results, quality)
    return results


def _table(df: pd.DataFrame, cols: list[str], digits: int = 2, limit: int = 40) -> str:
    if df.empty:
        return "_(아직 성숙한 예측이 없습니다)_\n"
    d = df[[c for c in cols if c in df]].head(limit).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(digits)
    header = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    body = "".join("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |\n" for row in d.itertuples(index=False))
    return header + body


def _markdown(results: dict, q: dict) -> str:
    summary: pd.DataFrame = results["forward_summary.csv"]
    paired: pd.DataFrame = results["forward_paired_comparison.csv"]
    lines = [
        "# 전향 검증 보고서", "",
        f"- 생성: {q['generated_utc']} · KB 자료 마지막 주: {q['kb_last_date']}",
        f"- 기록 파일 {q['log_files']}개, 원점 {len(q['origins'])}개 ({', '.join(q['origins'][-5:])}), 기록된 예측 {q['forecasts_logged']}건",
        f"- 성숙해 채점된 전향 예측 **{q['matured_scored_forward']}건**(원점 {q['origins_with_matured_results']}개), 아직 만기 전 {q['pending_not_yet_matured']}건"
        + (f", 다음 만기일 {q['next_maturity_date']}" if q["next_maturity_date"] else ""),
        f"- 제외된 예측(무효·누락·소급 등): {sum(q['invalid_or_excluded'].values())}건 {q['invalid_or_excluded'] or ''}",
        "",
    ]
    if not q["inference_allowed"]:
        lines += [f"> **표본 부족**: 성숙한 원점이 {q['origins_with_matured_results']}개로 기준({q['min_origins_for_inference']}개) 미만이라 모델 간 우열이나 구간 적중률의 높고 낮음에 대해 결론을 내리지 않습니다. 아래 수치는 기록일 뿐입니다.", ""]
    lines += ["## 대상·변형·기간별 성적 (전체 지역)", "", _table(summary[summary["set"] == "전체"] if "set" in summary and not summary.empty else summary,
                                                          ["target", "variant", "horizon", "origins", "matured_n", "pending", "invalid", "MAE_pp", "rw_MAE_pp", "bias_pp", "interval_coverage", "interval_width_pp", "winkler90_pp", "sample"]), ""]
    lines += ["## 짝지은 비교 (같은 원점·지역·기간, 음수 = 후자가 더 좋음)", "", _table(paired[paired["set"] == "전체"] if not paired.empty else paired,
                                                                            ["target", "base_variant", "new_variant", "horizon", "origins", "n", "MAE_base", "MAE_new", "MAE_change_pct", "coverage_base", "coverage_new", "score_change_pct", "sample"]), ""]
    lines += ["## 자료 품질", "", "```json", json.dumps({k: v for k, v in q.items() if k not in ("origins",)}, ensure_ascii=False, indent=2, default=str), "```", ""]
    return "\n".join(lines)


def write_forward_outputs(outputs: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, obj in outputs.items():
        path = out_dir / name
        if isinstance(obj, pd.DataFrame):
            obj.to_csv(path, index=False, float_format="%.6f")
        elif isinstance(obj, dict):
            path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        else:
            path.write_text(str(obj), encoding="utf-8")
        written.append(path)
    return written
