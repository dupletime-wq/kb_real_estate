"""Data preparation for the dashboard's forward-validation, data-status and research views (no Streamlit here, so it can be tested).

None of these functions fits a model: they read the forecast logs (`forecastlog`), score them against the prices in the loaded panel and
describe the state of the inputs. Opening these views never starts an engine fit.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import ENGINE_VERSION
from .forecastlog import load_log, official, score_log
from .forward_candidates import CANDIDATES, enabled_candidates
from .forwardreport import MIN_ORIGINS_FOR_INFERENCE
from .intervals import interval_score
from .kb_panel import KBPanel, seoul_region_keys

DEFAULT_LOG_DIRS = ("forecast_log", "forward_log")
DEFAULT_REPORT_DIR = "forward_reports/latest"
DEFAULT_KHAI_CSV = "data/external/khai_regional_qy.csv"
TARGET_LABELS = {"sale": "매매지수", "jeonse": "전세지수"}
HORIZONS = (4, 8, 13, 26, 52, 78, 104)


def default_log_dirs(root: Path | None = None) -> list[Path]:
    """Log directories to read: `FORWARD_LOG_DIRS` (separated by the OS path separator) or the repository defaults that exist."""
    root = Path(root) if root else Path(".")
    env = os.environ.get("FORWARD_LOG_DIRS")
    names = env.split(os.pathsep) if env else list(DEFAULT_LOG_DIRS)
    return [root / n if not Path(n).is_absolute() else Path(n) for n in names if (root / n if not Path(n).is_absolute() else Path(n)).is_dir()]


def log_signature(dirs: list[Path]) -> tuple:
    """Changes whenever a log file is added or modified (the cache key of the scored view)."""
    sig = []
    for d in dirs:
        for p in sorted(Path(d).glob("*")):
            if p.is_file():
                st = p.stat()
                sig.append((str(p), st.st_mtime_ns, st.st_size))
    return tuple(sig)


def load_scored(dirs: list[Path], kb: KBPanel) -> pd.DataFrame:
    """All complete log entries scored against the panel's observed prices."""
    frames = [load_log(d) for d in dirs]
    log = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(not f.empty for f in frames) else pd.DataFrame()
    return score_log(log, kb) if not log.empty else log


def overview(scored: pd.DataFrame) -> dict:
    """Counts of what has matured, what is pending and what could not be scored; the next maturity date."""
    if scored.empty:
        return {"origins": 0, "forecasts": 0, "matured": 0, "pending": 0, "excluded": 0, "next_maturity": None, "origins_matured": 0, "sufficient": False}
    done = official(scored)
    pending = scored[scored["invalid_reason"] == "immature"]
    return {
        "origins": int(scored["origin"].nunique()), "forecasts": int(len(scored)), "matured": int(len(done)), "pending": int(len(pending)),
        "excluded": int(len(scored) - len(done) - len(pending)), "next_maturity": None if pending.empty else pending["target_date"].min(),
        "origins_matured": int(done["origin"].nunique()) if len(done) else 0, "sufficient": bool(len(done) and done["origin"].nunique() >= MIN_ORIGINS_FOR_INFERENCE),
    }


def options(scored: pd.DataFrame) -> dict[str, dict]:
    """{target: {"regions": [...], "horizons": [...], "variants": [...]}} that exist in the log."""
    out: dict[str, dict] = {}
    if scored.empty:
        return out
    for target in sorted(scored["target"].unique(), key=lambda t: (list(TARGET_LABELS).index(t) if t in TARGET_LABELS else len(TARGET_LABELS), t)):  # sale first
        g = scored[scored["target"] == target]
        out[target] = {"regions": sorted(g["region"].unique()), "horizons": sorted(int(h) for h in g["horizon"].unique()), "variants": sorted(g["variant"].unique())}
    return out


def default_horizon(scored: pd.DataFrame, target: str, preferred: int = 13) -> int:
    """The horizon to show first: `preferred` if some of its forecasts have matured, else the shortest horizon that has, else the shortest logged one."""
    g = scored[scored["target"] == target]
    done = sorted(int(h) for h in official(g)["horizon"].unique()) if len(g) else []
    if preferred in done:
        return preferred
    return done[0] if done else int(g["horizon"].min())


def _slice(scored: pd.DataFrame, target: str, horizon: int, region: str | None, variants: list[str] | None, seoul: set[str] | None = None, scope: str = "region") -> pd.DataFrame:
    g = scored[(scored["target"] == target) & (scored["horizon"] == horizon)]
    if variants:
        g = g[g["variant"].isin(variants)]
    if scope == "seoul" and seoul is not None:
        g = g[g["region"].isin(seoul)]
    elif scope == "region" and region is not None:
        g = g[g["region"] == region]
    return g


def cumulative_mae(scored: pd.DataFrame, target: str, horizon: int, region: str | None = None, variants: list[str] | None = None, seoul: set[str] | None = None, scope: str = "region") -> pd.DataFrame:
    """Per variant and origin (by target date): the origin's mean absolute error (pp) over the selected regions and the running mean over the matured origins so far."""
    g = official(_slice(scored, target, horizon, region, variants, seoul, scope))
    if g.empty:
        return pd.DataFrame(columns=["variant", "target_date", "origin", "mae_pp", "cumulative_mae_pp", "origins"])
    per = (g.assign(err=(g["pred"] - g["y"]).abs() * 100).groupby(["variant", "origin", "target_date"], as_index=False)["err"].mean().rename(columns={"err": "mae_pp"}).sort_values(["variant", "target_date"]))
    per["cumulative_mae_pp"] = per.groupby("variant")["mae_pp"].expanding().mean().reset_index(level=0, drop=True)
    per["origins"] = per.groupby("variant").cumcount() + 1
    return per


def prediction_vs_actual(scored: pd.DataFrame, target: str, horizon: int, region: str, variants: list[str] | None = None) -> pd.DataFrame:
    """One row per variant and origin: the forecast (and its interval) next to the realised return where it has matured."""
    g = _slice(scored, target, horizon, region, variants)
    out = g[["variant", "origin", "target_date", "pred", "lo", "hi", "y", "invalid_reason"]].copy()
    out["matured"] = out["y"].notna()
    for c in ("pred", "lo", "hi", "y"):
        out[c + "_pct"] = (np.exp(out[c]) - 1) * 100
    return out.sort_values(["variant", "origin"]).reset_index(drop=True)


def summary_by_variant(scored: pd.DataFrame, target: str, horizon: int, region: str | None = None, seoul: set[str] | None = None, scope: str = "region") -> pd.DataFrame:
    """MAE, bias, direction, interval coverage / width / score by variant over matured forward rows, with the improvement over the no-change forecast."""
    g = official(_slice(scored, target, horizon, region, None, seoul, scope))
    rows = []
    for variant, v in g.groupby("variant"):
        err = (v["pred"] - v["y"])
        rows.append({
            "variant": variant, "origins": int(v["origin"].nunique()), "n": int(len(v)), "MAE_pp": float(err.abs().mean() * 100), "bias_pp": float(err.mean() * 100),
            "no_change_MAE_pp": float(v["y"].abs().mean() * 100), "direction_hit": float((np.sign(v["pred"]) == np.sign(v["y"])).mean()),
            "interval_coverage": float(((v["y"] >= v["lo"]) & (v["y"] <= v["hi"])).mean()), "interval_width_pp": float((v["hi"] - v["lo"]).mean() * 100),
            "winkler90_pp": float(interval_score(v["y"], v["lo"], v["hi"]).mean() * 100),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["improve_vs_no_change_pct"] = (1 - out["MAE_pp"] / out["no_change_MAE_pp"]) * 100
        out["sample"] = np.where(out["origins"] >= MIN_ORIGINS_FOR_INFERENCE, "충분", f"표본 부족(원점 {MIN_ORIGINS_FOR_INFERENCE}개 미만)")
    return out


def automation_status(report_dir: Path | str = DEFAULT_REPORT_DIR) -> dict | None:
    path = Path(report_dir) / "run_summary.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "unreadable", "path": str(path)}


def khai_series(csv_path: Path | str = DEFAULT_KHAI_CSV) -> pd.DataFrame | None:
    """The K-HAI long frame (region, observation_date, value, available_at, ...) if the research data file exists."""
    p = Path(csv_path)
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=["observation_date", "available_at", "published_at"])


def data_status(kb: KBPanel, rate=None, cd=None, hub_report=None, hub_problem: str | None = None, khai_csv: Path | str = DEFAULT_KHAI_CSV,
                report_dir: Path | str = DEFAULT_REPORT_DIR, today: pd.Timestamp | None = None) -> list[dict]:
    """Rows [{item, value, state ok|warn|missing|info, note}] describing every input the dashboard and the forecasts depend on."""
    from .weekly import MAX_KB_AGE_DAYS, check_data

    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    prov = kb.provenance or {}
    last = kb.sale.index.max()
    rows: list[dict] = []

    def add(item: str, value: str, state: str = "ok", note: str = "") -> None:
        rows.append({"item": item, "value": value, "state": state, "note": note})

    add("KB 워크북 최신일", str(prov.get("workbook_last_date", last.date())), "ok")
    if prov.get("hub_applied"):
        weeks = prov.get("hub_new_dates", [])
        add("KB 데이터허브 최신일", str(last.date()), "ok", f"워크북 이후 {len(weeks)}주 추가(허브 업데이트일 {prov.get('hub_updated', '-')})")
    else:
        add("KB 데이터허브 최신일", "미적용", "warn" if hub_problem else "info", hub_problem or (hub_report.message if hub_report is not None else "허브 보강을 사용하지 않았거나 새 주가 없습니다"))
    add("예측 기준일(마지막 주)", str(last.date()), "ok" if (today - last).days <= MAX_KB_AGE_DAYS else "warn", f"{(today - last).days}일 전")
    for name, series in (("기준금리", rate), ("CD91", cd)):
        if series is None:
            add(f"{name} 최신일", "사용 안 함", "info", "서울 금리 보정은 매매지수에만 적용됩니다")
            continue
        lag = (last.normalize() - pd.Timestamp(series.known_through).normalize()).days
        add(f"{name} 최신일", str(pd.Timestamp(series.known_through).date()), "warn" if lag > 10 else "ok",
            (f"KB 자료보다 {lag}일 오래됨: '변동 없음'이 아니라 '수집되지 않음'입니다. " if lag > 10 else "") + f"출처: {series.source}")
    khai = khai_series(khai_csv)
    if khai is None:
        add("K-HAI 최신 관측분기", "데이터 없음", "missing", "연구용 자료(`scripts/fetch_external.py khai`)가 없습니다. 운영 모델은 K-HAI를 쓰지 않습니다")
    else:
        q = khai.sort_values("observation_date").iloc[-1]
        basis = "실제 발표일" if pd.notna(q.get("published_at")) else "가정(분기 종료+120일)"
        add("K-HAI 최신 관측분기", str(q["observation_period"]), "info", "연구용(운영 모델에 미사용)")
        add("K-HAI 가용일", f"{pd.Timestamp(q['available_at']).date()} ({basis})", "info", "실제 발표일은 보도로 확인된 분기만 알려져 있고 나머지는 가정입니다")
    checks = check_data(kb, today, None, None)
    problems = [c for c in checks if c["level"] != "ok"]
    add("자료 점검", "이상 없음" if not problems else f"경고·오류 {len(problems)}건", "ok" if not problems else "warn", "; ".join(c["message"] for c in problems)[:300])
    proxied = prov.get("proxied_scopes", [])
    add("대리 추정 심리지표 범위", ", ".join(proxied) if proxied else "없음", "warn" if proxied else "ok", "허브에 없는 범위의 새 주를 서울·전국 변화폭으로 추정했습니다" if proxied else "")
    active = kb.sale.iloc[-9:-1].notna().all()
    add("관측 가능한 지역 수", f"{int(kb.sale.iloc[-1][active].notna().sum())} / {int(active.sum())}", "ok", "최신 주에 값이 있는 지역 / 직전 8주 활성 지역")
    add("모델 버전", ENGINE_VERSION, "info", "전향 검증 후보: " + ", ".join(CANDIDATES[n][0] for n in enabled_candidates()))
    summary = automation_status(report_dir)
    if summary is None:
        add("마지막 자동화 실행", "기록 없음", "missing", "`scripts/run_weekly.py` 또는 weekly_forecast 워크플로 실행 결과(run_summary.json)가 없습니다")
    else:
        ok = summary.get("status") in ("ok", "up_to_date")
        add("마지막 자동화 실행", f"{summary.get('status')} ({str(summary.get('finished_utc', ''))[:19]})", "ok" if ok else "warn",
            f"원점 {summary.get('origin', '-')}, 신규 자료 {summary.get('new_data', '-')}, 새로 기록 {len(summary.get('logged', []))}건, 실패 {len(summary.get('failed', []))}건")
    return rows


def regions_for(kb: KBPanel, scored: pd.DataFrame, target: str) -> list[str]:
    have = set(scored[scored["target"] == target]["region"]) if not scored.empty else set()
    ordered = [k for k in kb.hierarchy.index if k in have]
    return ordered + sorted(have - set(ordered))


def seoul_keys(kb: KBPanel) -> set[str]:
    return seoul_region_keys(kb.hierarchy) & set(kb.sale.columns)
