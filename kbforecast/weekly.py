"""The weekly forward-validation run: get the data, check it, log every enabled candidate once per origin, score what has matured, report.

Each step records its status, so a failure in one place is visible and does not hide the rest:
  workbook -> hub -> rates -> data checks -> plan -> fit + log (per target and candidate) -> score + report
Statuses of the whole run:
  ok                  new origin logged (or a re-run that completed what was missing)
  up_to_date          nothing newer than what is already logged: nothing was fitted or written
  not_configured      no workbook source configured: nothing was done (a configuration notice, not a failure)
  partial_failure     some candidates failed; the rest were logged and a re-run only repeats the failed ones
  failed              the data could not be obtained or parsed
A run never rewrites an existing log entry, never records the same input twice, and with `dry_run` writes nothing into any log directory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np
import pandas as pd
import requests

from .engine import fit_engine
from .forecastlog import find_logged, load_log, recover_log_dir, score_log, write_log
from .forward_candidates import CANDIDATES, plan
from .forwardreport import build_forward_outputs, write_forward_outputs
from .hashing import input_snapshot
from .hub import HubError, extend_kb_panel, fetch_hub
from .kb_panel import KBPanel, parse_kb_panel, seoul_region_keys
from .rates_update import refresh_rates
from .runmeta import git_state, sha256_bytes

MAX_KB_AGE_DAYS = 10  # KB publishes weekly; a last week older than this means the source is not being updated
FAIL_KB_AGE_DAYS = 28
MIN_ACTIVE_SHARE = 0.95
HUB_WARN_WEEKS = 12  # weeks appended from the hub after which a newer baseline workbook is advisable
HUB_REPLACE_WEEKS = 26  # ... and after which it is required: node matching, region changes and sentiment estimates drift with the length of the extension
PROSPECTIVE_WINDOW_DAYS = 28  # a record logged later than origin + 4 weeks is retrospective for its shortest horizon


@dataclass
class Step:
    name: str
    status: str = "ok"  # ok / skipped / warning / failed
    seconds: float = 0.0
    message: str = ""
    detail: dict = field(default_factory=dict)


class StepLog:
    def __init__(self) -> None:
        self.steps: list[Step] = []

    def run(self, name: str, fn: Callable[[Step], object]):
        step = Step(name)
        start = time.perf_counter()
        try:
            result = fn(step)
        except Exception as exc:  # noqa: BLE001 - recorded, then the caller decides whether the run can continue
            step.status, step.message = "failed", f"{type(exc).__name__}: {exc}"[:500]
            result = None
        step.seconds = round(time.perf_counter() - start, 2)
        self.steps.append(step)
        return result

    def failed(self, name: str | None = None) -> bool:
        return any(s.status == "failed" and (name is None or s.name == name) for s in self.steps)


# ----------------------------------------------------------------------------- workbook
def fetch_workbook(url: str, token: str | None, dest: Path, *, timeout: int = 120, retries: int = 4, max_bytes: int = 300_000_000, sleep=time.sleep) -> Path:
    """Download the baseline workbook (streamed, size-limited, retried with exponential backoff). The URL and token are never part of an error message."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    last = ""
    for attempt in range(retries):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                data = bytearray()
                for chunk in resp.iter_content(1 << 20):
                    data += chunk
                    if len(data) > max_bytes:
                        raise ValueError(f"download larger than {max_bytes} bytes")
            if bytes(data[:2]) != b"PK":
                raise ValueError("the download is not an XLSX file (no zip header)")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bytes(data))
            return dest
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}".replace(url, "<url>").replace(token or "\0", "***")[:200]
            if attempt < retries - 1:
                sleep(min(2.0 * 2**attempt, 60.0))
    raise RuntimeError(f"workbook download failed after {retries} attempts: {last}")


# ----------------------------------------------------------------------------- checks
def check_data(kb: KBPanel, today: pd.Timestamp, rates_status: dict | None = None, hub_code: str | None = None, hub_weeks: int = 0) -> list[dict]:
    """Data-quality checks as [{level: ok|warn|error, check, message}]. An error stops the run; a warning is recorded and carried into the report."""
    out: list[dict] = []

    def add(level: str, check: str, message: str) -> None:
        out.append({"level": level, "check": check, "message": message})

    last = kb.sale.index.max()
    age = (pd.Timestamp(today).normalize() - last.normalize()).days
    level = "error" if age > FAIL_KB_AGE_DAYS else "warn" if age > MAX_KB_AGE_DAYS else "ok"
    add(level, "kb_freshness", f"KB 자료 마지막 주 {last.date()} ({age}일 전)")
    add("ok" if last.weekday() == 0 else "warn", "kb_weekday", f"마지막 주가 {last.day_name()}")
    idx = kb.sale.index[-13:]
    if len(idx) > 1 and not (idx.to_series().diff().dropna() == pd.Timedelta(weeks=1)).all():
        add("error", "kb_gaps", "최근 13주에 빠졌거나 중복된 주가 있습니다")
    active = kb.sale.iloc[-9:-1].notna().all()  # regions that had a value in each of the 8 weeks before the latest one
    present = int(kb.sale.iloc[-1][active].notna().sum())
    share = present / max(int(active.sum()), 1)
    if share < MIN_ACTIVE_SHARE:
        add("error", "latest_row_coverage", f"최신 주에 값이 있는 지역이 직전 8주 활성 지역 {int(active.sum())}개의 {share:.0%}뿐입니다")
    else:
        add("ok", "latest_row_coverage", f"최신 주 값이 있는 지역 {present}개 / 직전 8주 활성 {int(active.sum())}개")
    bad = int(((kb.sale.iloc[-1] <= 0) | (kb.jeonse.iloc[-1] <= 0)).sum())
    if bad:
        add("error", "non_positive_prices", f"최신 주에 0 이하 가격이 {bad}개 있습니다")
    for key, frame in kb.sentiment.items():
        if frame.index.max() < last:
            add("warn", f"sentiment_{key}", f"심리지표 {key}가 {frame.index.max().date()}에서 끝났습니다")
    if hub_code == "match_failure":
        add("warn", "hub_match", "허브 자료가 워크북과 충분히 일치하지 않아 허브 주를 쓰지 않았습니다")
    elif hub_code == "sentiment_scope_missing":
        add("warn", "hub_sentiment", "허브에 없는 심리지표 범위를 추정할 기준이 없어 허브 주를 쓰지 않았습니다")
    if hub_weeks >= HUB_REPLACE_WEEKS:
        add("error", "hub_extension_length", f"허브로 {hub_weeks}주를 이어 붙였습니다(기준 {HUB_REPLACE_WEEKS}주 이상): 기준 워크북을 새 파일로 교체해야 합니다")
    elif hub_weeks >= HUB_WARN_WEEKS:
        add("warn", "hub_extension_length", f"허브로 {hub_weeks}주를 이어 붙였습니다(기준 {HUB_WARN_WEEKS}주 이상): 새 기준 워크북으로 교체하는 것이 좋습니다")
    if rates_status:
        for name in ("base_rate", "cd91"):
            st = rates_status[name]
            add("warn" if st["stale"] or st["problems"] else "ok", f"rate_{name}", f"{name}: {st['message']} (자료 {st['known_through']}까지, 마지막 변동 {st['last_change']}, 출처 {st['source']})")
    return out


# ----------------------------------------------------------------------------- run
def run_weekly(
    *,
    workbook: Path | None,
    log_dir: Path,
    report_dir: Path,
    existing_dirs: tuple[Path, ...] = (),
    workbook_url: str | None = None,
    workbook_token: str | None = None,
    use_hub: bool = True,
    hub_getter=None,
    ecos_key: str | None = None,
    rates_fetch=None,
    targets: tuple[str, ...] = ("sale", "jeonse"),
    candidate_names: list[str] | None = None,
    dry_run: bool = False,
    allow_stale: bool = False,
    now: datetime | None = None,
    fit_fn=fit_engine,
    workdir: Path | None = None,
    panel: KBPanel | None = None,
) -> dict:
    """Run one cycle and return the summary dict (also what `run_summary.json` holds). `panel` replaces the workbook (tests)."""
    now = now or datetime.now(timezone.utc)
    today = pd.Timestamp(now.date())
    steps = StepLog()
    summary: dict = {"started_utc": now.isoformat(timespec="seconds"), "dry_run": dry_run, "git": git_state(), "status": "ok", "logged": [], "skipped": [], "failed": []}
    log_dir, report_dir = Path(log_dir), Path(report_dir)
    check_dirs = tuple(Path(d) for d in existing_dirs)
    workdir = Path(workdir) if workdir else report_dir / "_work"

    # 1. workbook
    def get_workbook(step: Step):
        path = Path(workbook) if workbook else None
        if path is None and workbook_url:
            path = fetch_workbook(workbook_url, workbook_token, workdir / "workbook.xlsx")
            step.detail["source"] = "download"
        elif path is not None:
            step.detail["source"] = "file"
        if path is None:
            step.status, step.message = "skipped", "no workbook source configured (set KB_WORKBOOK_URL / KB_WORKBOOK_PATH)"
            return None
        data = path.read_bytes()
        step.detail.update({"sha256": sha256_bytes(data), "bytes": len(data)})
        return data

    data = steps.run("workbook", get_workbook) if panel is None else b""
    if data is None:
        summary["status"] = "failed" if steps.failed("workbook") else "not_configured"
        return _finish(summary, steps, report_dir, None)
    kb = panel if panel is not None else steps.run("parse", lambda step: parse_kb_panel(data))
    if kb is None:
        summary["status"] = "failed"
        return _finish(summary, steps, report_dir, None)
    summary["workbook_last_date"] = str(kb.sale.index.max().date())

    # 2. hub
    hub_code = None
    if use_hub:
        def get_hub(step: Step):
            nonlocal hub_code
            try:
                hub = fetch_hub(kb.hierarchy, hub_getter) if hub_getter else fetch_hub(kb.hierarchy)
            except HubError as exc:  # an outage is not "nothing new": it is reported as a warning and the workbook alone is used
                step.status, step.message = "warning", f"KB 데이터허브에 접근하지 못했습니다: {exc}"[:300]
                hub_code = "unavailable"
                return kb
            extended, report = extend_kb_panel(kb, hub)
            hub_code = report.code
            step.message = report.message
            step.detail.update({"code": report.code, "new_weeks": [str(d.date()) for d in report.new_dates], "matched": report.matched_regions, "total": report.total_regions,
                                "proxied_scopes": list(report.proxied_scopes), "hub_updated": report.hub_updated})
            if report.code in ("match_failure", "sentiment_scope_missing"):
                step.status = "warning"
            return extended

        kb = steps.run("hub", get_hub) or kb
    summary["kb_last_date"] = str(kb.sale.index.max().date())
    summary["hub_code"] = hub_code

    # 3. rates (nothing is written to the repository's data files)
    rates = steps.run("rates", lambda step: refresh_rates(ecos_key, kb.sale.index.max(), **({"fetch": rates_fetch} if rates_fetch else {})))
    rates_status = rates["status"] if rates else None
    if rates is None:
        summary["status"] = "failed"
        return _finish(summary, steps, report_dir, kb)
    if rates_status["any_stale"] or not rates_status["key_present"]:
        steps.steps[-1].status = "warning"
        steps.steps[-1].message = "; ".join(rates_status[k]["message"] for k in ("base_rate", "cd91"))
    summary["rates"] = rates_status

    # 4. data checks
    hub_weeks = len((kb.provenance or {}).get("hub_new_dates", []))
    summary["hub_weeks_appended"] = hub_weeks
    checks = steps.run("data_checks", lambda step: check_data(kb, today, rates_status, hub_code, hub_weeks)) or []
    errors = [c for c in checks if c["level"] == "error"]
    summary["checks"] = checks
    if errors and not allow_stale:
        steps.steps[-1].status = "failed"
        steps.steps[-1].message = "; ".join(e["message"] for e in errors)[:400]
        summary["status"] = "failed"
        return _finish(summary, steps, report_dir, kb)
    if any(c["level"] == "warn" for c in checks):
        steps.steps[-1].status = "warning"

    # 5. fit + log
    origin = kb.sale.index.max()
    prior = pd.concat([load_log(d) for d in (log_dir, *check_dirs) if Path(d).exists()], ignore_index=True) if any(Path(d).exists() for d in (log_dir, *check_dirs)) else pd.DataFrame(columns=["origin"])
    latest_logged = pd.to_datetime(prior["origin"]).max() if len(prior) else None
    new_data = latest_logged is None or origin > latest_logged
    summary.update({"origin": str(origin.date()), "latest_logged_origin": None if latest_logged is None else str(latest_logged.date()), "new_data": bool(new_data)})
    kind = "prospective" if now < (origin + pd.Timedelta(days=PROSPECTIVE_WINDOW_DAYS)).to_pydatetime().replace(tzinfo=timezone.utc) else "retrospective"
    summary["kind"] = kind
    to_run = plan(targets, candidate_names)
    cache: dict = {}
    for target, name, label, overrides in to_run:
        tag = f"{target}/{label}"
        rate_in = rates["rate"] if target == "sale" else None  # the Seoul rate overlay is for the sale index only (as in the app)
        cd_in = rates["cd"] if target == "sale" else None
        snap = input_snapshot(kb, rate_in, cd_in)
        existing = find_logged((log_dir, *check_dirs), str(origin.date()), target, label, snap["input_snapshot_hash"], kb.fingerprint)
        if existing:
            summary["skipped"].append({"candidate": tag, "reason": f"already logged ({existing})"})
            continue

        def fit_and_log(step: Step, target=target, label=label, overrides=overrides, rate_in=rate_in, cd_in=cd_in):
            start = time.perf_counter()
            model_kb = kb if target == "sale" else kb.swap_target()
            fit = fit_fn(model_kb, rate=rate_in, cd=cd_in, target=target, base_cache=cache, **overrides)
            path, message = write_log(
                fit, kb, log_dir, regions=None, note="weekly automated run", target=target, variant=label, rate=rate_in, cd=cd_in, logged_at=now,
                collected_at=now, kind=kind, new_data=bool(new_data), runtime_seconds=time.perf_counter() - start, dry_run=dry_run, check_dirs=check_dirs,
            )
            step.message = message
            step.detail["path"] = None if path is None else path.name
            return path

        path = steps.run(f"fit_log {tag}", fit_and_log)
        if steps.steps[-1].status == "failed":
            summary["failed"].append({"candidate": tag, "error": steps.steps[-1].message})
        elif path is None:
            summary["skipped"].append({"candidate": tag, "reason": steps.steps[-1].message})
        else:
            summary["logged"].append({"candidate": tag, "file": path.name, "dry_run": dry_run})
    if summary["failed"]:
        summary["status"] = "partial_failure"
    elif not summary["logged"] and not dry_run:
        summary["status"] = "up_to_date"
        steps.steps.append(Step("fit_log", "skipped", 0.0, "nothing new to log: every enabled candidate already has this origin and input"))

    # 6. score + report (read-only on the logs)
    def score_and_report(step: Step):
        dirs = [d for d in (log_dir, *check_dirs) if Path(d).exists()]
        problems = [p for d in dirs for p in recover_log_dir(d)]
        logs = [load_log(d) for d in dirs]
        log = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()
        if log.empty:
            step.status, step.message = "skipped", "no log entries to score yet"
            return None
        scored = score_log(log, kb)
        labels = {name: label for name, (label, *_rest) in CANDIDATES.items()}
        pairs = [(labels["off"], labels["current"]), (labels["current"], labels["jeonse-centered"])]
        outputs = build_forward_outputs(scored, kb, log_dir if Path(log_dir).exists() else None, extra={"rates": rates_status, "data_checks": checks, "hub_code": hub_code, "log_dir_problems_all": problems}, compare=pairs)
        write_forward_outputs(outputs, report_dir)
        step.detail.update({"matured_scored": outputs["forward_data_quality.json"]["matured_scored_forward"], "pending": outputs["forward_data_quality.json"]["pending_not_yet_matured"]})
        return outputs

    steps.run("score_report", score_and_report)
    if steps.failed("score_report") and summary["status"] == "ok":
        summary["status"] = "partial_failure"
    return _finish(summary, steps, report_dir, kb)


def _finish(summary: dict, steps: StepLog, report_dir: Path, kb: KBPanel | None) -> dict:
    summary["steps"] = [s.__dict__ for s in steps.steps]
    summary["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (report_dir / "run_summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return summary


def summary_markdown(s: dict) -> str:
    icon = {"ok": "✅", "up_to_date": "✅", "not_configured": "⚠️", "partial_failure": "⚠️", "failed": "❌"}.get(s["status"], "")
    lines = [f"## 주간 전향 검증 실행 {icon} `{s['status']}`", "",
             f"- 원점 {s.get('origin', '-')} (KB 마지막 주 {s.get('kb_last_date', '-')}, 이미 기록된 최신 원점 {s.get('latest_logged_origin') or '-'}) · 신규 자료: {s.get('new_data', '-')} · dry-run: {s['dry_run']}",
             f"- 새로 기록 {len(s['logged'])}건, 건너뜀 {len(s['skipped'])}건, 실패 {len(s['failed'])}건", ""]
    lines += ["| 단계 | 상태 | 시간(초) | 메시지 |", "|---|---|---|---|"]
    for st in s["steps"]:
        lines.append(f"| {st['name']} | {st['status']} | {st['seconds']} | {str(st['message']).replace('|', '/')[:160]} |")
    if s["failed"]:
        lines += ["", "### 실패", *[f"- {f['candidate']}: {f['error']}" for f in s["failed"]]]
    warns = [c for c in s.get("checks", []) if c["level"] != "ok"]
    if warns:
        lines += ["", "### 자료 점검 경고", *[f"- [{c['level']}] {c['check']}: {c['message']}" for c in warns]]
    return "\n".join(lines) + "\n"
