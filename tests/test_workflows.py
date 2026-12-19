"""Static checks of the GitHub Actions workflows: they cannot run here, so what they promise is verified from the files."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    y = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    y["on"] = y.pop(True) if True in y else y["on"]  # YAML 1.1 reads the key `on` as a boolean
    return y


def _text(name: str) -> str:
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


def test_tests_workflow_runs_on_push_and_pull_request_without_secrets_or_write_access():
    y = _load("tests.yml")
    assert {"push", "pull_request"} <= set(y["on"])
    assert y["permissions"] == {"contents": "read"}
    assert "secrets." not in _text("tests.yml")  # an ordinary pull request must run without any secret or external API
    job = y["jobs"]["pytest"]
    assert job["timeout-minutes"] <= 45 and y["concurrency"]["cancel-in-progress"] is True
    assert any("pytest" in str(step.get("run", "")) for step in job["steps"])
    assert job["env"]["OMP_NUM_THREADS"] == "1"


def test_weekly_workflow_schedule_concurrency_timeout_and_secrets():
    y = _load("weekly_forecast.yml")
    crons = [c["cron"] for c in y["on"]["schedule"]]
    assert crons and all(c.split()[2:] == ["*", "*", d] for c, d in zip(crons, ("1", "2", "3")))  # Monday, Tuesday, Wednesday
    assert all(int(c.split()[0]) not in (0, 30) for c in crons)  # off the busiest minutes
    assert "workflow_dispatch" in y["on"] and y["on"]["workflow_dispatch"]["inputs"]["dry_run"]["default"] is True
    assert y["on"]["workflow_dispatch"]["inputs"]["publish"]["default"] is False
    assert y["concurrency"] == {"group": "weekly-forecast", "cancel-in-progress": False}  # a second run waits instead of racing the first
    job = y["jobs"]["weekly"]
    assert job["timeout-minutes"] <= 180
    env = job["env"]
    assert env["ECOS_API_KEY"] == "${{ secrets.ECOS_API_KEY }}" and "secrets.KB_WORKBOOK_URL" in env["KB_WORKBOOK_URL"]
    text = _text("weekly_forecast.yml")
    assert "echo ${{ secrets" not in text and "echo $ECOS" not in text and "echo $KB_WORKBOOK" not in text  # secrets are never echoed


def test_weekly_workflow_never_pushes_to_the_default_branch_and_publishes_only_when_enabled():
    y = _load("weekly_forecast.yml")
    text = _text("weekly_forecast.yml")
    pushes = [line.strip() for line in text.splitlines() if "git push" in line]
    assert pushes == ["git push origin HEAD:forward-log-data"]
    assert "main" not in " ".join(pushes) and "--force" not in text
    steps = {s["name"]: s for s in y["jobs"]["weekly"]["steps"] if "name" in s}
    publish = steps["Publish to the forward-log-data branch"]
    assert "PUBLISH == 'true'" in publish["if"] and "DRY_RUN != 'true'" in publish["if"]
    assert y["permissions"] == {"contents": "read"}  # write access is granted to the single job, which only pushes the data branch
    upload = steps["Upload logs and reports"]
    assert upload["if"] == "always()" and upload["with"]["retention-days"] == 90  # an artifact is a staging copy, not the long-term store


def test_weekly_workflow_calls_the_run_script_with_the_existing_logs_read_only():
    text = _text("weekly_forecast.yml")
    assert "scripts/run_weekly.py" in text and "--existing-log-dir forecast_log" in text and "--log-dir data/forward_log" in text
    assert '--dry-run' in text
