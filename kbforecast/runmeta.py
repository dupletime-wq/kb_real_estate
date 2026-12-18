"""Reproducibility metadata for every experiment run (validation scripts, research backtests, forward-log runs).

Each run directory gets a `run_metadata.json` with the git commit and dirty state, Python and package versions, the workbook and any
external data files (SHA-256, retrieval date), the model settings, the walk-forward schedule, sample counts, run time and random seeds.
`prepare_output_dir` refuses to write into a directory that already holds results, so an earlier validation run is never overwritten.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "requests", "streamlit", "plotly", "pytest")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(repo: Path | None = None) -> dict[str, Any]:
    """{"commit": sha or "unknown", "dirty": bool or None, "branch": name or None}. Untracked files do not make a tree dirty."""
    repo = repo or REPO_ROOT

    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=10, check=True).stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        }
    except Exception:  # not a git checkout (e.g. a packaged deployment)
        return {"commit": "unknown", "dirty": None, "branch": None}


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def describe_file(path: Path | str, retrieved_at: str | None = None, note: str = "") -> dict[str, Any]:
    """SHA-256 and size of an input file; `retrieved_at` is the collection date for downloaded data (None for repository files)."""
    p = Path(path)
    return {
        "path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size, "retrieved_at": retrieved_at,
        "modified_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"), "note": note,
    }


class RunTimer:
    """`with RunTimer() as t: ...` then `t.seconds`; `lap(name)` records named stages."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        self._start = self._last = 0.0
        self.seconds = 0.0

    def __enter__(self) -> "RunTimer":
        self._start = self._last = time.perf_counter()
        return self

    def lap(self, name: str) -> float:
        now = time.perf_counter()
        self.stages[name] = self.stages.get(name, 0.0) + (now - self._last)
        self._last = now
        return self.stages[name]

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self._start


def collect_metadata(
    *,
    script: str,
    workbook_sha256: str | None = None,
    external_files: dict[str, dict[str, Any]] | None = None,
    model_settings: dict[str, Any] | None = None,
    feature_columns: list[str] | None = None,
    first_origin: str | None = None,
    refit_every: int | None = None,
    eval_step: int | None = None,
    sample_counts: dict[str, Any] | None = None,
    timer: RunTimer | None = None,
    seeds: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "script": script,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "workbook_sha256": workbook_sha256,
        "external_files": external_files or {},
        "model_settings": model_settings or {},
        "feature_columns": feature_columns or [],
        "first_origin": first_origin,
        "refit_every_weeks": refit_every,
        "eval_step_weeks": eval_step,
        "sample_counts": sample_counts or {},
        "runtime_seconds": None if timer is None else round(timer.seconds, 1),
        "runtime_stages_seconds": {} if timer is None else {k: round(v, 1) for k, v in timer.stages.items()},
        "random_seeds": seeds if seeds is not None else {"hgb_model": 0, "numpy": None},
    }
    if extra:
        meta.update(extra)
    return meta


def write_metadata(out_dir: Path, meta: dict[str, Any], name: str = "run_metadata.json") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def prepare_output_dir(path: Path, allow_existing: bool = False) -> Path:
    """Create `path`; refuse to reuse a directory that already holds files unless `allow_existing` (earlier results are never overwritten)."""
    path = Path(path)
    if path.exists() and any(path.iterdir()) and not allow_existing:
        raise FileExistsError(f"{path} already contains results; choose another --output-dir, or pass --allow-existing to reuse it (files with the same name are then overwritten).")
    path.mkdir(parents=True, exist_ok=True)
    return path
