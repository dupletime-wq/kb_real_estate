"""data_manifest.json: what external data the repository holds, where it came from, under which terms, and its hashes."""
from __future__ import annotations

import json
from pathlib import Path

from ..runmeta import sha256_file


def load_manifest(path: Path) -> dict:
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": 1, "note": "External data used by research code. Raw files are committed only where the source terms allow redistribution.", "datasets": {}}


def update_manifest(path: Path, dataset_id: str, entry: dict, data_file: Path | None = None) -> dict:
    """Record a dataset. The file path is stored relative to the manifest's directory so the manifest does not depend on where the repository lives."""
    manifest = load_manifest(path)
    if data_file is not None:
        data_file = Path(data_file).resolve()
        try:
            shown = str(data_file.relative_to(Path(path).resolve().parent))
        except ValueError:
            shown = str(data_file)
        entry = {**entry, "file": shown, "file_sha256": sha256_file(data_file), "file_bytes": data_file.stat().st_size}
    manifest["datasets"][dataset_id] = entry
    Path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def verify_manifest(path: Path, root: Path) -> list[str]:
    """Problems: a listed file that is missing or whose SHA-256 no longer matches the manifest."""
    problems = []
    for dataset_id, entry in load_manifest(path)["datasets"].items():
        file = entry.get("file")
        if not file:
            continue
        full = Path(root) / file
        if not full.exists():
            problems.append(f"{dataset_id}: {file} is missing")
        elif sha256_file(full) != entry.get("file_sha256"):
            problems.append(f"{dataset_id}: {file} does not match its recorded SHA-256")
    return problems
