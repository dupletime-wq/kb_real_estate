"""KB weekly real-estate forecasting engine (data layer, features, models, walk-forward evaluation)."""
from __future__ import annotations

import hashlib
from pathlib import Path


def code_signature(package_dir: str | Path | None = None) -> str:
    """Short hash of the package's source files: relative path, size and modification time of every `*.py` file.

    It is recorded when the package is imported (`__code_signature__`). `streamlit_app.py` recomputes it from the files on disk before
    it imports anything from the package, and a difference means the running process still holds modules from before a code update.
    """
    root = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    parts = []
    for path in sorted(root.rglob("*.py")):
        info = path.stat()
        parts.append(f"{path.relative_to(root).as_posix()}:{info.st_size}:{info.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


__code_signature__ = code_signature()
