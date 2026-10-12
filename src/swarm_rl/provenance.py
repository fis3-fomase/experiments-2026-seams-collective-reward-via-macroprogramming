"""What produced a run: the code revision and the library versions, written next to its results."""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

TRACKED_PACKAGES: tuple[str, ...] = (
    "phyelds",
    "mesa",
    "numpy",
    "torch",
    "torchrl",
    "tensordict",
    "pydantic",
)
"""The libraries whose version can change a result."""

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def collect(seed: int) -> dict[str, Any]:
    """Provenance record for one run. Never raises: missing information is recorded as ``None``."""
    return {
        "seed": seed,
        "git": _git_state(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in TRACKED_PACKAGES},
    }


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _git_state() -> dict[str, Any]:
    """Current commit and whether the working tree had uncommitted changes."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()
