"""Path resolution and safety helpers."""

from __future__ import annotations

from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and missing parents) if it does not exist and return it."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def is_within_directory(candidate: str | Path, directory: str | Path) -> bool:
    """Return True if ``candidate`` resolves inside ``directory`` (prevents path traversal)."""
    base = Path(directory).resolve()
    target = Path(candidate).resolve()
    try:
        target.relative_to(base)
        return True
    except ValueError:
        return False


def find_repo_root(start: str | Path | None = None) -> Path:
    """Locate the SteelVision-HX repository root by searching upward for ``pyproject.toml``."""
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    return current


def dataset_subdir(root: str | Path, dataset_id: str, version: str | None = None) -> Path:
    """Build a canonical dataset subdirectory ``<root>/<dataset_id>[/<version>]``."""
    path = Path(root) / dataset_id
    if version:
        path = path / version
    return path
