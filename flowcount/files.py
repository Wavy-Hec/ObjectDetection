"""Checks a file before a run writes to it."""

from __future__ import annotations

from pathlib import Path


def check_writable(path: str | Path) -> None:
    """Raise OSError if a file can't be written there. An existing file keeps its content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    path.open("ab").close()  # "a" opens a file for adding to it, so nothing is lost
    if is_new:
        path.unlink()
