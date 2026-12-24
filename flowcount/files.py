"""Writing files: checks before a run starts, and saving pictures."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def check_writable(path: str | Path) -> None:
    """Raise OSError if a file can't be written there. An existing file keeps its content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    path.open("ab").close()  # "a" opens a file for adding to it, so nothing is lost
    if is_new:
        path.unlink()


def check_picture_name(path: str | Path) -> None:
    if not str(path).lower().endswith((".jpg", ".jpeg", ".png")):
        raise ValueError(f"cannot write a picture to {path} (use a name ending in .jpg or .png)")


def save_picture(path: str | Path, picture: np.ndarray | None) -> bool:
    """Write a picture, creating its folder. False if there is no picture to write."""
    if picture is None:
        return False
    check_picture_name(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), picture):
        raise OSError(f"cannot write a picture to {path}")
    return True
