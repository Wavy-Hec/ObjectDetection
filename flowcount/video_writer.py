"""Saves video that plays back at the speed it happened."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoWriter:
    """An .mp4 (or .avi) writer that goes by each frame's timestamp.

    A live camera delivers frames unevenly, and slow computers skip some.
    Written one after the other they would play too fast, so this repeats or
    skips frames to keep every moment at its own time.
    """

    # After a longer silence than this (a camera outage), carry on from there
    # instead of filling the gap with thousands of copies of one frame. The same if
    # the computer's clock is set back.
    LONGEST_GAP_S = 5.0

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        # MPEG-4 can't store a rate like 119.947. Above 65, two decimals are what fits.
        self.fps = fps = round(fps, 2) if fps > 65 else fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
        fourcc = cv2.VideoWriter.fourcc(*codec)
        self._out = cv2.VideoWriter(str(self.path), fourcc, fps, size)
        if not self._out.isOpened():
            raise OSError(f"cannot write video to {path} (use a name ending in .mp4 or .avi)")
        self.frames_written = 0
        self._start: float | None = None  # timestamp of the first frame
        self._last = 0.0

    def write(self, frame: np.ndarray, timestamp: float) -> None:
        if self._start is None:
            self._start = self._last = timestamp
        if not 0 <= timestamp - self._last <= self.LONGEST_GAP_S:
            self._start += timestamp - self._last - 1 / self.fps
        self._last = timestamp
        due = round((timestamp - self._start) * self.fps) + 1
        for _ in range(due - self.frames_written):
            self._out.write(frame)
            self.frames_written += 1

    @property
    def seconds(self) -> float:
        return self.frames_written / self.fps

    def close(self) -> None:
        self._out.release()
        # OpenCV doesn't report a full disk. The file then can't be opened, or ends too early.
        saved = cv2.VideoCapture(str(self.path)).get(cv2.CAP_PROP_FRAME_COUNT)
        if self.frames_written and saved < self.frames_written:
            raise OSError(f"{self.path} could not be saved completely. Is the disk full?")
