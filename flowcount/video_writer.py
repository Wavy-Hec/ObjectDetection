"""Saves video that plays at its original speed."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoWriter:
    """Writes .mp4 or .avi files by the timestamp of each frame.

    A camera delivers frames at an uneven rate, and a slow computer skips some. This repeats
    or leaves out frames, so that each one is shown at the right time.
    """

    # A gap longer than this many seconds, such as a camera outage, is left out of the video.
    # So is a jump back, when the computer's clock was changed.
    LONGEST_GAP_S = 5.0

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        # MPEG-4 can't store a rate like 119.947. Above 65, it has room for two decimals.
        self.fps = round(fps, 2) if fps > 65 else fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
        fourcc = cv2.VideoWriter.fourcc(*codec)
        self._out = cv2.VideoWriter(str(self.path), fourcc, self.fps, size)
        if not self._out.isOpened():
            raise OSError(f"cannot write video to {path} (use a name ending in .mp4 or .avi)")
        self.frames_written = 0
        self._start: float | None = None  # timestamp of the first frame
        self._last = 0.0

    def write(self, frame: np.ndarray, timestamp: float) -> None:
        if self._start is None:
            self._start = self._last = timestamp
        # After a gap, go on one frame after the last one.
        if not 0 <= timestamp - self._last <= self.LONGEST_GAP_S:
            self._start += timestamp - self._last - 1 / self.fps
        self._last = timestamp
        frames_until_now = round((timestamp - self._start) * self.fps) + 1
        for _ in range(frames_until_now - self.frames_written):
            self._out.write(frame)
            self.frames_written += 1

    @property
    def seconds(self) -> float:
        """The length of the video so far."""
        return self.frames_written / self.fps

    def close(self) -> None:
        self._out.release()
        # OpenCV doesn't report a full disk, so check that all frames are in the file.
        saved = cv2.VideoCapture(str(self.path)).get(cv2.CAP_PROP_FRAME_COUNT)
        if self.frames_written and saved < self.frames_written:
            raise OSError(f"{self.path} could not be saved completely. Is the disk full?")
