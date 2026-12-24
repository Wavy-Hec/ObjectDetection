"""A strip that shows everything that crossed a line, for checking a count by eye.

Each frame adds one thin column: the pixels under the line at that moment. Time
runs from left to right, so whatever drives across leaves its picture, whether
or not YOLO noticed it. A yellow tick marks every vehicle that was counted.
A vehicle without a tick was missed; a tick without a vehicle is a false count.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..visualization import YELLOW, Canvas
from .base import Analyzer, Event, FrameContext, save_picture
from .line_counter import LineCrossingCounter


class LineStrip(Analyzer):
    WIDTH = 1800  # of the picture; longer videos continue on the next row
    MIN_WIDTH = 400  # enough for the label
    HEIGHT = 170  # of one row: the line itself, from one end to the other
    MARGIN = 30  # above each row, for the ticks and the time
    STRETCH = 4  # pixels per frame, or vehicles look squeezed
    MAX_ROWS = 60  # a quarter of an hour at 30 fps; after that the strip is full

    def __init__(self, line: LineCrossingCounter, rows: int = MAX_ROWS):
        """
        Args:
            line: The counting line to watch. Update it before this.
            rows: How long the strip may get. Later frames are left out.
        """
        self.line = line
        self.frames_per_row = self.WIDTH // self.STRETCH
        self.room = rows * self.frames_per_row
        self.columns: list[np.ndarray] = []
        self.times: list[float] = []
        self.counted_at: list[int] = []  # frame numbers, counted from 0
        self._counted = 0

    @property
    def is_full(self) -> bool:
        return len(self.columns) >= self.room

    @property
    def seconds(self) -> float:
        """How much of the video it covers."""
        return self.times[-1] - self.times[0] if self.times else 0.0

    def update(self, ctx: FrameContext) -> list[Event]:
        if ctx.frame is None or self.is_full:
            return []
        (x1, y1), (x2, y2) = self.line.p1, self.line.p2
        if (x1, y1) > (x2, y2):  # always the same way round, whichever side is "in"
            x1, y1, x2, y2 = x2, y2, x1, y1
        xs = np.linspace(x1, x2, self.HEIGHT, dtype=np.float32)[:, None]
        ys = np.linspace(y1, y2, self.HEIGHT, dtype=np.float32)[:, None]
        counted = self.line.total_in + self.line.total_out
        self.counted_at += [len(self.columns)] * (counted - self._counted)
        self._counted = counted
        self.columns.append(cv2.remap(ctx.frame, xs, ys, cv2.INTER_LINEAR))
        self.times.append(ctx.timestamp)
        return []

    def render(self) -> np.ndarray | None:
        """The strip as one picture, or None if there were no frames."""
        if not self.columns:
            return None
        strip = np.concatenate(self.columns, axis=1)
        per_row = self.frames_per_row
        full_width = max(self.MIN_WIDTH, min(per_row, strip.shape[1]) * self.STRETCH)
        rows = []
        for start in range(0, strip.shape[1], per_row):
            piece = strip[:, start : start + per_row]
            row = np.full((self.MARGIN + self.HEIGHT, full_width, 3), 40, dtype=np.uint8)
            width = piece.shape[1] * self.STRETCH
            row[self.MARGIN :, :width] = cv2.resize(piece, (width, self.HEIGHT))
            for frame in self.counted_at:
                x = (frame - start) * self.STRETCH
                if 0 <= x < width:
                    cv2.line(row, (x, 4), (x, self.MARGIN + 6), YELLOW, 4)
            seconds = self.times[start] - self.times[0]
            text = f"{self.line.name}   {int(seconds // 60)}:{seconds % 60:04.1f}"
            Canvas(row).label(text, [(0, self.MARGIN + self.HEIGHT)], size=24)
            rows.append(row)
        return np.concatenate(rows)

    def save(self, path: str | Path) -> bool:
        """Write the picture to ``path``. False if there is nothing to show."""
        return save_picture(path, self.render())
