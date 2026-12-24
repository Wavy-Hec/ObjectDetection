"""Heatmap: where vehicles spend their time.

Every vehicle adds a soft spot at its position in every frame, so busy lanes and
parked cars become the brightest places.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..files import save_picture
from .base import Analyzer, Event, FrameContext


class HeatmapAccumulator(Analyzer):
    # Add the spots up on a grid with this many columns, and stretch it over the frame when
    # drawing. So a 4K video costs the same as a small one.
    GRID_WIDTH = 320

    # Brightness of the gray frame behind the colors. 1 would leave it as it is.
    BACKGROUND_BRIGHTNESS = 0.6

    # Places with at least this heat (the hottest has 1) get the full color. Below it, more
    # and more of the background shows through.
    FULL_COLOR_HEAT = 0.625

    def __init__(self, radius: float = 0.03, strength: float = 0.75):
        """
        Args:
            radius: Size of one vehicle's spot, as a fraction of the frame width.
            strength: How strongly the hottest places cover the frame (0 to 1).
        """
        self.strength = strength
        reach = max(1, round(radius * self.GRID_WIDTH))
        distance = np.arange(-reach, reach + 1) / (reach / 2)
        profile = np.exp(-(distance**2) / 2)  # a bell curve with 1.0 in the middle
        self._spot = np.outer(profile, profile).astype(np.float32)
        self.accumulator: np.ndarray | None = None
        self._background: np.ndarray | None = None

    def update(self, ctx: FrameContext) -> list[Event]:
        if ctx.frame is None:
            return []
        self._background = ctx.frame
        height, width = ctx.frame.shape[:2]
        shape = (max(1, round(height * self.GRID_WIDTH / width)), self.GRID_WIDTH)
        if self.accumulator is None or self.accumulator.shape != shape:
            self.accumulator = np.zeros(shape, dtype=np.float32)
        for track in ctx.tracks:
            x, y = track.get_center()
            self._add_spot(int(x * shape[1] / width), int(y * shape[0] / height))
        return []

    def _add_spot(self, x: int, y: int) -> None:
        """Add one spot centered on grid cell (x, y), cut off at the grid's edges."""
        assert self.accumulator is not None
        reach = self._spot.shape[0] // 2
        rows, cols = self.accumulator.shape
        top, left = max(0, y - reach), max(0, x - reach)
        bottom, right = min(rows, y + reach + 1), min(cols, x + reach + 1)
        if top < bottom and left < right:
            self.accumulator[top:bottom, left:right] += self._spot[
                top - y + reach : bottom - y + reach, left - x + reach : right - x + reach
            ]

    def overlay(self, frame: np.ndarray) -> np.ndarray:
        """A darkened gray copy of ``frame`` with the heatmap on top."""
        gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        canvas = cv2.convertScaleAbs(gray, alpha=self.BACKGROUND_BRIGHTNESS)
        if self.accumulator is None or self.accumulator.max() <= 0:
            return canvas
        # Without the square root, one parked car makes every moving lane look empty.
        heat = np.sqrt(self.accumulator / self.accumulator.max())
        size = (frame.shape[1], frame.shape[0])
        heat = np.clip(cv2.resize(heat, size, interpolation=cv2.INTER_CUBIC), 0, 1)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        weight = np.minimum(heat / self.FULL_COLOR_HEAT, 1.0) * self.strength
        return cv2.blendLinear(color, canvas, weight, 1 - weight)

    def render(self) -> np.ndarray | None:
        """The heatmap over the latest frame, or None before any vehicle was seen."""
        if self._background is None or self.accumulator is None or self.accumulator.max() <= 0:
            return None
        return self.overlay(self._background)

    def save(self, path: str | Path) -> bool:
        """Write the picture to ``path``. False if no vehicle was ever seen."""
        return save_picture(path, self.render())
