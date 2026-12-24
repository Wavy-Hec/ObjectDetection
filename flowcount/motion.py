"""Predicts where a box will be in the next frame: a Kalman filter without matrices.

A box is four numbers: center x, center y, width, height. The filter treats each
as a value changing at a steady rate, on its own, so everything here is plain
arithmetic on arrays of four.

For each number it keeps a best guess (``value`` and ``rate``) and how unsure it
is about that guess. Time passing makes it less sure. A detection makes it surer
and pulls the guess toward what was seen: a lot if it was unsure, a little if
it was sure. That share is the "gain".
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# All as a fraction of the box's own size, so near and far vehicles, and small
# and large videos, are treated alike.
DETECTION_ERROR = 0.03  # how far off a detected box typically is
SPEED_CHANGE = 0.02  # how much a vehicle's speed typically changes in one frame
UNKNOWN_SPEED = 0.5  # how fast something seen only once might be moving, per frame


class BoxMotion:
    """The smoothed position and speed of one box."""

    def __init__(self, bbox: Sequence[float]):
        self.value = _to_center(bbox)
        self.rate = np.zeros(4)  # change per frame
        size = self._size()
        self.value_var = (DETECTION_ERROR * size) ** 2  # how far off value may be (a variance)
        self.rate_var = (UNKNOWN_SPEED * size) ** 2  # and rate
        self.shared_var = np.zeros(4)  # how errors in value and rate go together

    def _size(self) -> np.ndarray:
        """What each number is compared with: width for x and width, height for y and height."""
        width, height = np.maximum(self.value[2:], 1.0)
        return np.array([width, height, width, height])

    def predict(self) -> None:
        """One frame passes: move on at the current rate, and become less sure."""
        self.value = self.value + self.rate
        self.value[2:] = np.maximum(self.value[2:], 1.0)  # a box can't shrink to nothing
        self.value_var = self.value_var + 2 * self.shared_var + self.rate_var
        self.shared_var = self.shared_var + self.rate_var
        self.rate_var = self.rate_var + (SPEED_CHANGE * self._size()) ** 2

    def correct(self, bbox: Sequence[float]) -> None:
        """A detection arrives: move the guess toward it, and become surer."""
        surprise = _to_center(bbox) - self.value
        total_var = self.value_var + (DETECTION_ERROR * self._size()) ** 2
        value_gain = self.value_var / total_var
        rate_gain = self.shared_var / total_var
        self.value = self.value + value_gain * surprise
        self.rate = self.rate + rate_gain * surprise
        self.rate_var = self.rate_var - rate_gain * self.shared_var
        self.shared_var = (1 - value_gain) * self.shared_var
        self.value_var = (1 - value_gain) * self.value_var

    @property
    def bbox(self) -> list[float]:
        """The current guess as [x1, y1, x2, y2]."""
        x, y, w, h = self.value.tolist()
        return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]

    @property
    def velocity(self) -> tuple[float, float]:
        """Movement of the center in pixels per frame."""
        return float(self.rate[0]), float(self.rate[1])


def _to_center(bbox: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)
