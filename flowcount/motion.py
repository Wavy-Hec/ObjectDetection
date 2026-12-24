"""Predicts where a box will be in the next frame, with a Kalman filter.

A box is four numbers: center x, center y, width and height. Each of them is filtered on its
own, as a value that changes at a steady rate. (SORT filters area and shape instead of width
and height.)

For each number the filter keeps an estimate and how uncertain it is. Time passing makes it
less certain. A detection makes it more certain and pulls the estimate toward what was
detected: a lot if it was uncertain, a little if not. That share is the gain.

In the textbook's terms, the state is (value, rate), and its 2x2 covariance matrix is
[[value_var, covariance], [covariance, rate_var]]. predict() is P = F P F' + Q with
F = [[1, 1], [0, 1]], and correct() is the update with H = [1, 0], both written out. Q only
has a speed term (SPEED_CHANGE squared), and R is DETECTION_ERROR squared.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# All as a fraction of the box's own size, so that near and far vehicles, and small and large
# videos, are treated the same. The first one was measured on labeled traffic, the others were
# chosen by hand. docs/benchmarks.md shows what happens with half or twice their values.
DETECTION_ERROR = 0.03  # how far off a detected box usually is
SPEED_CHANGE = 0.02  # how much a speed usually changes in one frame
UNKNOWN_SPEED = 0.5  # how fast something may be that was detected only once, per frame


class BoxMotion:
    """The estimated position, size and speed of one box."""

    def __init__(self, bbox: Sequence[float]):
        self.value = _to_center(bbox)
        self.rate = np.zeros(4)  # change per frame
        size = self._size()
        self.value_var = (DETECTION_ERROR * size) ** 2
        self.rate_var = (UNKNOWN_SPEED * size) ** 2
        self.covariance = np.zeros(4)

    def _size(self) -> np.ndarray:
        """The scale of each number: the width for x and width, the height for y and height."""
        width, height = np.maximum(self.value[2:], 1.0)
        return np.array([width, height, width, height])

    def predict(self) -> None:
        """One frame passes."""
        self.value = self.value + self.rate
        self.value[2:] = np.maximum(self.value[2:], 1.0)  # a box can't shrink to nothing
        self.value_var = self.value_var + 2 * self.covariance + self.rate_var
        self.covariance = self.covariance + self.rate_var
        self.rate_var = self.rate_var + (SPEED_CHANGE * self._size()) ** 2

    def correct(self, bbox: Sequence[float]) -> None:
        """A detection arrives."""
        innovation = _to_center(bbox) - self.value
        innovation_var = self.value_var + (DETECTION_ERROR * self._size()) ** 2
        value_gain = self.value_var / innovation_var
        rate_gain = self.covariance / innovation_var
        self.value = self.value + value_gain * innovation
        self.rate = self.rate + rate_gain * innovation
        self.rate_var = self.rate_var - rate_gain * self.covariance
        self.covariance = (1 - value_gain) * self.covariance
        self.value_var = (1 - value_gain) * self.value_var

    def stop_resizing(self) -> None:
        """Expect the width and height to stay as they are."""
        self.rate[2:] = 0

    @property
    def bbox(self) -> list[float]:
        """The estimate as [x1, y1, x2, y2]."""
        x, y, w, h = self.value.tolist()
        return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]

    @property
    def velocity(self) -> tuple[float, float]:
        """Movement of the center in pixels per frame."""
        return float(self.rate[0]), float(self.rate[1])


def _to_center(bbox: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)
