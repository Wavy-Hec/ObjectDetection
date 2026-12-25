"""Real speeds in km/h, in a zone with a known length.

Something far away has fewer pixels per meter than something close to the camera. But if the
zone is a rectangle on a flat road, its four corners are enough to undo that: exactly one
projective transformation (a homography) turns them into the corners of a square. It gives
every point in the zone a place between 0 and 1 along two of its sides. The known length turns
that into meters.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .base import Point, orient

# A vehicle only gets a speed if it was seen on at least this share of the zone's length.
SEEN_ON = 0.5

# With more places than this, every second one is dropped. Otherwise a vehicle that stands in the
# zone for hours would need more and more memory.
MOST_PLACES = 300

# A box that comes closer to the left, right or lower edge of the picture than this share of the
# picture's width may show only a part of the vehicle.
CUT_OFF = 0.01

Place = tuple[float, float, float]  # seconds, and from 0 to 1 along the zone's two directions


class Speedometer:
    """Measures the speed of the vehicles in one zone."""

    def __init__(self, corners: Sequence[Point], length: float):
        """
        Args:
            corners: The zone's four corners in pixels, one after the other around it.
            length: Its real length in meters, in the direction in which vehicles drive.
        """
        self.length = length
        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        self._to_square = cv2.getPerspectiveTransform(np.array(corners, np.float32), square)
        self._moved = np.zeros(2)  # how far all vehicles together have moved in both directions

    def add(self, places: list[Place], seconds: float, point: Point) -> None:
        """Note when a vehicle was at a point of the picture."""
        first, second, scale = self._to_square @ (*point, 1.0)
        places.append((seconds, first / scale, second / scale))
        if len(places) > MOST_PLACES:
            del places[1::2]

    def speed(self, places: list[Place]) -> float | None:
        """The speed of a vehicle in km/h, or None if too little was seen of it.

        Each pair of places gives a speed: the distance between them, divided by the time. The
        result is the median of all of them (the Theil-Sen estimator), because some wrong boxes
        hardly change it.
        """
        if not places:
            return None
        seconds, first, second = np.array(places).T
        self._moved += np.ptp(first), np.ptp(second)
        along = first if self._moved[0] > self._moved[1] else second  # the way most of them drive
        if np.ptp(along) < SEEN_ON or not np.ptp(seconds):
            return None
        i, j = np.triu_indices(len(places), 1)  # each pair
        times, distances = seconds[j] - seconds[i], along[j] - along[i]
        speeds = distances[times > 0] / times[times > 0]
        return 3.6 * self.length * abs(float(np.median(speeds)))


def is_cut_off(box: Sequence[float], picture: np.ndarray | None) -> bool:
    """True if a part of the vehicle may be outside the picture, except at the top.

    Then the lower edge of its box isn't where it touches the road.
    """
    if picture is None:
        return False
    height, width = picture.shape[:2]
    left, _, right, bottom = box
    space = CUT_OFF * width
    return left < space or right > width - space or bottom > height - space


def is_four_sided(corners: Sequence[Point]) -> bool:
    """True for four corners in order around a shape without a dent.

    A rectangle on the road always looks like that in the picture.
    """
    if len(corners) != 4:
        return False
    turns = [orient(corners[i - 2], corners[i - 1], corners[i]) for i in range(4)]
    return min(turns) > 0 or max(turns) < 0
