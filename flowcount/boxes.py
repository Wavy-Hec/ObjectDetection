"""Arithmetic with boxes. A box is [x1, y1, x2, y2] in pixels.

The overlap of two boxes is the area they share divided by the area they cover
together (also called IOU): 0 when they are apart, 1 when they are the same.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap of every box in ``a`` (rows) with every box in ``b`` (columns)."""
    corner1 = np.maximum(a[:, None, :2], b[None, :, :2])
    corner2 = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(corner2 - corner1, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    together = area_a[:, None] + area_b[None, :] - shared
    return np.divide(shared, together, out=np.zeros_like(shared), where=together > 0)


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """The same for two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(0.0, width) * max(0.0, height)
    together = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / together if together > 0 else 0.0


def share_inside(box: Sequence[float], place: Sequence[float]) -> float:
    """How much of a box lies inside another one, from 0 to 1."""
    width = min(box[2], place[2]) - max(box[0], place[0])
    height = min(box[3], place[3]) - max(box[1], place[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    return max(0.0, width) * max(0.0, height) / area if area > 0 else 0.0


def grow(boxes: np.ndarray, by: float) -> np.ndarray:
    """Push every side of each box outwards by ``by`` times the box's size."""
    extra = (boxes[:, 2:] - boxes[:, :2]) * by
    return np.hstack([boxes[:, :2] - extra, boxes[:, 2:] + extra])
