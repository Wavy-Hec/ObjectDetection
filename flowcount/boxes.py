"""Arithmetic with boxes. A box is [x1, y1, x2, y2] in pixels."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# A vehicle hasn't moved while at least this much of its box lies where it was. The box of a
# parked car changes a lot: a truck that passes in front hides half of it, or YOLO draws it
# around the trailer as well.
SAME_PLACE = 0.5

# Two boxes detected at the same time are one vehicle only if this much of one lies inside
# the other. SAME_PLACE isn't enough: the boxes of parked cars in a row can overlap by half.
SAME_VEHICLE = 0.8

# A vehicle that drives away from a low camera gets smaller, and its box stays inside the old
# one. So it has also moved if its box has less than this share of its former area. If
# something hid that much of a parked car, YOLO wouldn't find it.
FARTHER_AWAY = 0.25


def area(box: Sequence[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def shared_area(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, width) * max(0.0, height)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union: 0 when two boxes are apart, 1 when they are the same."""
    shared = shared_area(a, b)
    union = area(a) + area(b) - shared
    return shared / union if union > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The IOU of every box in ``a`` (rows) with every box in ``b`` (columns)."""
    corner1 = np.maximum(a[:, None, :2], b[None, :, :2])
    corner2 = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(corner2 - corner1, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - shared
    return shared / np.maximum(union, 1e-9)  # not 0, in case both boxes have no area


def share_inside(box: Sequence[float], place: Sequence[float]) -> float:
    """How much of a box lies inside another one, from 0 to 1."""
    return shared_area(box, place) / area(box) if area(box) > 0 else 0.0


def share_of_smaller(a: Sequence[float], b: Sequence[float]) -> float:
    """How much of the smaller box lies inside the other one, from 0 to 1."""
    return max(share_inside(a, b), share_inside(b, a))


def is_elsewhere(box: Sequence[float], place: Sequence[float]) -> bool:
    """True if a vehicle that had the box ``place`` has moved away from there."""
    return share_inside(box, place) < SAME_PLACE or area(box) < FARTHER_AWAY * area(place)


def grow(boxes: np.ndarray, by: float) -> np.ndarray:
    """Push every side of each box outwards by ``by`` times the box's size."""
    extra = (boxes[:, 2:] - boxes[:, :2]) * by
    return np.hstack([boxes[:, :2] - extra, boxes[:, 2:] + extra])
