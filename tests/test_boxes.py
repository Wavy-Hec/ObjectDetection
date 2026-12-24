"""Overlap of boxes."""

import numpy as np
import pytest

from flowcount.boxes import grow, overlap, overlaps, share_inside

BOX = [0, 0, 10, 10]


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (BOX, 1.0),
        ([20, 20, 30, 30], 0.0),
        ([5, 0, 15, 10], 50 / 150),  # shares 50 of the 150 pixels they cover together
        ([10, 0, 20, 10], 0.0),  # touching
        ([5, 5, 5, 5], 0.0),  # no size at all
    ],
)
def test_overlap(other, expected):
    table = overlaps(np.array([BOX], dtype=float), np.array([other], dtype=float))
    assert overlap(BOX, other) == table[0, 0] == pytest.approx(expected)


def test_share_inside():
    place = [0, 0, 10, 10]
    assert share_inside([0, 0, 10, 5], place) == 1
    assert share_inside([5, 0, 15, 10], place) == 0.5
    assert share_inside([20, 0, 30, 10], place) == 0
    assert share_inside([5, 5, 5, 5], place) == 0  # no area at all


def test_grow_pushes_every_side_outwards():
    assert grow(np.array([[10.0, 10.0, 20.0, 30.0]]), 0.5).tolist() == [[5, 0, 25, 40]]
