"""Arithmetic with boxes."""

import numpy as np
import pytest

from flowcount.boxes import grow, iou, iou_matrix, is_elsewhere, share_inside, share_of_smaller

BOX = [0, 0, 20, 10]


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (BOX, 1.0),
        ([30, 20, 40, 30], 0.0),
        ([10, 0, 30, 10], 100 / 300),  # shares 100 of the 300 pixels they cover together
        ([5, 4, 8, 24], 18 / 242),
        ([20, 0, 30, 10], 0.0),  # touching
        ([5, 5, 5, 5], 0.0),  # no size at all
    ],
)
def test_iou(other, expected):
    table = iou_matrix(np.array([BOX], dtype=float), np.array([other], dtype=float))
    assert iou(BOX, other) == table[0, 0] == pytest.approx(expected)


def test_share_inside():
    place = [0, 0, 20, 10]
    assert share_inside([0, 0, 10, 5], place) == 1
    assert share_inside([10, 0, 30, 10], place) == 0.5
    assert share_inside([5, 5, 8, 15], place) == 0.5
    assert share_inside([30, 0, 40, 10], place) == 0
    assert share_inside([5, 5, 5, 5], place) == 0  # no area at all
    assert share_of_smaller(place, [0, 0, 10, 5]) == share_of_smaller([0, 0, 10, 5], place) == 1


def test_grow_pushes_every_side_outwards():
    assert grow(np.array([[10.0, 10.0, 20.0, 30.0]]), 0.5).tolist() == [[5, 0, 25, 40]]


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ([100, 100, 200, 150], False),  # it stands there
        ([130, 100, 230, 150], False),  # moved a little
        ([100, 100, 200, 125], False),  # its lower half is hidden
        ([160, 100, 260, 150], True),  # moved by more than half its length
        ([130, 100, 170, 120], True),  # farther away
    ],
)
def test_is_elsewhere(box, expected):
    assert is_elsewhere(box, [100, 100, 200, 150]) is expected
