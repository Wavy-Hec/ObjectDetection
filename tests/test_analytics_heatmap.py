"""The heatmap of where vehicles spend their time."""

import cv2
import numpy as np
import pytest
from helpers import track

from flowcount.analytics import FrameContext, HeatmapAccumulator

BLACK = np.zeros((180, 320, 3), dtype=np.uint8)


@pytest.fixture
def heatmap():
    return HeatmapAccumulator(radius=0.05)


def show(heatmap, *boxes, frame=BLACK):
    tracks = [track(i, box) for i, box in enumerate(boxes)]
    heatmap.update(FrameContext(tracks, 0, 0.0, frame))


def test_bright_where_the_vehicle_was(heatmap):
    gray = np.full((180, 320, 3), 100, dtype=np.uint8)
    show(heatmap, [60, 80, 100, 100], frame=gray)
    picture = heatmap.overlay(gray)
    assert picture.shape == gray.shape
    assert picture[90, 80].max() > 2 * picture[90, 300].max()
    assert picture[90, 300].max() == 60  # the background is darkened
    assert (gray == 100).all()  # the original is left alone


def test_position_in_a_larger_video(heatmap):
    show(heatmap, [940, 160, 980, 200], frame=np.zeros((720, 1280, 3), dtype=np.uint8))
    assert heatmap.accumulator.shape == (180, 320)
    row, column = np.unravel_index(heatmap.accumulator.argmax(), heatmap.accumulator.shape)
    assert (column / 320, row / 180) == (0.75, 0.25)


def test_parked_and_passing_vehicle(heatmap):
    parked, passing = [40, 40, 60, 60], [240, 40, 260, 60]
    for _ in range(4):
        show(heatmap, parked, passing)
    for _ in range(96):
        show(heatmap, parked)
    assert heatmap.accumulator[50, 50] == pytest.approx(25 * heatmap.accumulator[50, 250])
    assert heatmap.render()[50, 250].max() > 15  # the passing one can still be seen


def test_spots_are_cut_off_at_the_edge(heatmap):
    show(heatmap, [-10, -10, 10, 10], [310, 170, 330, 190], [900, 900, 950, 950])
    assert heatmap.accumulator[:5, :5].max() > 0 and heatmap.accumulator[-5:, -5:].max() > 0
    assert heatmap.accumulator[80:100].max() == 0


def test_without_a_frame(heatmap):
    show(heatmap, [1, 1, 2, 2], frame=None)
    assert heatmap.render() is None


def test_save(heatmap, tmp_path):
    assert heatmap.save(tmp_path / "empty.jpg") is False  # no vehicle, so no file
    assert not (tmp_path / "empty.jpg").exists()

    show(heatmap, [10, 10, 20, 20])
    assert heatmap.save(tmp_path / "new folder" / "map.jpg") is True
    assert cv2.imread(str(tmp_path / "new folder" / "map.jpg")).shape == (180, 320, 3)
    with pytest.raises(ValueError, match="cannot write a picture"):
        heatmap.save(tmp_path / "map.xyz")
    (tmp_path / "folder.jpg").mkdir()
    with pytest.raises(OSError, match="cannot write a picture"):
        heatmap.save(tmp_path / "folder.jpg")
