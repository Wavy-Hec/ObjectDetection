"""The heatmap: where vehicles spend their time."""

import cv2
import numpy as np
import pytest

from flowcount.analytics import HeatmapAccumulator


def test_accumulates_and_renders(make_track, make_ctx):
    hm = HeatmapAccumulator()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    hm.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1, frame=frame))
    assert hm.accumulator is not None
    assert hm.accumulator.max() > 0
    img = hm.render()
    assert img is not None
    assert img.shape == (100, 100, 3)


def test_no_frame_means_no_accumulation(make_track, make_ctx):
    hm = HeatmapAccumulator()
    out = hm.update(make_ctx([make_track(1, [1, 1, 2, 2])], frame_index=1, frame=None))
    assert out == []
    assert hm.render() is None


def test_overlay_glows_where_the_vehicle_was(make_track, make_ctx):
    hm = HeatmapAccumulator(radius=0.05)
    frame = np.full((180, 320, 3), 100, dtype=np.uint8)
    hm.update(make_ctx([make_track(1, [60, 80, 100, 100])], frame_index=1, frame=frame))
    picture = hm.overlay(frame)
    assert picture.shape == frame.shape
    assert picture[90, 80].max() > 2 * picture[90, 300].max()  # bright there, dim elsewhere
    assert (frame == 100).all()  # the original is left alone


def test_vehicle_at_the_edge_is_cut_off_not_wrapped(make_track, make_ctx):
    hm = HeatmapAccumulator(radius=0.05)
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    for corner in ([-10, -10, 10, 10], [310, 170, 330, 190], [900, 900, 950, 950]):
        hm.update(make_ctx([make_track(1, corner)], frame_index=1, frame=frame))
    assert hm.accumulator[:5, :5].max() > 0 and hm.accumulator[-5:, -5:].max() > 0
    assert hm.accumulator[80:100].max() == 0


def test_map_is_the_same_size_for_any_video(make_track, make_ctx):
    """4K must not cost more than a webcam."""
    hm = HeatmapAccumulator()
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    hm.update(make_ctx([make_track(1, [1900, 1060, 1940, 1100])], frame_index=1, frame=frame))
    assert hm.accumulator.shape == (180, 320)


def test_save(make_track, make_ctx, tmp_path):
    hm = HeatmapAccumulator()
    assert hm.save(tmp_path / "empty.jpg") is False  # nothing seen, nothing written
    assert not (tmp_path / "empty.jpg").exists()

    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    hm.update(make_ctx([make_track(1, [10, 10, 20, 20])], frame_index=1, frame=frame))
    assert hm.save(tmp_path / "new folder" / "map.jpg") is True
    assert cv2.imread(str(tmp_path / "new folder" / "map.jpg")).shape == (40, 60, 3)
    with pytest.raises(ValueError, match="cannot write a picture"):
        hm.save(tmp_path / "map.xyz")
    (tmp_path / "folder.jpg").mkdir()
    with pytest.raises(OSError, match="cannot write a picture"):
        hm.save(tmp_path / "folder.jpg")


def test_the_spot_is_where_the_vehicle_was_in_any_video_size(make_track, make_ctx):
    heatmap = HeatmapAccumulator()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    heatmap.update(make_ctx([make_track(1, [940, 160, 980, 200])], frame=frame))  # at 960, 180
    row, column = np.unravel_index(heatmap.accumulator.argmax(), heatmap.accumulator.shape)
    assert (column / 320, row / 180) == (0.75, 0.25)


def test_the_longer_a_vehicle_stays_the_hotter(make_track, make_ctx):
    heatmap = HeatmapAccumulator()
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    parked, passing = make_track(1, [40, 40, 60, 60]), make_track(2, [240, 40, 260, 60])
    for i in range(100):
        heatmap.update(make_ctx([parked, passing] if i < 4 else [parked], i, frame=frame))
    assert heatmap.accumulator[50, 50] == pytest.approx(25 * heatmap.accumulator[50, 250])
    assert heatmap.render()[50, 250].max() > 15  # and yet the passing one can be seen
