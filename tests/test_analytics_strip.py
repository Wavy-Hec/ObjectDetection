"""The strip picture that shows everything that crossed a line."""

import cv2
import numpy as np
import pytest

from flowcount.analytics import LineCrossingCounter, LineStrip
from flowcount.visualization import YELLOW


@pytest.fixture
def strip():
    return LineStrip(LineCrossingCounter((0, 60), (160, 60), name="north"))


def drive_past(strip, make_track, make_ctx, frames, fps=25):
    """A white car drives down across the line, over a gray road."""
    for i in range(1, frames + 1):
        frame = np.full((120, 160, 3), 90, dtype=np.uint8)
        y = 4 * i
        cv2.rectangle(frame, (60, y - 10), (100, y + 10), (255, 255, 255), -1)
        ctx = make_ctx([make_track(1, [60, y - 10, 100, y + 10], "car")], i, i / fps, frame=frame)
        strip.line.update(ctx)
        strip.update(ctx)


def test_a_crossing_leaves_its_picture_and_a_tick(strip, make_track, make_ctx):
    drive_past(strip, make_track, make_ctx, frames=30)
    picture = strip.render()
    row = picture[LineStrip.MARGIN :]
    white = (row.min(axis=2) > 240).sum(axis=0)  # white pixels per column of time
    assert white.max() > 0.2 * LineStrip.HEIGHT  # the car covers a quarter of the line
    assert white[: 8 * LineStrip.STRETCH].max() == 0  # it had not arrived yet
    assert strip.counted_at == [15]  # its center is at y=64 there, the first time clear of y=60


def test_long_videos_continue_on_the_next_row(strip, make_ctx):
    frame = np.full((120, 160, 3), 90, dtype=np.uint8)
    one_row = LineStrip.WIDTH // LineStrip.STRETCH
    for i in range(1, one_row + 11):
        strip.update(make_ctx([], i, i / 25, frame=frame))
    assert strip.render().shape == (2 * (LineStrip.HEIGHT + LineStrip.MARGIN), LineStrip.WIDTH, 3)


def test_short_videos_have_no_empty_space(strip, make_ctx):
    for i in range(1, 11):
        strip.update(make_ctx([], i, i / 25, frame=np.zeros((120, 160, 3), dtype=np.uint8)))
    assert strip.render().shape[1] == LineStrip.MIN_WIDTH


def test_a_full_strip_stops_and_says_what_it_covers(strip, make_ctx):
    """A picture of a whole day would be too high for a .jpg, and for anybody to look at."""
    strip = LineStrip(strip.line, rows=1)
    one_row = LineStrip.WIDTH // LineStrip.STRETCH
    for i in range(1, one_row + 100):
        strip.update(make_ctx([], i, i / 25, frame=np.zeros((120, 160, 3), dtype=np.uint8)))
    assert strip.is_full
    assert strip.render().shape == (LineStrip.HEIGHT + LineStrip.MARGIN, LineStrip.WIDTH, 3)
    assert strip.seconds == pytest.approx((one_row - 1) / 25)


def test_nothing_to_save_before_the_first_frame(strip, tmp_path):
    assert strip.render() is None
    assert strip.save(tmp_path / "strip.jpg") is False


def tick_position(row):
    """Where the yellow tick above one row of the strip is, in frames from its left end."""
    yellow = np.abs(row[10].astype(int) - YELLOW).max(axis=1) < 12
    return yellow.nonzero()[0].mean() / LineStrip.STRETCH


def test_ticks_are_above_the_counted_vehicles_on_every_row(strip, make_ctx):
    one_row = LineStrip.WIDTH // LineStrip.STRETCH
    frame = np.full((120, 160, 3), 90, dtype=np.uint8)
    for i in range(one_row + 100):
        if i in (30, one_row + 50):
            strip.line.counts["in"]["car"] += 1
        strip.update(make_ctx([], i, i / 25, frame=frame))
    first, second = np.split(strip.render(), 2)
    assert [round(tick_position(row)) for row in (first, second)] == [30, 50]


def test_the_strip_is_the_same_whichever_way_the_line_was_drawn(make_ctx):
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :80] = 255
    pictures = []
    for ends in (((0, 60), (160, 60)), ((160, 60), (0, 60))):
        strip = LineStrip(LineCrossingCounter(*ends))
        strip.update(make_ctx([], frame=frame))
        pictures.append(strip.render())
    assert (pictures[0] == pictures[1]).all()
