"""The strip picture that shows everything that crossed a line."""

import cv2
import numpy as np
import pytest
from helpers import track

from flowcount.analytics import FrameContext, LineCrossingCounter, LineStrip
from flowcount.visualization import YELLOW

ROAD = np.full((120, 160, 3), 90, dtype=np.uint8)
ONE_ROW = LineStrip.WIDTH // LineStrip.STRETCH  # frames
ROW_HEIGHT = LineStrip.MARGIN + LineStrip.HEIGHT


@pytest.fixture
def strip():
    return LineStrip(LineCrossingCounter((0, 60), (160, 60), name="north"))


def watch_empty_road(strip, frames):
    for i in range(frames):
        strip.update(FrameContext([], i, i / 25, ROAD))


def test_a_crossing_and_its_tick(strip):
    for i in range(1, 31):  # a white car drives down
        y = 4 * i
        frame = cv2.rectangle(ROAD.copy(), (60, y - 10), (100, y + 10), (255, 255, 255), -1)
        ctx = FrameContext([track(1, [60, y - 10, 100, y + 10])], i, i / 25, frame)
        strip.line.update(ctx)
        strip.update(ctx)
    row = strip.render()[LineStrip.MARGIN :]
    white = (row.min(axis=2) > 240).sum(axis=0)  # white pixels per column of time
    assert white.max() > 0.2 * LineStrip.HEIGHT  # the car covers a quarter of the line
    assert white[: 8 * LineStrip.STRETCH].max() == 0  # it had not arrived yet
    assert strip.counted_at == [15]  # at y=64, the first time it is past the margin


def test_long_video_continues_on_the_next_row(strip):
    for i in range(ONE_ROW + 100):
        if i in (30, ONE_ROW + 50):
            strip.line.counts["in"]["car"] += 1
        strip.update(FrameContext([], i, i / 25, ROAD))
    assert strip.render().shape == (2 * ROW_HEIGHT, LineStrip.WIDTH, 3)
    for row, expected in zip(np.split(strip.render(), 2), (30, 50), strict=True):
        is_yellow = np.abs(row[10].astype(int) - YELLOW).max(axis=1) < 12
        assert round(is_yellow.nonzero()[0].mean() / LineStrip.STRETCH) == expected


def test_short_video(strip):
    watch_empty_road(strip, 10)
    assert strip.render().shape == (ROW_HEIGHT, LineStrip.MIN_WIDTH, 3)


def test_full_strip(strip):
    strip = LineStrip(strip.line, rows=1)
    watch_empty_road(strip, ONE_ROW + 100)
    assert strip.is_full
    assert strip.render().shape == (ROW_HEIGHT, LineStrip.WIDTH, 3)
    assert strip.seconds == pytest.approx((ONE_ROW - 1) / 25)


def test_without_frames(strip):
    assert strip.render() is None


def test_line_drawn_the_other_way_round():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :80] = 255
    pictures = []
    for ends in (((0, 60), (160, 60)), ((160, 60), (0, 60))):
        strip = LineStrip(LineCrossingCounter(*ends))
        strip.update(FrameContext([], 0, 0.0, frame))
        pictures.append(strip.render())
    assert (pictures[0] == pictures[1]).all()
