"""Counting lines proposed from the traffic."""

import cv2
import numpy as np
import pytest
from helpers import track, watch

from flowcount.analytics import FrameContext, LineCrossingCounter
from flowcount.layout import Layout
from flowcount.learning import LayoutLearner
from flowcount.visualization import YELLOW

ROAD = np.zeros((400, 600, 3), dtype=np.uint8)


def drive(analyzer, paths, label="car"):
    """Vehicles of 30 pixels follow these paths, one after the other."""
    frame = 0
    for number, path in enumerate(paths):
        xs, ys = np.array(path, dtype=float).T
        for at in np.linspace(0, len(path) - 1, max(40, 10 * len(path))):
            x, y = np.interp(at, range(len(path)), xs), np.interp(at, range(len(path)), ys)
            box = [x - 15, y - 15, x + 15, y + 15]
            analyzer.update(FrameContext([track(number, box, label)], frame, frame / 25, ROAD))
            frame += 1


def down(x, start=0, end=400):
    return [(x, start), (x, end)]


def up(x):
    return down(x, 400, 0)


def lines_for(paths, folder):
    learner = LayoutLearner()
    drive(learner, paths)
    learner.save(folder / "road.yaml")
    return Layout.load(folder / "road.yaml").lines


HIGHWAY = [down(x) for x in (100, 150, 200)] * 3 + [up(x) for x in (350, 400)] * 3


def test_one_line_for_each_direction(tmp_path):
    lines = lines_for(HIGHWAY, tmp_path)
    assert [line.name for line in lines] == ["down", "up"]
    counters = [LineCrossingCounter(*line.points) for line in lines]
    for counter in counters:
        drive(counter, HIGHWAY)
    assert [(counter.total_in, counter.total_out) for counter in counters] == [(9, 0), (6, 0)]


def test_picture(tmp_path):
    learner = LayoutLearner()
    drive(learner, HIGHWAY)
    assert learner.save(tmp_path / "road.yaml") == [tmp_path / "road.yaml", tmp_path / "road.jpg"]
    picture = cv2.imread(str(tmp_path / "road.jpg"))
    assert picture.shape == ROAD.shape and picture.max() > 200
    yellow = (np.abs(picture.astype(int) - YELLOW).max(axis=2) < 60).sum()
    assert yellow > 2000  # the lines have about 800 such pixels, and their labels the others
    assert not ROAD.any()  # drawn on a copy


def test_where_most_vehicles_are_followed(tmp_path):
    """YOLO finds some of them only halfway down, and loses others there."""
    (line,) = lines_for([down(100, 0, 250), down(150, 200, 400)] * 4, tmp_path)
    assert all(200 < y < 250 for _, y in line.points)


def test_curve_gets_one_line(tmp_path):
    """Behind the bend they drive back, which looks like the other direction."""
    curve = [(100, 390), (100, 100), (200, 40), (300, 100), (300, 390)]
    assert len(lines_for([curve] * 8, tmp_path)) == 1


def test_vehicles_that_turn_around():
    """They count at both lines, and don't drive the wrong way at either."""
    around = [(100, 0), (100, 360), (400, 360), (400, 0)]
    learner = LayoutLearner()
    drive(learner, [down(100)] * 6 + [up(400)] * 6 + [around] * 3)
    assert [(line.ins, line.outs) for line in learner.propose()] == [(9, 0), (9, 0)]


def test_new_number_behind_a_pole(tmp_path):
    assert len(lines_for([down(100, 0, 180), down(100, 220, 400)] * 8, tmp_path)) == 1


def test_road_farther_away_is_left_out(tmp_path):
    (line,) = lines_for([down(x) for x in (100, 150, 500)] * 5, tmp_path)
    assert max(x for x, _ in line.points) == 180  # one vehicle's width beyond the last path


def test_line_ends_at_the_edge_of_the_picture(tmp_path):
    (line,) = lines_for([down(10)] * 6, tmp_path)
    assert min(x for x, _ in line.points) == 0


@pytest.mark.parametrize(
    ("paths", "label"),
    [
        ([], "car"),
        ([down(100)] * 4, "car"),  # too few
        ([[(100, 100), (300, 100), (300, 300), (100, 300)] * 9], "car"),  # one, going in circles
        ([[(100, 100), (108, 100), (100, 100)]] * 9, "car"),  # parked
        ([down(100)] * 9, "person"),
    ],
)
def test_not_enough_traffic(tmp_path, paths, label):
    learner = LayoutLearner()
    drive(learner, paths, label)
    assert learner.save(tmp_path / "road.yaml") == []
    assert not list(tmp_path.iterdir())


def test_path_has_only_detections():
    """It begins where the vehicle was first detected, before the tracker showed it."""
    learner = LayoutLearner()
    seen = track(1, [90, 90, 110, 110], history=[(100, 60)])
    predicted = track(1, [90, 190, 110, 210], time_since_update=1)
    watch(learner, [[seen], [predicted]])
    assert learner.paths == {1: [(100, 60, 20), (100, 100, 20)]}


def test_limit_on_vehicles(monkeypatch):
    monkeypatch.setattr("flowcount.learning.MOST_VEHICLES", 3)
    learner = LayoutLearner()
    watch(learner, [[track(number, [0, 0, 20, 20])] for number in range(5)])
    assert len(learner.paths) == 3
