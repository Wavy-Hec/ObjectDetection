"""Things that lie on a drawn road. docs/benchmarks.md has the results on real video."""

import numpy as np
import pytest
from helpers import kinds, track

from flowcount.analytics import FrameContext, Zone
from flowcount.visualization import RED, Canvas

EVERYWHERE = [(0, 0), (320, 0), (320, 180), (0, 180)]
BOX = (150, 100, 166, 112)


@pytest.fixture
def road():
    """Gray, with some noise and a white line."""
    picture = np.random.default_rng(1).normal(120, 4, (180, 320, 3))
    picture[:, 200:204] = 230
    return picture.clip(0, 255).astype(np.uint8)


@pytest.fixture
def zone():
    return Zone(EVERYWHERE, "road", debris_alert_s=15)


def with_box(road, box=BOX, color=(40, 40, 200)):
    x1, y1, x2, y2 = box
    picture = road.copy()
    picture[y1:y2, x1:x2] = color
    return picture


def show(zone, picture, start, stop, tracks=()):
    """One frame a second. Returns the events."""
    return [
        event
        for second in range(start, stop)
        for event in zone.update(FrameContext(list(tracks), second, float(second), picture))
    ]


def test_box_on_the_road(zone, road):
    assert show(zone, road, 0, 60) == []
    (found,) = show(zone, with_box(road), 60, 200)
    assert 75 <= found.timestamp <= 85  # after 15 s, or a little later
    assert found.summary() == "something has been lying in road for 15 s"
    assert found.data["box"] == pytest.approx(BOX, abs=2)
    assert zone.alert == "debris"

    (gone,) = show(zone, road, 200, 300)
    assert (gone.kind, zone.alert) == ("debris_clear", None)
    assert gone.data["dwell_s"] == pytest.approx(140, abs=10)


def test_box_in_a_large_video(road):
    empty, picture = (p.repeat(4, axis=0).repeat(4, axis=1) for p in (road, with_box(road)))
    zone = Zone([(400, 200), (1000, 200), (1000, 600), (400, 600)], "road", debris_alert_s=15)
    show(zone, empty, 0, 60)
    (found,) = show(zone, picture, 60, 90)
    assert found.data["box"] == pytest.approx([4 * v for v in BOX], abs=8)


def test_box_that_was_always_there(zone, road):
    assert show(zone, with_box(road), 0, 120) == []
    assert show(zone, road, 120, 240) == []  # and is taken away


def test_box_outside_the_zone(road):
    zone = Zone([(0, 0), (140, 0), (140, 180), (0, 180)], "road", debris_alert_s=15)
    show(zone, road, 0, 60)
    assert show(zone, with_box(road), 60, 120) == []


def test_light(zone, road):
    show(zone, road, 0, 60)
    shade = np.ones((180, 320, 1))
    shade[60:120, 80:180] = 0.65  # a cloud
    assert show(zone, (road * shade).astype(np.uint8), 60, 120) == []
    assert show(zone, (road * 0.5).astype(np.uint8), 120, 180) == []


def test_camera_moves_by_a_pixel(zone, road):
    show(zone, road, 0, 60)
    assert show(zone, np.roll(road, 1, axis=1), 60, 120) == []


def test_parked_car(zone, road):
    """YOLO overlooks it in every third frame."""
    show(zone, road, 0, 60)
    events = []
    for second in range(60, 180):
        tracks = [track(7, BOX)] if second % 3 else []
        events += show(zone, with_box(road), second, second + 1, tracks)
    assert "debris" not in kinds(events)


def test_vehicles_drive_over_it(zone, road):
    show(zone, road, 0, 60)
    events = []
    for second in range(60, 120):
        above = (140, 90, 176, 122)
        tracks = [] if second % 3 else [track(second, above)]
        picture = with_box(road, above, (200, 80, 80)) if tracks else with_box(road)
        events += show(zone, picture, second, second + 1, tracks)
    assert kinds(events).count("debris") == 1


@pytest.mark.parametrize("how", ["switched off", "removed"])
def test_nobody_watches_any_more(zone, road, how):
    show(zone, road, 0, 60)
    show(zone, with_box(road), 60, 120)
    if how == "removed":
        assert kinds(zone.remove()) == ["debris_clear"]
    else:
        zone.debris_alert_s = None
        assert kinds(show(zone, with_box(road), 120, 121)) == ["debris_clear"]
        assert zone.alert is None


def test_video_changes_its_size(zone, road):
    show(zone, road, 0, 60)
    assert show(zone, road[:90, :160], 60, 120) == []


def test_drawing(zone, road):
    show(zone, road, 0, 60)
    show(zone, with_box(road), 60, 120)
    canvas = Canvas(road.copy())
    canvas.things([[150, 100, 166, 112]])
    assert (canvas.frame == RED).all(axis=2).sum() > 60
    picture = Canvas(road.copy())
    zone.draw(picture)
    assert (picture.frame != road).any()
