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


def test_two_things_close_together(zone, road):
    """Taking the small one away doesn't end the alert about the large one."""
    large, small = (100, 60, 160, 72), (150, 82, 162, 94)
    show(zone, road, 0, 60)
    both = with_box(with_box(road, large), small, (200, 60, 60))
    assert kinds(show(zone, both, 60, 160)) == ["debris", "debris"]
    (gone,) = show(zone, with_box(road, large), 160, 260)
    assert gone.data["box"] == pytest.approx(small, abs=3)
    assert zone.alert == "debris"


def test_box_that_was_always_there(zone, road):
    assert show(zone, with_box(road), 0, 120) == []
    assert show(zone, road, 120, 240) == []  # and is taken away


def test_box_outside_the_zone(road):
    zone = Zone([(0, 0), (140, 0), (140, 180), (0, 180)], "road", debris_alert_s=15)
    show(zone, road, 0, 60)
    assert show(zone, with_box(road), 60, 120) == []


@pytest.mark.parametrize("brightness", [0.8, 0.5])
def test_shadow_of_a_cloud(zone, road, brightness):
    show(zone, road, 0, 60)
    shade = np.ones((180, 320, 1))
    shade[60:120, 80:180] = brightness
    assert show(zone, (road * shade).astype(np.uint8), 60, 120) == []


@pytest.mark.parametrize("size", [320, 30])  # of the zone
def test_sun_comes_out(road, size, recwarn):
    """The road gets brighter, except in the shadow of a pole."""
    zone = Zone([(0, 0), (size, 0), (size, size), (0, size)], "road", debris_alert_s=15)
    show(zone, (road * 0.5).astype(np.uint8), 0, 60)
    sunny = road.copy()
    sunny[:, 40:60] = sunny[:, 40:60] * 0.5
    assert show(zone, sunny, 60, 120) == []
    assert not recwarn.list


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


def test_things_are_marked(zone, road):
    show(zone, road, 0, 60)
    show(zone, with_box(road), 60, 120)
    canvas = Canvas(road.copy())
    zone.draw(canvas)
    x1, y1, x2, y2 = BOX
    around = canvas.frame[y1 - 8 : y2 + 8, x1 - 8 : x2 + 8]
    assert (around == RED).all(axis=2).sum() > 60
