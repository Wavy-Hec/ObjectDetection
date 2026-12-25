"""Real speeds, from a zone with a known length."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from helpers import kinds, track, watch

from flowcount.analytics import FrameContext, Zone
from flowcount.analytics.speed import MOST_PLACES, is_cut_off, is_four_sided

FPS = 25

# A road that is 8 m wide, seen from a bridge: from its meters (across, along) to the picture.
CORNERS_M = [[0, 0], [8, 0], [8, 40], [0, 40]]
LANE_M = [[0.5, 0], [4, 0], [4, 40], [0.5, 40]]  # one lane of it
CORNERS_PX = [(300, 700), (1000, 700), (720, 300), (560, 300)]
CAMERA = cv2.getPerspectiveTransform(np.float32(CORNERS_M), np.float32(CORNERS_PX))


def pixel(across, along):
    """Where a place on the road is in the picture."""
    x, y, scale = CAMERA @ (across, along, 1)
    return x / scale, y / scale


def seen(across, along, number=1, label="car", size=900):
    """A vehicle that touches the road at this place, given in meters."""
    x, y = pixel(across, along)
    size /= along + 25
    return track(number, [x - size, y - size, x + size, y], label)


def drive(kmh, start=-5.0, end=45.0, across=2.0, **options):
    """The frames in which a vehicle drives from ``start`` to ``end``, in meters along the road."""
    step = kmh / 3.6 / FPS * (1 if end > start else -1)
    return [[seen(across, along, **options)] for along in np.arange(start, end, step)]


def speed_of(frames, corners=CORNERS_PX, length=40):
    (left,) = [e for e in watch(Zone(corners, length=length), frames, FPS) if e.kind == "zone_exit"]
    return left.data.get("speed_kmh")


@pytest.mark.parametrize("kmh", [5, 50.4, 130])
def test_speed(kmh):
    assert speed_of(drive(kmh)) == pytest.approx(kmh, rel=0.001)


def test_other_direction():
    assert speed_of(drive(80, start=45, end=-5)) == pytest.approx(80, rel=0.001)


@pytest.mark.parametrize("turned", range(4))
@pytest.mark.parametrize("step", [1, -1])
def test_any_corner_can_be_the_first(turned, step):
    corners = (CORNERS_PX[turned:] + CORNERS_PX[:turned])[::step]
    assert speed_of(drive(80), corners) == pytest.approx(80, rel=0.001)


def test_change_of_lanes():
    frames = [[seen(1 + 0.12 * along, along)] for along in np.arange(-5, 45, 0.8)]  # 20 m/s
    assert speed_of(frames) == pytest.approx(72, rel=0.001)


def test_crossing_the_road():
    """The width isn't known, so a cyclist who rides across gets no speed."""
    zone = Zone(CORNERS_PX, length=40)
    watch(zone, drive(60), FPS)
    across = [[seen(x, 20, number=2, label="bicycle")] for x in np.arange(-1, 9, 0.2)]
    (_, left) = watch(zone, across, FPS, first=1000)
    assert "speed_kmh" not in left.data
    assert zone.average_speed == pytest.approx(60, abs=0.1)


def test_change_of_lanes_in_a_narrow_zone():
    """The second car drives over 55% of the length, but over 63% of the width."""
    zone = Zone([pixel(*corner) for corner in LANE_M], length=40)
    watch(zone, drive(60), FPS)
    frames = [[seen(4.8 - 0.1 * (y - 10), y, number=2)] for y in np.arange(10, 45, 0.8)]  # 20 m/s
    (_, left) = watch(zone, frames, FPS, first=1000)
    assert left.data["speed_kmh"] == pytest.approx(72, rel=0.001)


def test_length_decides():
    assert speed_of(drive(80), length=20) == pytest.approx(40, rel=0.001)
    assert speed_of(drive(80), length=None) is None


def test_a_box_that_jumps():
    """Another car hides the lower half for five frames, so the box ends farther up."""
    frames = drive(60)
    for number in range(30, 35):
        (vehicle,) = frames[number]
        x1, y1, x2, y2 = vehicle.bbox
        frames[number] = [track(1, [x1, y1, x2, (y1 + y2) / 2])]
    assert speed_of(frames) == pytest.approx(60, rel=0.001)


def test_predicted_boxes_are_left_out():
    """The car is hidden after 15 of 40 m. The tracker guesses that it drives on."""
    guesses = [
        [track(1, vehicle.bbox, time_since_update=number)]
        for number, (vehicle,) in enumerate(drive(60, start=15), start=1)
    ]
    assert speed_of(drive(60, end=15) + guesses + [[]] * 60) is None


def test_stop_behind_the_zone():
    """So close to it that the visit goes on. Only the places inside count."""
    stop = 40.4
    frames = drive(60, end=stop) + [[seen(2, stop)]] * 60 * FPS + drive(60, start=stop)
    assert speed_of(frames) == pytest.approx(60, rel=0.001)


def test_two_vehicles_in_one_visit():
    """A car drives past a parked one that YOLO finds only then. The speed is that of the first."""
    frames = drive(60)
    parked = track(2, frames[30][0].bbox)
    for tracks in frames[30:]:
        tracks.append(parked)
    assert speed_of(frames + [[]] * 100) == pytest.approx(60, rel=0.001)


def test_vehicle_that_is_always_cut_off():
    """No frame shows where it is."""
    zone = Zone([(0, 500), (999, 500), (999, 300), (0, 300)], length=20)
    picture = np.zeros((500, 1000, 3))
    for i in range(10):
        zone.update(FrameContext([track(1, [100 + i, 200, 400 + i, 499])], i, i / FPS, picture))
    (left,) = zone.finish()
    assert "speed_kmh" not in left.data


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((20, 0, 980, 480), False),
        ((5, 100, 300, 400), True),
        ((700, 100, 995, 400), True),
        ((300, 100, 600, 495), True),
    ],
)
def test_edges_of_the_picture(box, expected):
    assert is_cut_off(box, np.zeros((500, 1000, 3))) is expected


def test_frames_with_the_same_time():
    """The car stands in the first two, and no time passes between them."""
    zone, events = Zone(CORNERS_PX, length=40), []
    for i, tracks in enumerate([[seen(2, 0.1)]] * 2 + drive(60, start=0.1)):
        events += zone.update(FrameContext(tracks, i, max(0, i - 2) / FPS))
    assert events[-1].data["speed_kmh"] == pytest.approx(60, rel=0.01)


def test_clock_is_set_on_the_way():
    zone, events = Zone(CORNERS_PX, length=40), []
    for number, tracks in enumerate(drive(60)):
        day = 86_400 if number > 37 else 0
        events += zone.update(FrameContext(tracks, number, day + number / FPS))
    assert events[-1].data["speed_kmh"] == pytest.approx(60, rel=0.03)


def test_vehicle_that_drives_out_of_the_picture():
    """While it is cut off, the lower edge of its box stays at the edge of the picture."""
    zone = Zone([pixel(*corner) for corner in ([0, 5], [8, 5], [8, 20], [0, 20])], length=15)
    height = int(pixel(0, 5)[1])
    picture, events = np.zeros((height, 1280, 3), dtype=np.uint8), []
    for number, (bus,) in enumerate(drive(60, start=50, end=-5, across=4, size=9000)):
        bus.bbox[3] = min(bus.bbox[3], height)
        events += zone.update(FrameContext([bus], number, number / FPS, picture))
    _, left = events + zone.finish()
    assert left.data["speed_kmh"] == pytest.approx(60, rel=0.001)


def test_only_a_part_was_seen():
    assert speed_of(drive(60, start=15)) == pytest.approx(60, rel=0.001)  # 25 of 40 m
    assert speed_of(drive(60, start=25)) is None  # 15 of 40 m


def test_few_frames_are_enough():
    """With YOLO on every 5th frame. If fast vehicles got no speed, the average would be wrong."""
    frames = drive(130, end=60)
    seldom = [frame if i % 5 == 0 else [] for i, frame in enumerate(frames)]
    assert speed_of(seldom) == pytest.approx(130, rel=0.001)


def test_zone_needs_four_corners():
    with pytest.raises(ValueError, match="four corners"):
        Zone(CORNERS_PX[:3], length=40)


def test_clock_stands_still():
    zone = Zone(CORNERS_PX, length=40)
    events = [
        event
        for number, tracks in enumerate(drive(60))
        for event in zone.update(FrameContext(tracks, number, timestamp=0))
    ]
    assert kinds(events) == ["zone_enter", "zone_exit"]
    assert "speed_kmh" not in events[-1].data


def test_people_have_no_speed():
    """They also cross the road, where the length isn't known."""
    frames = [[seen(across, 20, label="person")] for across in np.arange(-1, 9, 0.05)]
    assert speed_of(frames) is None


def test_waiting_in_the_zone():
    """It stops for two minutes. That may not fill the memory."""
    zone = Zone(CORNERS_PX, length=40)
    frames = drive(50, end=20) + [[seen(2, 20)]] * 120 * FPS
    watch(zone, frames, FPS)
    (visit,) = zone._open
    assert len(visit.places) <= MOST_PLACES
    events = watch(zone, drive(50, start=20), FPS, first=len(frames))
    assert events[-1].summary().endswith(" at 0 km/h")
    assert zone.report().endswith(", 0 km/h on average")


def test_average():
    zone = Zone(CORNERS_PX, "road", length=40)
    assert zone.average_speed is None
    assert "km/h" not in zone.report()
    for number, kmh in enumerate((60, 100), start=1):
        watch(zone, drive(kmh, number=number), FPS, first=1000 * number)
    watch(zone, drive(60, start=25, number=3), FPS, first=3000)  # too little to get a speed
    assert zone.average_speed == 80
    assert zone.report() == "road                      3 visits, longest 3 s, 80 km/h on average"


def test_label_during_an_alert():
    """A vehicle that stands there is more important than the average speed."""
    zone = Zone(CORNERS_PX, "road", stalled_alert_s=2, length=40)
    canvas = SimpleNamespace(zone=lambda _, text, alert: texts.append(text), things=lambda _: None)
    texts = []
    watch(zone, drive(60), FPS)
    zone.draw(canvas)
    watch(zone, [[seen(2, 20, number=2)]] * 3 * FPS, FPS, first=1000)
    zone.draw(canvas)
    assert texts == ["road   0 inside   60 km/h on average", "road   1 inside   3 s   stalled"]


def test_in_words():
    events = watch(Zone(CORNERS_PX, "road", length=40), drive(72), FPS)
    assert kinds(events) == ["zone_enter", "zone_exit"]
    assert events[-1].summary() == "car 1 left road after 2 s at 72 km/h"


@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        (CORNERS_PX, True),
        (CORNERS_PX[::-1], True),
        (CORNERS_PX[:3], False),
        ([*CORNERS_PX, (400, 650)], False),
        ([(0, 0), (100, 100), (100, 0), (0, 100)], False),  # two sides cross
        ([(0, 0), (100, 0), (40, 40), (0, 100)], False),  # a dent
        ([(0, 0), (50, 0), (100, 0), (50, 100)], False),  # a triangle
        ([(50, 100), (100, 0), (50, 0), (0, 0)], False),  # the same, the other way round
        ([(0, 0), (60, 0), (100, 50), (60, 100), (0, 100)], False),  # five corners, no dent
        ([(0, 0), (0, 0), (100, 0), (50, 100)], False),
    ],
)
def test_four_sided(corners, expected):
    assert is_four_sided(corners) is expected
