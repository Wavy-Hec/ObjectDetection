"""Zones: how many vehicles are inside, and for how long."""

import numpy as np
import pytest
from helpers import kinds, track, watch

from flowcount.analytics import FrameContext, Zone
from flowcount.analytics.base import how_long
from flowcount.visualization import Canvas

SQUARE = [(100, 100), (300, 100), (300, 300), (100, 300)]


@pytest.fixture
def zone():
    return Zone(SQUARE, "z")


def car(x=200, y=200, number=1):
    """A car that touches the road at (x, y)."""
    return track(number, [x - 20, y - 40, x + 20, y])


# Entering, leaving and staying


def test_one_visit():
    zone = Zone(SQUARE, "z", dwell_alert_s=5)
    events = watch(zone, [[car(20)]] + [[car()]] * 5 + [[car(20)]], fps=0.5)
    assert [(e.kind, e.timestamp, e.data.get("dwell_s")) for e in events] == [
        ("zone_enter", 2, None),
        ("dwell", 8, 6),
        ("dwell_clear", 12, 10),
        ("zone_exit", 12, 10),
    ]
    assert (events[0].class_label, events[0].data["zone"]) == ("car", "z")
    assert (zone.visits, zone.inside) == (1, 0)


def test_tall_truck_in_the_next_lane(zone):
    """It covers the zone in the picture, but its wheels aren't in it."""
    assert watch(zone, [[track(1, [150, 100, 250, 340], "truck")]]) == []
    assert kinds(watch(zone, [[track(2, [150, 40, 250, 280], "truck")]])) == ["zone_enter"]


def test_driving_along_the_edge(zone):
    frames = [[car(102 if i % 2 else 98, 120 + 10 * i)] for i in range(1, 16)]  # it jitters
    assert kinds(watch(zone, frames)) == ["zone_enter"]


def test_predicted_box_drifts_into_the_zone(zone):
    """The truck is hidden while it drives past."""
    boxes = [[20 + 15 * i, 160, 80 + 15 * i, 200] for i in range(10)]
    predicted = [[track(1, box, "truck", time_since_update=i)] for i, box in enumerate(boxes)]
    assert watch(zone, predicted) == []


def test_truck_drives_away_from_a_low_camera():
    """Every box lies inside the one before."""
    zone = Zone([(440, 650), (840, 650), (740, 475), (540, 475)])  # 10 to 20 m away
    frames = []
    for i in range(100):
        meters = 9 + 0.4 * i
        half = 1250 / meters
        frames.append([track(1, [640 - half, 300, 640 + half, 300 + 3500 / meters], "truck")])
    assert kinds(watch(zone, frames)) == ["zone_enter", "zone_exit"]
    assert zone.longest_visit_s < 5


def test_moving_car_vanishes():
    drive = [[car(110 + 4 * i)] for i in range(40)]
    assert kinds(watch(Zone(SQUARE), drive + [[]] * 30)) == ["zone_enter"]
    events = watch(Zone(SQUARE), drive + [[]] * 31)
    assert kinds(events) == ["zone_enter", "zone_exit"]
    assert events[1].data["dwell_s"] == 3.9  # until it was last seen


@pytest.mark.parametrize("jump", [-3600, 30 * 86400])
def test_computer_clock_is_changed(jump):
    zone, events = Zone(SQUARE, dwell_alert_s=40, stalled_alert_s=20), []
    for i in range(50):
        events += zone.update(FrameContext([car()], i, 1e9 + i + (jump if i >= 10 else 0)))
    assert [(e.kind, e.frame_index) for e in events] == [
        ("zone_enter", 0),
        ("stalled", 21),  # the second in which the clock was changed is missing
        ("dwell", 41),
    ]
    assert events[1].data["dwell_s"] == 20
    assert zone.longest_stay == 48


def test_zone_needs_three_points():
    with pytest.raises(ValueError, match="at least 3 points"):
        Zone(SQUARE[:2])


# Parked vehicles that are hidden, or get a new track id


@pytest.mark.parametrize("number", [1, 2])
@pytest.mark.parametrize(
    ("stood", "hidden", "visits"),
    [
        (60, 8, 1),  # seconds
        (4, 3, 1),
        (4, 8, 2),  # it had not stood there for long, so it has probably left
        (60, 12, 2),
    ],
)
def test_parked_car_is_hidden(zone, stood, hidden, visits, number):
    frames = [[car()]] * 10 * stood + [[]] * 10 * hidden + [[car(number=number)]] * 50
    events = watch(zone, frames) + zone.finish()
    assert kinds(events) == ["zone_enter", "zone_exit"] * visits


# What YOLO sees of one parked car while a truck passes in front of it.
WHOLE, ROOF, SLICE = [180, 70, 240, 120], [180, 70, 240, 92], [180, 70, 195, 120]


@pytest.mark.parametrize(
    "in_between",
    [
        [[track(1, ROOF)]] * 10,  # ends above the zone
        [[track(1, ROOF)]] * 9 + [[track(1, [180, 60, 240, 70], time_since_update=1)]],
        [[track(1, SLICE)]] * 5 + [[]] * 50,
        [[]] * 40 + [[track(2, ROOF)]] * 5,
    ],
)
def test_parked_car_is_half_hidden(zone, in_between):
    frames = [[track(1, WHOLE)]] * 100 + in_between + [[track(2, WHOLE)]] * 100
    assert kinds(watch(zone, frames)) == ["zone_enter"]


def test_box_jumps_before_the_car_is_hidden(zone):
    jumped = track(1, [230, 80, 290, 130])
    frames = [[track(1, WHOLE)]] * 600 + [[jumped]] + [[]] * 50 + [[track(1, WHOLE)]] * 100
    assert kinds(watch(zone, frames)) == ["zone_enter"]


def test_parked_car_gets_a_new_number_and_leaves(zone):
    parked = [[car()]] * 100 + [[car(number=2)]] * 100
    leaving = [[car(200 - 5 * i, number=2)] for i in range(30)]
    assert kinds(watch(zone, parked + leaving)) == ["zone_enter", "zone_exit"]


def test_moving_car_gets_a_new_number(zone):
    """A lamp post hides it for two frames."""
    before = [[track(1, [30 + 8 * i, 160, 90 + 8 * i, 200])] for i in range(16)]
    after = [[track(2, [30 + 8 * i, 160, 90 + 8 * i, 200])] for i in range(18, 40)]
    assert kinds(watch(zone, before + [[], []] + after + [[]] * 40)) == ["zone_enter", "zone_exit"]


# One vehicle or two?


def test_cars_next_to_each_other():
    zone = Zone(SQUARE)
    watch(zone, [[car(150), car(160, number=2)]])  # there from the start
    assert zone.inside == 2
    zone = Zone(SQUARE)
    driving_in = [[car(110), car(x, number=2)] for x in (60, 80, 100, 120)]
    watch(zone, [[car(110)], *driving_in])
    assert zone.inside == 2


def test_cars_parked_in_a_row(zone):
    """More than half of one box lies in the other. The second car gets a new number."""
    front, behind = track(1, [150, 150, 250, 250]), [170, 120, 250, 200]
    both, both_again = [front, track(2, behind)], [front, track(3, behind)]
    watch(zone, [[front]] * 10 + [both] * 100 + [[front]] * 50 + [both_again] * 100)
    assert (zone.visits, zone.inside) == (2, 2)


def test_driver_gets_out_of_a_truck(zone):
    truck = track(1, [150, 150, 250, 220], "truck")
    watch(zone, [[truck], [truck, track(2, [160, 180, 180, 225], "person")]])
    assert zone.inside == 2


def test_second_box_on_a_parked_truck(zone):
    """YOLO sees a truck and its trailer as one vehicle, then as two, then as one again."""
    truck, trailer = [150, 150, 210, 200], [175, 145, 240, 195]
    first, again = track(1, truck, "truck"), track(3, truck, "truck")
    second = track(2, trailer, "truck")
    frames = (
        [[first]] * 100 + [[first, second]] * 150 + [[second]] * 140 + [[again, second], [again]]
    )
    events = watch(zone, frames) + zone.finish()
    assert [(e.kind, e.track_id) for e in events] == [("zone_enter", 1), ("zone_exit", 1)]


def test_second_box_leaves_without_the_truck(zone):
    truck = track(1, [150, 150, 210, 200], "truck")
    second = [track(2, [x, 150, x + 60, 200], "truck") for x in (175, 320)]
    watch(zone, [[truck], *([truck, box] for box in second)])
    assert (zone.visits, zone.inside) == (1, 1)


def test_second_box_starts_outside_the_zone(zone):
    """It goes around the trailer as well, and its lower edge jitters into the zone."""
    truck = track(1, [150, 200, 220, 290], "truck")
    wider = [track(2, [150, 190, 290, y], "truck") for y in (304, 303, 299, 303)]
    watch(zone, [[truck]] + [[truck, box] for box in wider])
    assert (zone.visits, zone.inside) == (1, 1)


# The video and the report


def test_zone_turns_red():
    zone = Zone(SQUARE, "z", dwell_alert_s=5)

    def is_red():
        canvas = Canvas(np.zeros((400, 400, 3), dtype=np.uint8))
        zone.draw(canvas)
        blue, _, red = canvas.frame[250, 200]
        return red > blue

    watch(zone, [[car()]] * 5, fps=1)
    assert not is_red()
    watch(zone, [[car()]] * 7, fps=1)
    assert is_red()
    watch(zone, [[car(20)]])
    assert not is_red()


def test_report_has_the_longest_stay(zone):
    watch(zone, [[car()]] * 21)
    assert zone.report().split() == ["z", "1", "visit,", "longest", "2", "s"]  # still inside
    watch(zone, [[car()], [car(20)], [car()], [car(20)]], fps=0.1)
    assert zone.report().split() == ["z", "2", "visits,", "longest", "12", "s"]


@pytest.mark.parametrize(
    ("seconds", "words"), [(4.4, "4 s"), (99, "99 s"), (100, "1:40 min"), (3605, "60:05 min")]
)
def test_how_long(seconds, words):
    assert how_long(seconds) == words


# Alerts for vehicles that stand still, and for people

STANDING = [460, 150, 540, 200]


@pytest.fixture
def road():
    polygon = [(0, 100), (1000, 100), (1000, 300), (0, 300)]
    return Zone(polygon, "road", stalled_alert_s=10, intrusion_alert_s=1.5)


def vehicle(x, number=1, label="car"):
    """80 px long, with its middle at x."""
    return track(number, [x - 40, 150, x + 40, 200], label)


def alerts(events):
    """The kind and the time of every alert, without the visits."""
    return [(e.kind, round(e.timestamp, 1)) for e in events if not e.kind.startswith("zone")]


def test_vehicle_stops(road):
    frames = [[vehicle(x)] for x in range(100, 500, 10)] + [[vehicle(500)]] * 150
    entered, stalled = watch(road, frames)
    assert (entered.kind, stalled.kind, stalled.data["dwell_s"]) == ("zone_enter", "stalled", 10)
    assert stalled.timestamp == 14  # it stops at 4 s
    assert road.alert == "stalled"
    assert kinds(road.finish()) == ["zone_exit"]  # nobody knows how long it stayed there


def test_label_on_the_video(road):
    class FakeCanvas:
        def zone(self, polygon, text, alert):
            self.text = text

        def things(self, boxes):
            pass

    canvas = FakeCanvas()
    road.draw(canvas)
    assert canvas.text == "road   0 inside"
    watch(road, [[vehicle(500)]] * 121)
    road.draw(canvas)
    assert canvas.text == "road   1 inside   12 s   stalled"


def test_stalled_vehicle_drives_off(road):
    frames = [[vehicle(500)]] * 200 + [[vehicle(x)] for x in range(500, 1200, 10)] + [[]] * 100
    events = watch(road, frames)
    assert kinds(events) == ["zone_enter", "stalled", "zone_exit", "stalled_clear"]
    assert (events[3].timestamp, events[3].data["dwell_s"]) == (20.4, 20.4)  # last seen there
    assert road.alert is None


def test_stalled_vehicle_vanishes(road):
    road.dwell_alert_s = 5
    assert kinds(watch(road, [[vehicle(500)]] * 200 + [[]] * 200)) == [
        "zone_enter",
        "dwell",
        "stalled",
        "stalled_clear",
        "dwell_clear",
        "zone_exit",
    ]


def test_vehicle_stops_twice(road):
    """The second stop is timed from its own beginning."""
    road.stalled_alert_s = 20
    drive = [[vehicle(300 + 10 * i)] for i in range(30)]
    events = watch(road, [[vehicle(300)]] * 150 + drive + [[vehicle(600)]] * 400 + [[]] * 200)
    stalled, clear = (e for e in events if e.kind.startswith("stalled"))
    assert stalled.timestamp == pytest.approx(38, abs=0.5)  # it stops at 18 s
    assert clear.data["dwell_s"] == pytest.approx(40, abs=0.5)


def test_two_short_stops(road):
    """The first alert ends before the second one begins."""
    road.stalled_alert_s = 3
    drive = [[vehicle(300 + 10 * i)] for i in range(12)]
    events = watch(road, [[vehicle(300)]] * 50 + drive + [[vehicle(420)]] * 50)
    assert [kind for kind, _ in alerts(events)] == ["stalled", "stalled_clear", "stalled"]


def test_alerts_are_switched_off(road):
    """As in the dashboard, while they are on."""
    road.dwell_alert_s = 5
    watch(road, [[vehicle(500)]] * 200)
    road.dwell_alert_s = road.stalled_alert_s = None
    ended = road.update(FrameContext([vehicle(500)], 200, 20.0))
    assert kinds(ended) == ["dwell_clear", "stalled_clear"]
    assert road.alert is None


def test_zone_is_removed(road):
    road.dwell_alert_s = 5
    watch(road, [[vehicle(500)]] * 200)
    assert kinds(road.remove()) == ["stalled_clear", "dwell_clear", "zone_exit"]


def test_slow_traffic(road):
    """8 px a second: it takes 10 s for its own length, which is walking pace."""
    assert alerts(watch(road, [[vehicle(100 + 0.8 * i)] for i in range(1000)])) == []


def test_new_cars_appear_at_the_same_spot(road):
    """One every second, as on a highway. Each is in view for two seconds."""
    frames = [
        [vehicle(140 + 30 * (i - 10 * n), n) for n in range(30) if 0 <= i - 10 * n < 20]
        for i in range(300)
    ]
    assert alerts(watch(road, frames)) == []
    assert road.visits == 30


def test_box_jumps_while_a_truck_passes(road):
    """In the sample clip, this happens to the parked pickup for 1.4 s."""
    parked, jumped = track(1, STANDING), track(1, [500, 135, 610, 180])
    frames = [[parked]] * 50 + [[jumped]] * 14 + [[parked]] * 86
    assert alerts(watch(road, frames)) == [("stalled", 10)]


def test_number_jumps_to_a_passing_car(road):
    """The parked car gets a new number a moment later."""
    passing = [track(1, [460 + 12 * i, 160, 540 + 12 * i, 215]) for i in range(45)]
    parked = track(2, STANDING)
    frames = [[track(1, STANDING)]] * 200 + [[car] for car in passing[:5]]
    frames += [[car, parked] for car in passing[5:]] + [[parked]] * 155
    assert alerts(watch(road, frames)) == [("stalled", 10)]


def test_stalled_truck_changes_its_box(road):
    """New numbers, another type, with and without the trailer, and hidden for 5 s."""
    frames = []
    for i in range(600):
        box = [400, 150, 460, 200] if i // 70 % 2 else [400, 150, 620, 210]
        truck = track(1 + i // 100, box, "truck" if i // 50 % 2 else "car")
        frames.append([] if 300 <= i < 350 else [truck])
    assert kinds(watch(road, frames)) == ["zone_enter", "stalled"]


def test_person_next_to_a_stalled_car(road):
    events = watch(road, [[vehicle(300, 1, "person"), vehicle(500, 2)]] * 300)
    assert alerts(events) == [("intrusion", 1.5), ("stalled", 10)]
    assert road.alert == "intrusion"  # the more urgent one


def test_person_leaves(road):
    walk = [500] * 40 + list(range(500, 1200, 10))
    assert kinds(watch(road, [[vehicle(x, label="person")] for x in walk])) == [
        "zone_enter",
        "intrusion",
        "intrusion_clear",
        "zone_exit",
    ]


def test_queue_moves_up(road):
    """Every 20 s, all five cars drive on for 2 s, by the length of one car."""
    frames = []
    for i in range(1200):
        moved = 100 * (i // 200 + min(1, i % 200 / 20))
        frames.append([vehicle(moved - 100 * n, n) for n in range(5) if moved - 100 * n > 0])
    events = alerts(
        watch(Zone([(0, 100), (2000, 100), (2000, 300), (0, 300)], "road", None, 10), frames)
    )
    assert [kind for kind, _ in events if kind.startswith("congestion")] == ["congestion"]


def test_queue_is_one_alert(road):
    """Four cars stop one after the other. After 40 s, the first three drive on."""
    frames = []
    for i in range(900):
        x = [min(800 - 150 * n, 10 * (i - 30 * n)) for n in range(4)]
        if i > 400:
            x[:3] = [stop + 20 * (i - 400) for stop in x[:3]]
        frames.append([vehicle(x[n], n) for n in range(4) if x[n] > 0])
    events = watch(road, frames)
    (_, began), (_, ended), (_, stalled) = alerts(events)
    assert [kind for kind, _ in alerts(events)] == ["congestion", "congestion_clear", "stalled"]
    assert next(e for e in events if e.kind == "congestion").data["vehicles"] == 4
    assert (began, ended) == (17.6, 40)
    assert stalled == 50.1  # the fourth car, once the queue has been gone for 10 s
