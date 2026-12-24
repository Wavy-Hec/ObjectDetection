"""Zones: who is inside, and for how long."""

import numpy as np
import pytest

from flowcount.analytics import Zone
from flowcount.analytics.base import how_long
from flowcount.visualization import Canvas

SQUARE = [(100, 100), (300, 100), (300, 300), (100, 300)]


def _car(make_track, x, y=200.0, track_id=1, label="car"):
    """A car that touches the road at (x, y)."""
    return make_track(track_id, [x - 20, y - 40, x + 20, y], label)


def test_enter_exit_and_occupancy(make_track, make_ctx):
    zone = Zone(SQUARE, "z")
    assert zone.update(make_ctx([_car(make_track, 20)], frame_index=1, timestamp=0.0)) == []
    assert zone.inside == 0

    (entered,) = zone.update(make_ctx([_car(make_track, 200)], frame_index=2, timestamp=1.0))
    assert (entered.kind, entered.class_label) == ("zone_enter", "car")
    assert zone.inside == 1

    (left,) = zone.update(make_ctx([_car(make_track, 20)], frame_index=3, timestamp=5.0))
    assert (left.kind, left.data["dwell_s"]) == ("zone_exit", 4.0)
    assert zone.inside == 0


def test_it_is_the_wheels_that_count(make_track, make_ctx):
    """A tall truck in the next lane covers the zone in the picture, but isn't in it."""
    zone = Zone(SQUARE, "z")  # its lower edge is at y=300
    in_the_next_lane = make_track(1, [150, 100, 250, 340], "truck")
    assert zone.update(make_ctx([in_the_next_lane], frame_index=1)) == []
    in_the_zone = make_track(2, [150, 40, 250, 280], "truck")
    assert [e.kind for e in zone.update(make_ctx([in_the_zone], frame_index=2))] == ["zone_enter"]


def test_dwell_event_fires_past_threshold(make_track, make_ctx):
    zone = Zone(SQUARE, "z", dwell_alert_s=2.0)
    zone.update(make_ctx([make_track(1, [190, 190, 210, 210])], frame_index=1, timestamp=0.0))

    early = zone.update(
        make_ctx([make_track(1, [195, 195, 215, 215])], frame_index=2, timestamp=1.0)
    )
    assert not any(e.kind == "dwell" for e in early)

    late = zone.update(
        make_ctx([make_track(1, [195, 195, 215, 215])], frame_index=3, timestamp=2.5)
    )
    dwell = [e for e in late if e.kind == "dwell"]
    assert len(dwell) == 1
    assert dwell[0].data["zone"] == "z"


def test_dwell_fires_only_once(make_track, make_ctx):
    zone = Zone(SQUARE, "z", dwell_alert_s=1.0)
    zone.update(make_ctx([make_track(1, [190, 190, 210, 210])], frame_index=1, timestamp=0.0))
    first = zone.update(
        make_ctx([make_track(1, [190, 190, 210, 210])], frame_index=2, timestamp=2.0)
    )
    second = zone.update(
        make_ctx([make_track(1, [190, 190, 210, 210])], frame_index=3, timestamp=3.0)
    )
    assert sum(e.kind == "dwell" for e in first) == 1
    assert sum(e.kind == "dwell" for e in second) == 0


def test_class_filter_on_zone(make_track, make_ctx):
    zone = Zone(SQUARE, "z", classes={"person"})
    box = [190, 190, 210, 210]
    events = zone.update(make_ctx([make_track(1, box, "car"), make_track(2, box, "person")]))
    assert [(e.kind, e.class_label) for e in events] == [("zone_enter", "person")]


def test_dropped_detections_do_not_restart_the_visit(make_track, make_ctx):
    """A parked car the detector loses now and then must still trigger its dwell alert."""
    zone = Zone(SQUARE, "z", dwell_alert_s=5.0)
    events = []
    for i in range(1, 251):  # 10 s at 25 fps, one missed frame every 2 s
        tracks = [] if i % 50 == 0 else [_car(make_track, 200)]
        events += zone.update(make_ctx(tracks, frame_index=i, timestamp=i / 25))
    kinds = [e.kind for e in events]
    assert kinds == ["zone_enter", "dwell"]
    assert zone.inside == 1


def test_parking_on_the_edge_is_one_visit(make_track, make_ctx):
    zone = Zone(SQUARE, "z")  # left edge at x=100
    events = []
    for i in range(1, 101):
        x = 102 if i % 2 else 98  # the box trembles across the edge
        events += zone.update(make_ctx([_car(make_track, x)], frame_index=i, timestamp=i / 25))
    assert [e.kind for e in events] == ["zone_enter"]


def test_driving_along_the_edge_is_one_visit(make_track, make_ctx):
    zone, events = Zone(SQUARE, "z"), []  # left edge at x=100
    for i in range(1, 16):
        x = 102 if i % 2 else 98  # the box trembles across the edge
        events += zone.update(make_ctx([_car(make_track, x, y=120 + 10 * i)], i, i / 25))
    assert [e.kind for e in events] == ["zone_enter"]


def test_vanished_car_leaves_when_it_was_last_seen(make_track, make_ctx):
    zone = Zone(SQUARE, "z", grace_frames=10)
    zone.update(make_ctx([_car(make_track, 200)], frame_index=1, timestamp=1.0))
    zone.update(make_ctx([_car(make_track, 200)], frame_index=2, timestamp=5.0))
    events = []
    for i in range(3, 20):
        events += zone.update(make_ctx([], frame_index=i, timestamp=5.0 + i))
    assert [e.kind for e in events] == ["zone_exit"]
    assert events[0].data["dwell_s"] == 4.0  # 1.0 -> 5.0, not until the grace ran out
    assert events[0].class_label == "car"  # known even though the track is gone
    assert zone.inside == 0


def test_a_parked_car_that_comes_back_with_a_new_number_is_the_same_visit(make_track, make_ctx):
    """A truck drives past in front of it, and the tracker loses it."""
    zone = Zone(SQUARE, "z", dwell_alert_s=20)
    events = []
    for second in range(60):
        number = 1 if second < 15 else 2
        tracks = [] if second == 15 else [_car(make_track, 200, track_id=number)]
        events += zone.update(make_ctx(tracks, frame_index=second, timestamp=float(second)))
    events += zone.finish()
    assert [(e.kind, e.track_id) for e in events] == [
        ("zone_enter", 1),
        ("dwell", 1),
        ("zone_exit", 1),
    ]
    assert events[-1].data["dwell_s"] == 59
    assert zone.visits == 1


@pytest.mark.parametrize(
    ("stood", "hidden", "kinds"),
    [
        (60, 8, ["zone_enter", "zone_exit"]),  # a parked car, with a bus in front of it
        (4, 3, ["zone_enter", "zone_exit"]),
        (4, 8, ["zone_enter", "zone_exit"] * 2),  # not there for long: it has probably left
        (60, 12, ["zone_enter", "zone_exit"] * 2),
    ],
)
def test_a_parked_car_may_be_hidden_for_a_while(make_track, make_ctx, stood, hidden, kinds):
    zone, events = Zone(SQUARE, "z"), []
    for i in range(10 * (stood + hidden + 5)):  # at 10 frames a second
        number = 1 if i < 10 * stood else 2
        is_hidden = 10 * stood <= i < 10 * (stood + hidden)
        tracks = [] if is_hidden else [_car(make_track, 200, track_id=number)]
        events += zone.update(make_ctx(tracks, frame_index=i, timestamp=i / 10))
    events += zone.finish()
    assert [e.kind for e in events] == kinds


def test_a_parked_car_whose_lower_half_is_hidden_has_not_left(make_track, make_ctx):
    """A truck passes in front. What is left of the box ends above the zone."""
    zone, events = Zone(SQUARE, "z"), []  # its upper edge is at y=100
    whole, upper_half = [180, 70, 240, 120], [180, 70, 240, 92]
    for i in range(100):
        car = make_track(1, upper_half if 50 <= i < 60 else whole, "car")
        if i == 59:  # not detected; the tracker expects the box to go on shrinking
            car.bbox, car.time_since_update = [180, 60, 240, 70], 1
        events += zone.update(make_ctx([car], i, i / 10))
    assert [e.kind for e in events] == ["zone_enter"]


def test_a_parked_car_that_was_nearly_hidden_is_still_the_same(make_track, make_ctx):
    """First only a slice of it can be seen, then nothing. Then it is back, with a new number."""
    zone, events = Zone(SQUARE, "z"), []
    for i in range(300):
        box = [150, 150, 170, 200] if 100 <= i < 105 else [150, 150, 240, 200]
        tracks = [] if 105 <= i < 160 else [make_track(1 if i < 110 else 2, box, "car")]
        events += zone.update(make_ctx(tracks, i, i / 10))
    assert [e.kind for e in events] == ["zone_enter"]


def test_a_wider_box_that_trembles_into_the_zone_did_not_drive_in(make_track, make_ctx):
    """The second box goes around the trailer as well, and its lower edge is on the zone's edge."""
    zone, truck = Zone(SQUARE, "z"), make_track(1, [150, 200, 220, 290], "truck")
    zone.update(make_ctx([truck], 1))
    for i, lower_edge in enumerate([304, 303, 299, 303], 2):
        both = make_track(2, [150, 190, 290, lower_edge], "truck")
        zone.update(make_ctx([truck, both], i))
    assert (zone.visits, zone.inside) == (1, 1)


def test_the_driver_who_gets_out_is_not_the_truck(make_track, make_ctx):
    zone, truck = Zone(SQUARE, "z"), make_track(1, [150, 150, 250, 220], "truck")
    zone.update(make_ctx([truck], 1))
    zone.update(make_ctx([truck, make_track(2, [160, 180, 180, 225], "person")], 2))
    assert zone.inside == 2


def test_a_car_that_was_moving_has_left_when_it_is_gone(make_track, make_ctx):
    zone, events = Zone(SQUARE, "z"), []
    for i in range(100):
        tracks = [_car(make_track, 110 + 4 * i)] if i < 40 else []  # up to x=266
        events += zone.update(make_ctx(tracks, frame_index=i, timestamp=i / 10))
        if events and events[-1].kind == "zone_exit":
            break
    assert i == 39 + 31  # after the 30 frames of grace, and no later


def test_a_parked_car_with_a_new_number_leaves_when_it_drives_off(make_track, make_ctx):
    zone, events = Zone(SQUARE, "z"), []
    for i in range(300):
        x = 200 if i < 200 else 200 - 5 * (i - 200)  # it drives off after 200 frames
        events += zone.update(
            make_ctx([_car(make_track, x, track_id=1 if i < 100 else 2)], i, i / 10)
        )
        if x <= 60:
            break
    assert [e.kind for e in events] == ["zone_enter", "zone_exit"]
    assert zone.inside == 0


def test_a_second_car_next_to_a_parked_one_is_a_visit_of_its_own(make_track, make_ctx):
    zone, parked = Zone(SQUARE, "z"), _car(make_track, 110)
    zone.update(make_ctx([parked], frame_index=1, timestamp=1.0))
    for i, x in enumerate([60, 80, 100, 120], 2):  # it drives in behind the first
        zone.update(make_ctx([parked, _car(make_track, x, track_id=2)], i, float(i)))
    assert zone.inside == 2
    assert zone.longest_stay == 4.0  # the first one's
    zone.update(make_ctx([_car(make_track, 250, track_id=3)], frame_index=6))  # somewhere else
    assert zone.inside == 3


def test_two_cars_that_are_there_from_the_start_are_two_visits(make_track, make_ctx):
    zone = Zone(SQUARE, "z")
    zone.update(make_ctx([_car(make_track, 150), _car(make_track, 160, track_id=2)]))
    assert zone.inside == 2


def test_a_second_box_on_a_parked_truck_is_not_another_visit(make_track, make_ctx):
    """YOLO sees a parked truck and its trailer as one vehicle, then as two, then as one again."""
    zone, events = Zone(SQUARE, "z", dwell_alert_s=20), []
    truck, trailer = [150, 150, 210, 200], [175, 145, 240, 195]
    for second in range(60):
        tracks = []
        if second < 25:
            tracks.append(make_track(1, truck, "truck"))
        if 10 <= second < 40:
            tracks.append(make_track(2, trailer, "truck"))
        if second >= 39:
            tracks.append(make_track(3, truck, "truck"))
        events += zone.update(make_ctx(tracks, frame_index=5 * second, timestamp=float(second)))
        assert zone.inside == 1
    events += zone.finish()
    assert [(e.kind, e.track_id) for e in events] == [
        ("zone_enter", 1),
        ("dwell", 1),
        ("zone_exit", 1),
    ]
    assert events[-1].data["dwell_s"] == 59


def test_a_truck_is_still_there_when_only_its_second_box_leaves(make_track, make_ctx):
    zone, truck = Zone(SQUARE, "z"), make_track(1, [150, 150, 210, 200], "truck")
    zone.update(make_ctx([truck], 1))
    for i, x in enumerate([175, 320], 2):  # the right edge of the zone is at x=300
        second = make_track(2, [x, 150, x + 60, 200], "truck")
        assert zone.update(make_ctx([truck, second], i)) == []
    assert (zone.visits, zone.inside) == (1, 1)


def test_a_car_still_parked_at_the_end_gets_its_exit(make_track, make_ctx):
    zone = Zone(SQUARE, "z")
    zone.update(make_ctx([_car(make_track, 200)], frame_index=1, timestamp=2.0))
    zone.update(make_ctx([_car(make_track, 200)], frame_index=2, timestamp=9.5))
    (event,) = zone.finish()
    assert (event.kind, event.class_label, event.data["dwell_s"]) == ("zone_exit", "car", 7.5)
    assert zone.finish() == []


def test_a_zone_turns_red_while_somebody_stays_too_long(make_track, make_ctx):
    zone = Zone(SQUARE, "z", dwell_alert_s=5.0)

    def is_red():
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        zone.draw(Canvas(frame))
        blue, _, red = frame[250, 200]
        return bool(red > blue)

    zone.update(make_ctx([_car(make_track, 200)], frame_index=1, timestamp=0.0))
    zone.update(make_ctx([_car(make_track, 200)], frame_index=2, timestamp=4.0))
    assert zone.longest_stay == 4.0
    assert not is_red()
    zone.update(make_ctx([_car(make_track, 200)], frame_index=3, timestamp=6.0))
    assert is_red()
    zone.update(make_ctx([_car(make_track, 20)], frame_index=4, timestamp=7.0))  # it drives off
    assert zone.longest_stay == 0.0
    assert not is_red()


@pytest.mark.parametrize(
    ("seconds", "words"), [(4.4, "4 s"), (99, "99 s"), (100, "1:40 min"), (3605, "60:05 min")]
)
def test_long_stays_are_given_in_minutes(seconds, words):
    assert how_long(seconds) == words


def test_the_longest_stay_is_reported_not_the_last(make_track, make_ctx):
    zone = Zone(SQUARE, "z")
    for i, (x, seconds) in enumerate([(200, 0.0), (10, 8.0), (200, 10.0), (10, 13.0)], 1):
        zone.update(make_ctx([_car(make_track, x)], i, seconds))  # in, out, in, out
    assert zone.report().split() == ["z", "2", "visits,", "longest", "8", "s"]


def test_the_report_includes_whoever_is_still_inside(make_track, make_ctx):
    """Also before finish(): somebody who uses this from Python may not call it."""
    zone = Zone(SQUARE, "z")
    for i in range(1, 4):
        zone.update(make_ctx([_car(make_track, 200)], i, 10.0 * i))
    assert zone.report().split() == ["z", "1", "visit,", "longest", "20", "s"]


def test_events_carry_the_time_they_happened(make_track, make_ctx):
    zone, events = Zone(SQUARE, "z", dwell_alert_s=5), []
    for i, (x, seconds) in enumerate([(200, 1.0), (200, 7.0), (10, 9.0)], 1):
        events += zone.update(make_ctx([_car(make_track, x)], i, seconds))
    assert [(e.kind, e.timestamp) for e in events] == [
        ("zone_enter", 1.0),
        ("dwell", 7.0),
        ("zone_exit", 9.0),
    ]


@pytest.mark.parametrize("jump", [-86400, 86400])
def test_setting_the_computers_clock_is_not_a_stay(make_track, make_ctx, jump):
    zone, events = Zone(SQUARE, "z", dwell_alert_s=60), []
    for i in range(50):
        seconds = 1e9 + i + (jump if i >= 10 else 0)
        events += zone.update(make_ctx([_car(make_track, 200)], i, seconds))
    assert [e.kind for e in events] == ["zone_enter"]
    assert zone.longest_stay == 48  # all but the second in which the clock was set


def _watch(zone, make_ctx, frames):
    events = []
    for i, tracks in enumerate(frames):
        events += zone.update(make_ctx(tracks, i, i / 10))
    return [e.kind for e in events]


# Two cars in a row, seen along the street: more than half of one box lies in the other.
FRONT, BEHIND = [150, 150, 250, 250], [170, 120, 250, 200]


def test_cars_parked_in_a_row_keep_their_own_visits(make_track, make_ctx):
    """Something hides the second for a while, and it comes back with a new number."""
    zone, frames = Zone(SQUARE, "z"), []
    for i in range(300):
        frames.append([make_track(1, FRONT, "car")])
        if not 100 <= i < 150:
            frames[-1].append(make_track(2 if i < 100 else 3, BEHIND, "car"))
    assert _watch(zone, make_ctx, frames) == ["zone_enter"] * 2
    assert zone.inside == 2


def test_a_second_parked_car_that_is_found_later_is_a_visit_of_its_own(make_track, make_ctx):
    zone, first = Zone(SQUARE, "z"), make_track(1, FRONT, "car")
    _watch(zone, make_ctx, [[first]] * 10 + [[first, make_track(2, BEHIND, "car")]] * 10)
    assert zone.inside == 2


def test_a_parked_car_that_comes_back_half_hidden_is_the_same_visit(make_track, make_ctx):
    """Its number is new, and at first only its roof can be seen: that box ends above the zone."""
    zone, whole, roof = Zone(SQUARE, "z"), [180, 70, 240, 120], [180, 70, 240, 92]
    frames = [[make_track(1, whole)]] * 100 + [[]] * 40
    frames += [[make_track(2, roof)]] * 5 + [[make_track(2, whole)]] * 100
    assert _watch(zone, make_ctx, frames) == ["zone_enter"]


def test_a_new_number_on_the_way_through_is_the_same_visit(make_track, make_ctx):
    """A lamp post hides it for two frames."""
    zone, frames = Zone(SQUARE, "z"), []
    for i in range(40):
        x = 60 + 8 * i
        car = make_track(1 if i < 16 else 2, [x - 30, 160, x + 30, 200])
        frames.append([] if i in (16, 17) else [car])
    assert _watch(zone, make_ctx, frames + [[]] * 40) == ["zone_enter", "zone_exit"]


def test_a_truck_that_drives_away_from_the_camera_has_left(make_track, make_ctx):
    """The camera is as high as the truck, so every box lies inside the one before."""
    zone = Zone([(440, 650), (840, 650), (740, 475), (540, 475)], "z")  # 10 to 20 m away
    frames = []
    for i in range(100):
        away = 9 + 0.4 * i  # meters
        half = 1250 / away
        box = [640 - half, 300, 640 + half, 300 + 3500 / away]
        frames.append([make_track(1, box, "truck")])
    assert _watch(zone, make_ctx, frames) == ["zone_enter", "zone_exit"]
    assert zone.longest_visit_s < 5  # by eye 2.4: it has to move a little further first


def test_a_vehicle_that_is_only_expected_in_the_zone_is_not_inside(make_track, make_ctx):
    """A truck is hidden while it drives past, and the tracker's guess drifts into the zone."""
    zone, frames = Zone(SQUARE, "z"), []
    for i in range(10):
        x = 20 + 15 * i
        frames.append([make_track(1, [x, 160, x + 60, 200], "truck", time_since_update=i)])
    assert _watch(zone, make_ctx, frames) == []
