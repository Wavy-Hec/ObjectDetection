"""Counting what crosses a line."""

import pytest

from flowcount.analytics import LineCrossingCounter
from flowcount.layout import Layout


def test_counts_a_crossing(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100), name="L")
    # frame 1: above the line (center y=50)
    counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    # frame 2: below the line (center y=150) -> crossed
    events = counter.update(make_ctx([make_track(1, [40, 140, 60, 160])], frame_index=2))
    assert len(events) == 1
    assert events[0].kind == "line_cross"
    assert counter.total_in + counter.total_out == 1


def test_no_crossing_when_moving_parallel(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100))
    counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    events = counter.update(make_ctx([make_track(1, [80, 40, 100, 60])], frame_index=2))
    assert events == []
    assert counter.total_in == 0 and counter.total_out == 0


def test_direction_in_then_out(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100))
    counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))  # above
    counter.update(make_ctx([make_track(1, [40, 140, 60, 160])], frame_index=2))  # below -> in
    assert counter.total_in == 1 and counter.total_out == 0
    counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=3))  # above -> out
    assert counter.total_out == 1


def test_class_filter(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100), classes={"person"})
    above, below = [40, 40, 60, 60], [40, 140, 60, 160]
    counter.update(make_ctx([make_track(1, above, "car"), make_track(2, above, "person")], 1))
    events = counter.update(
        make_ctx([make_track(1, below, "car"), make_track(2, below, "person")], 2)
    )
    assert [e.class_label for e in events] == ["person"]


def test_counts_per_class(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100))
    counter.update(make_ctx([make_track(5, [40, 40, 60, 60], "person")], frame_index=1))
    counter.update(make_ctx([make_track(5, [40, 140, 60, 160], "person")], frame_index=2))
    assert counter.counts["in"]["person"] == 1


def test_wrong_way_event_on_unexpected_direction(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100), name="L", expected_direction="in")
    # Crossing top->bottom is "in" for this line: expected, no alert.
    counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    events = counter.update(make_ctx([make_track(1, [40, 140, 60, 160])], frame_index=2))
    assert [e.kind for e in events] == ["line_cross"]

    # Crossing back (an "out") violates expected_direction -> wrong_way fires.
    events = counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=3))
    assert [e.kind for e in events] == ["line_cross", "wrong_way"]
    assert events[1].data["direction"] == "out"


def test_no_wrong_way_without_expectation(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100))
    counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    counter.update(make_ctx([make_track(1, [40, 140, 60, 160])], frame_index=2))
    events = counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=3))
    assert all(e.kind == "line_cross" for e in events)


def test_crossing_survives_short_dropout(make_track, make_ctx):
    """A track that vanishes for a couple of frames mid-crossing still counts."""
    counter = LineCrossingCounter((0, 100), (200, 100))
    counter.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    counter.update(make_ctx([], frame_index=2))  # dropout
    counter.update(make_ctx([], frame_index=3))  # dropout
    events = counter.update(make_ctx([make_track(1, [40, 140, 60, 160])], frame_index=4))
    assert len(events) == 1


def _drive(counter, make_track, make_ctx, ys, half=20):
    """Feed one car (a 2*half px box) whose center is at x=100 and each y in ``ys``."""
    events = []
    for i, y in enumerate(ys, 1):
        box = [100 - half, y - half, 100 + half, y + half]
        events += counter.update(make_ctx([make_track(1, box, "car")], frame_index=i))
    return events


def test_car_waiting_on_the_line_is_counted_once(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100), expected_direction="in")
    arriving = [40, 60, 80, 95]
    waiting = [100 + (2 if i % 2 else -2) for i in range(300)]  # the box trembles by 2 px
    leaving = [105, 120, 140]
    events = _drive(counter, make_track, make_ctx, arriving + waiting + leaving)
    assert [e.kind for e in events] == ["line_cross"]  # one count, no wrong-way alarms
    assert (counter.total_in, counter.total_out) == (1, 0)


def test_a_waiting_car_that_is_half_hidden_is_counted_once(make_track, make_ctx):
    """Something in front of it makes its box jump by a third of its size, again and again."""
    counter = LineCrossingCounter((0, 100), (200, 100), expected_direction="in")
    jumping = [107 if i % 20 < 10 else 94 for i in range(300)]
    events = _drive(counter, make_track, make_ctx, [40, 70, *jumping, 130, 160])
    assert [e.kind for e in events] == ["line_cross"]
    assert (counter.total_in, counter.total_out) == (1, 0)


def test_center_landing_exactly_on_the_line_keeps_its_direction(make_track, make_ctx):
    up = LineCrossingCounter((0, 100), (200, 100))
    _drive(up, make_track, make_ctx, [130, 100, 70])
    assert (up.total_in, up.total_out) == (0, 1)

    down = LineCrossingCounter((0, 100), (200, 100))
    _drive(down, make_track, make_ctx, [70, 100, 130])
    assert (down.total_in, down.total_out) == (1, 0)


def test_u_turn_counts_once_each_way(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100))
    _drive(counter, make_track, make_ctx, [60, 90, 120, 150, 120, 90, 60])
    assert (counter.total_in, counter.total_out) == (1, 1)


def test_driving_around_the_end_of_the_line_is_not_a_crossing(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (50, 100))  # the car passes at x=100
    assert _drive(counter, make_track, make_ctx, [60, 90, 120, 150]) == []


def test_crossing_while_hidden_still_counts(make_track, make_ctx):
    """The tracker can bring a car back after up to 30 hidden frames (max_age)."""
    counter = LineCrossingCounter((0, 100), (200, 100))
    counter.update(make_ctx([make_track(1, [80, 40, 120, 80], "car")], frame_index=1))
    for i in range(2, 27):  # 25 frames behind a lamp post
        counter.update(make_ctx([], frame_index=i))
    events = counter.update(make_ctx([make_track(1, [80, 130, 120, 170], "car")], frame_index=27))
    assert [e.data["direction"] for e in events] == ["in"]


def test_a_car_hidden_for_very_long_is_not_counted_again(make_track, make_ctx):
    """The tracker may be told to remember vehicles for longer than a line normally does."""
    layout = Layout.from_dict({"frame": [200, 200], "lines": [{"points": [[0, 100], [200, 100]]}]})
    (counter,) = layout.analyzers(grace_frames=500)
    _drive(counter, make_track, make_ctx, [60, 90, 120, 150])
    for i in range(5, 405):
        counter.update(make_ctx([], frame_index=i))
    back = make_track(1, [80, 130, 120, 170], "car")
    back.history, back.age = [(100.0, 60.0), (100.0, 150.0)], 405
    counter.update(make_ctx([back], frame_index=406))
    assert (counter.total_in, counter.total_out) == (1, 0)


@pytest.mark.parametrize(
    ("ys", "counts"),
    [
        ([98, 110, 130], (1, 0)),  # picked up 2 px before the line
        ([102, 90, 70], (0, 1)),
        ([100, 110, 130], (0, 0)),  # right on it: nobody knows where it came from
        ([60, 80, 103], (0, 0)),  # not clearly past it: a tenth of the 40 px box is needed
        ([60, 80, 104], (1, 0)),
    ],
)
def test_close_to_the_line(make_track, make_ctx, ys, counts):
    counter = LineCrossingCounter((0, 100), (200, 100))
    _drive(counter, make_track, make_ctx, ys)
    assert (counter.total_in, counter.total_out) == counts


def test_distances_are_in_pixels_wherever_the_line_is(make_track):
    line = LineCrossingCounter((30, 40), (110, 100))  # 100 px long
    assert line.signed_distance((24, 48)) == pytest.approx(10)
    assert line._reach(make_track(1, [0, 0, 20, 10])) == pytest.approx(10)


def test_crossing_made_before_the_track_was_confirmed_counts(make_track, make_ctx):
    """The tracker shows a vehicle only after a few detections; it may have crossed by then."""
    counter = LineCrossingCounter((0, 100), (200, 100))
    counter.update(make_ctx([], frame_index=1))
    late = make_track(1, [80, 110, 120, 150], "car")
    late.history, late.age = [(100.0, 80.0), (100.0, 105.0), (100.0, 130.0)], 2
    counter.update(make_ctx([late], frame_index=4))
    assert (counter.total_in, counter.total_out) == (1, 0)


def test_new_line_ignores_what_happened_before_it_was_drawn(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100))
    old = make_track(1, [80, 110, 120, 150], "car")
    old.history, old.age = [(100.0, 20.0), (100.0, 130.0)], 40
    counter.update(make_ctx([old], frame_index=500))  # first frame this line has seen
    assert (counter.total_in, counter.total_out) == (0, 0)


def test_line_needs_two_different_points():
    with pytest.raises(ValueError, match="two different points"):
        LineCrossingCounter((50, 50), (50, 50))


def test_the_margin_goes_by_the_shorter_side_of_the_box(make_track, make_ctx):
    """A long truck must not have to drive on for meters before it counts."""
    counter = LineCrossingCounter((0, 100), (400, 100))
    for i, y in enumerate([80, 110], 1):
        counter.update(make_ctx([make_track(1, [50, y - 20, 350, y + 20], "truck")], i))
    assert counter.total_in == 1  # 10 px past the line: enough for a height of 40


def test_the_table_has_every_number_in_its_own_column(make_track, make_ctx):
    counter = LineCrossingCounter((0, 100), (200, 100), name="north")
    _drive(counter, make_track, make_ctx, [60, 140])  # one car, inwards
    rows = [line.split() for line in counter.report().splitlines()]
    assert rows == [["north", "in", "out"], ["car", "1", "0"], ["total", "1", "0"]]


def test_the_line_on_the_video_shows_the_totals_and_the_alert(make_track, make_ctx):
    class Drawn:
        def count_line(self, p1, p2, *shown):
            self.shown = shown

    counter, canvas = LineCrossingCounter((0, 100), (200, 100), "north"), Drawn()
    counter.expected_direction = "out"
    _drive(counter, make_track, make_ctx, [60, 140])  # inwards: the wrong way
    counter.draw(canvas)
    assert canvas.shown == ("north", 1, 0, True)
    counter.update(make_ctx([], frame_index=3 + counter.ALERT_FLASH_FRAMES))
    counter.draw(canvas)
    assert canvas.shown == ("north", 1, 0, False)  # yellow again


def test_a_vehicle_that_is_gone_is_forgotten(make_track, make_ctx):
    """Or a camera that runs for months would fill the memory."""
    counter = LineCrossingCounter((0, 100), (200, 100))
    _drive(counter, make_track, make_ctx, [60, 140])
    counter.update(make_ctx([], frame_index=3 + counter.FORGET_AFTER_FRAMES))
    assert not (counter._last_seen or counter._last_clear or counter._counted)


def test_a_waiting_bus_seen_from_the_side_is_counted_once(make_track, make_ctx):
    """People walking past hide one end of it, and its box jumps by a quarter of its length."""
    counter = LineCrossingCounter((300, 0), (300, 400))
    whole, half_hidden = [150, 100, 460, 160], [150, 100, 310, 160]
    for i, box in enumerate([[400, 100, 710, 160], whole, half_hidden] + [whole, half_hidden] * 9):
        counter.update(make_ctx([make_track(1, box, "bus")], i))
    assert counter.total_in + counter.total_out == 1


def test_a_truck_that_drives_in_and_out_again_is_counted_both_ways(make_track, make_ctx):
    """On its way back its upper edge stays above the line until it is out of the picture."""
    counter = LineCrossingCounter((0, 400), (1280, 400))
    near, far = [350, 250, 930, 720], [600, 300, 680, 390]
    way = [[a + (b - a) * i / 10 for a, b in zip(near, far, strict=True)] for i in range(11)]
    for i, box in enumerate(way + way[::-1]):
        counter.update(make_ctx([make_track(1, box, "truck")], i))
    assert (counter.total_out, counter.total_in) == (1, 1)
