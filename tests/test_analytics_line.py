"""Counting vehicles that cross a line."""

import pytest
from helpers import kinds, track, watch

from flowcount.analytics import LineCrossingCounter
from flowcount.layout import Layout


def line_at_100(**options):
    """From left to right, so "in" is down."""
    return LineCrossingCounter((0, 100), (200, 100), **options)


def drive(counter, ys):
    """A 40x40 px car with its center at x=100 and at each of these y in turn."""
    return watch(counter, [[track(1, [80, y - 20, 120, y + 20])] for y in ys])


def totals(counter):
    return counter.total_in, counter.total_out


def test_u_turn_counts_once_each_way():
    counter = line_at_100()
    events = drive(counter, [60, 90, 120, 150, 120, 90, 60])
    assert [(e.kind, e.data["direction"]) for e in events] == [
        ("line_cross", "in"),
        ("line_cross", "out"),
    ]
    assert counter.counts == {"in": {"car": 1}, "out": {"car": 1}}
    assert "wrong way" not in counter.report()  # no direction is expected


def test_wrong_way():
    events = drive(line_at_100(expected_direction="in"), [60, 140, 60])
    assert kinds(events) == ["line_cross", "line_cross", "wrong_way"]


def test_class_filter():
    counter = line_at_100(classes={"person"})
    above, below = [40, 40, 60, 60], [40, 140, 60, 160]
    watch(counter, [[track(1, box, "car"), track(2, box, "person")] for box in (above, below)])
    assert counter.counts["in"] == {"person": 1}


@pytest.mark.parametrize(
    ("ys", "counts"),
    [
        ([98, 110, 130], (1, 0)),  # first seen 2 px before the line
        ([102, 90, 70], (0, 1)),
        ([100, 110, 130], (0, 0)),  # first seen exactly on it, so its origin is unknown
        ([130, 100, 70], (0, 1)),
        ([60, 80, 103], (0, 0)),  # the margin is a tenth of the 40 px box
        ([60, 80, 104], (1, 0)),
    ],
)
def test_close_to_the_line(ys, counts):
    counter = line_at_100()
    drive(counter, ys)
    assert totals(counter) == counts


def test_margin_for_a_long_truck():
    counter = LineCrossingCounter((0, 100), (400, 100))
    watch(counter, [[track(1, [50, y - 20, 350, y + 20], "truck")] for y in (80, 110)])
    assert counter.total_in == 1  # 10 px past the line is enough for a box of 300x40


def test_distance_to_a_diagonal_line():
    line = LineCrossingCounter((30, 40), (110, 100))  # 100 px long
    assert line.signed_distance((24, 48)) == pytest.approx(10)
    assert line._reach(track(1, [0, 0, 20, 10])) == pytest.approx(10)


def test_driving_around_the_end_of_the_line():
    counter = LineCrossingCounter((0, 100), (50, 100))  # the car passes at x=100
    assert drive(counter, [60, 90, 120, 150]) == []


def test_jittering_car_waits_on_the_line():
    waiting = [102, 98] * 150
    events = drive(line_at_100(expected_direction="in"), [40, 60, 80, *waiting, 105, 120, 140])
    assert kinds(events) == ["line_cross"]


def test_half_hidden_car_waits_on_the_line():
    """Something in front of it makes its box jump by a third of its size, again and again."""
    jumping = [107 if i % 20 < 10 else 94 for i in range(300)]
    events = drive(line_at_100(expected_direction="in"), [40, 70, *jumping, 130, 160])
    assert kinds(events) == ["line_cross"]


def test_visible_part_is_across_the_line():
    """The car has stopped just past the line, and now and then only its roof can be seen."""
    counter = line_at_100()
    whole, roof = track(1, [80, 85, 120, 125]), track(1, [80, 85, 120, 98])
    watch(counter, [[track(1, [80, 40, 120, 80])]] + [[whole], [roof]] * 10)
    assert totals(counter) == (1, 0)


def test_truck_drives_in_and_out_again():
    """On its way back, its box still reaches over the line when it leaves the frame."""
    counter = LineCrossingCounter((0, 400), (1280, 400))
    near, far = [350, 250, 930, 720], [600, 300, 680, 390]
    way = [[a + (b - a) * i / 10 for a, b in zip(near, far, strict=True)] for i in range(11)]
    watch(counter, [[track(1, box, "truck")] for box in way + way[::-1]])
    assert totals(counter) == (1, 1)


def test_crossing_while_hidden():
    before, after = track(1, [80, 40, 120, 80]), track(1, [80, 130, 120, 170])
    assert kinds(watch(line_at_100(), [[before]] + [[]] * 25 + [[after]])) == ["line_cross"]


@pytest.mark.parametrize(("age", "count"), [(2, 1), (40, 0)])
def test_crossing_before_the_first_sighting(age, count):
    """It counts if the track was not confirmed yet, but not if the line is new."""
    late = track(1, [80, 110, 120, 150], age=age, history=[(100, 80), (100, 130)])
    counter = line_at_100()
    watch(counter, [[], [], [late]])
    assert counter.total_in == count


def test_car_hidden_for_a_long_max_age():
    layout = Layout.from_dict({"frame": [200, 200], "lines": [{"points": [[0, 100], [200, 100]]}]})
    (counter,) = layout.analyzers(grace_frames=500)
    here = [80, 130, 120, 170]
    back = track(1, here, age=403, history=[(100, 60), (100, 150)])
    watch(counter, [[track(1, [80, 40, 120, 80])], [track(1, here)]] + [[]] * 401 + [[back]])
    assert totals(counter) == (1, 0)


def test_old_vehicles_are_forgotten():
    """So that memory use stays constant on a camera."""
    counter = line_at_100()
    drive(counter, [60, 140])
    watch(counter, [[]] * (3 + counter.FORGET_AFTER_FRAMES))
    assert not (counter._last_seen or counter._last_clear or counter._counted)


def test_line_needs_two_different_points():
    with pytest.raises(ValueError, match="two different points"):
        LineCrossingCounter((50, 50), (50, 50))


def test_report():
    counter = line_at_100(name="north", expected_direction="out")
    drive(counter, [60, 140])
    assert [line.split() for line in counter.report().splitlines()] == [
        ["north", "in", "out"],
        ["car", "1", "0"],
        ["total", "1", "0"],
        ["wrong", "way", "1"],
    ]


def test_line_turns_red_for_a_moment():
    class FakeCanvas:
        def count_line(self, p1, p2, *shown):
            self.shown = shown

    counter, canvas = line_at_100(name="north", expected_direction="out"), FakeCanvas()
    drive(counter, [60, 140])
    counter.draw(canvas)
    assert canvas.shown == ("north", 1, 0, True)
    watch(counter, [[]] * (3 + counter.ALERT_FLASH_FRAMES))
    counter.draw(canvas)
    assert canvas.shown == ("north", 1, 0, False)
