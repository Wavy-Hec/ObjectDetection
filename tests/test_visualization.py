"""What is drawn on the video. Mostly: it stays readable, and never crashes."""

import cv2
import numpy as np
import pytest

from flowcount.detector import Detection
from flowcount.tracker import Track
from flowcount.visualization import BLUE, INK, RED, WHITE, YELLOW, Canvas, inward_angle


def road(width=1280, height=720):
    return Canvas(np.full((height, width, 3), 90, dtype=np.uint8))


def where(canvas, color):
    """The smallest box around everything of this color: x, y, width, height."""
    same = np.abs(canvas.frame.astype(int) - color).max(axis=2) < 12
    return cv2.boundingRect(same.astype(np.uint8))


def has(canvas, color):
    return where(canvas, color)[2] > 0


def draw_vehicles(canvas, tracks, marks=None, show_trails=False, show_speed=False):
    canvas.boxes(tracks, marks, show_trails)
    canvas.names(tracks, marks, show_speed)


def track(track_id=1, box=(400, 300, 520, 380), history=()):
    return Track(track_id, list(box), "car", 0.9, 5, 5, 0, history=list(history))


def test_labels_grow_with_the_video():
    """On 4K the same label must take up about the same share of the picture as on 720p."""
    small, large = road(), road(3840, 2160)
    small.label("car 12", [(100, 100)])
    large.label("car 12", [(300, 300)])
    assert 2.7 < where(large, INK)[3] / where(small, INK)[3] < 3.3


@pytest.mark.parametrize("corner", [(-50, -50), (5000, 5000), (1270, 2)])
def test_labels_are_moved_back_into_the_picture(corner):
    canvas = road()
    canvas.label("car 12", [corner])
    assert has(canvas, INK) and has(canvas, WHITE)


def test_a_label_takes_the_first_place_that_is_free():
    canvas = road()
    canvas.label("first", [(100, 100)])
    canvas.label("second", [(110, 105), (400, 400)], INK, YELLOW)
    assert where(canvas, YELLOW)[:2] == (400, 400)
    canvas.label("below the first", [(100, 160), (700, 400)], INK, BLUE)
    assert where(canvas, BLUE)[:2] == (100, 160)
    canvas.label("third", [(110, 105)], WHITE, RED, required=False)
    assert not has(canvas, RED)  # no room, and not important enough


def test_color_says_what_happened():
    for mark, color in ((None, WHITE), ("counted", YELLOW), ("wrong_way", RED)):
        canvas = road()
        draw_vehicles(canvas, [track()], {1: mark} if mark else None)
        assert has(canvas, color)
        assert has(canvas, YELLOW) == (mark == "counted")
        assert has(canvas, RED) == (mark == "wrong_way")


def test_labels_in_a_crowd_do_not_cover_each_other():
    crowd = [track(i, (400 + 6 * i, 300 + 2 * i, 480 + 6 * i, 360 + 2 * i)) for i in range(8)]
    nearest, all_of_them = road(), road()
    draw_vehicles(nearest, crowd[-1:])
    draw_vehicles(all_of_them, crowd)
    x, y, w, h = where(nearest, INK)
    label = (slice(y, y + h), slice(x, x + w))
    assert (all_of_them.frame[label] == nearest.frame[label]).all()  # intact


def test_far_away_vehicles_have_no_label_until_they_are_counted():
    far = track(box=(600, 100, 630, 122))
    canvas = road()
    draw_vehicles(canvas, [far])
    assert has(canvas, WHITE) and not has(canvas, INK)
    draw_vehicles(canvas, [far], {1: "counted"})
    assert has(canvas, INK)


def test_trails_are_drawn_on_request_and_not_for_parked_cars():
    parked = [(460 + i % 2, 340) for i in range(40)]
    moving = [(460 + 8 * i, 340) for i in range(40)]
    without, off, still, driving = road(), road(), road(), road()
    draw_vehicles(without, [track()])
    draw_vehicles(off, [track(history=moving)])
    draw_vehicles(still, [track(history=parked)], show_trails=True)
    draw_vehicles(driving, [track(history=moving)], show_trails=True)
    assert (off.frame == without.frame).all()
    assert (still.frame == without.frame).all()
    assert not (driving.frame == without.frame).all()


def test_speeds_are_written_on_the_labels_when_asked():
    without, with_speeds = road(), road()
    draw_vehicles(without, [track()])
    draw_vehicles(with_speeds, [track()], show_speed=True)
    assert where(with_speeds, INK)[2] > 1.5 * where(without, INK)[2]


@pytest.mark.parametrize(
    "line",
    [
        ((0, 360), (1280, 360)),  # right across
        ((640, 0), (640, 720)),  # from the very top
        ((385, 445), (612, 508)),  # short and slanted
        ((1270, 700), (1100, 10)),
    ],
)
def test_the_counts_are_visible_and_not_on_top_of_the_line(line):
    drawn = road()
    drawn.count_line(*line, "north", 12, 4)
    (label,) = drawn._labels
    x1, y1, x2, y2 = label
    assert x1 >= 0 and x2 <= 1280 and y1 >= 0 and y2 <= 720
    assert x2 - x1 > 150 and y2 - y1 > 18
    assert not cv2.clipLine((x1, y1, x2 - x1, y2 - y1), *line)[0]


def test_lines_and_their_alerts_can_be_told_apart():
    normal, alert = road(), road()
    normal.count_line((0, 300), (1280, 300), "line1", 1, 0)
    alert.count_line((0, 300), (1280, 300), "line1", 1, 0, alert=True)
    assert has(normal, YELLOW) and not has(normal, RED)
    assert has(alert, RED) and not has(alert, YELLOW)
    assert tuple(normal.frame[300, 900]) == YELLOW  # the line itself, far from its label
    assert tuple(alert.frame[300, 900]) == RED


@pytest.mark.parametrize("angle", [0, 180])
def test_the_tip_of_an_arrow_is_in_front(angle):
    canvas = road()
    canvas.label((angle,), [(100, 100)], size=60)
    x, y, w, h = where(canvas, WHITE)
    white = (canvas.frame[y : y + h, x : x + w] > 200).all(axis=2).sum(axis=1)  # in each row
    assert white[2] < white[-3] if angle == 0 else white[2] > white[-3]


@pytest.mark.parametrize(
    ("line", "angle"),
    [
        (((0, 9), (9, 9)), 180),  # from left to right, "in" is down
        (((9, 9), (0, 9)), 0),
        (((9, 9), (9, 0)), 90),  # upwards, "in" is to the right
        (((9, 0), (9, 9)), -90),
    ],
)
def test_the_arrow_points_to_the_in_side(line, angle):
    assert inward_angle(*line) == angle


def test_a_zone_is_tinted_inside_and_only_there():
    canvas = road()
    canvas.zone([(100, 100), (300, 100), (300, 300), (100, 300)], "z")
    assert has(canvas, BLUE)
    corners = [canvas.frame[y, x] for x in (110, 290) for y in (150, 290)]
    assert all((corner != 90).any() for corner in corners)
    assert (canvas.frame[250, 400] == 90).all()
    ((_, _, _, bottom),) = canvas._labels
    assert 80 < bottom <= 100  # just above the zone


def test_labels_of_lines_zones_and_vehicles_keep_clear_of_each_other():
    canvas = road()
    canvas.zone([(300, 200), (600, 200), (600, 400), (300, 400)], "shoulder   1 inside")
    canvas.count_line((590, 190), (800, 400), "eastbound", 12, 0)
    draw_vehicles(canvas, [track(1, (300, 205, 420, 300)), track(2, (560, 210, 660, 300))])
    boxes = canvas._labels
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_things_partly_or_fully_outside_the_picture_do_not_crash():
    canvas = road()
    draw_vehicles(canvas, [track(1, (-80, -40, 30, 50)), track(2, (1250, 700, 1400, 900))])
    draw_vehicles(canvas, [track(3, (-300, -300, -200, -200))], {3: "counted"})
    canvas.zone([(-200, 100), (200, 100), (200, 900)], "zone1")
    canvas.zone([(2000, 2000), (2100, 2000), (2100, 2100)], "far away")
    canvas.count_line((-100, 300), (3000, 300), "line1", 0, 0)
    draw_vehicles(Canvas(np.zeros((8, 8, 3), dtype=np.uint8)), [track(4, (0, 0, 8, 8))])


@pytest.mark.parametrize("scale", [1, 2])
def test_shapes_tint_only_the_object(scale):
    """Also when YOLO's outline is smaller than the picture."""
    mask = np.zeros((720 // scale, 1280 // scale), dtype=np.float32)
    mask[100 // scale : 200 // scale, 100 // scale : 200 // scale] = 1
    canvas = road()
    canvas.shapes([Detection([100, 100, 200, 200], "car", 0.9, mask=mask)])
    assert canvas.frame[150, 150].min() > 90 and (canvas.frame[300, 300] == 90).all()
