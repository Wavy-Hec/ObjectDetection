"""Drawing boxes, labels, lines and zones on a frame."""

import cv2
import numpy as np
import pytest
from helpers import track

from flowcount.detector import Detection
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


CAR = track(1, [400, 300, 520, 380])


def test_labels_grow_with_the_frame():
    small, large = road(), road(3840, 2160)
    small.label("car 12", [(100, 100)])
    large.label("car 12", [(300, 300)])
    assert 2.7 < where(large, INK)[3] / where(small, INK)[3] < 3.3


@pytest.mark.parametrize("corner", [(-50, -50), (5000, 5000), (1270, 2)])
def test_labels_stay_inside_the_picture(corner):
    canvas = road()
    canvas.label("car 12", [corner])
    assert has(canvas, INK) and has(canvas, WHITE)


def test_label_takes_the_first_free_place():
    canvas = road()
    canvas.label("first", [(100, 100)])
    canvas.label("second", [(110, 105), (400, 400)], INK, YELLOW)
    assert where(canvas, YELLOW)[:2] == (400, 400)
    canvas.label("below the first", [(100, 160), (700, 400)], INK, BLUE)
    assert where(canvas, BLUE)[:2] == (100, 160)
    canvas.label("third", [(110, 105)], WHITE, RED, required=False)
    assert not has(canvas, RED)  # no room, and not important enough


@pytest.mark.parametrize(
    ("marks", "colors"),
    [({}, {WHITE}), ({1: "counted"}, {YELLOW}), ({1: "wrong_way"}, {RED, WHITE})],
)
def test_colors_of_marked_vehicles(marks, colors):
    canvas = road()
    draw_vehicles(canvas, [CAR], marks)
    assert {color for color in (WHITE, YELLOW, RED) if has(canvas, color)} == colors


def test_nearest_vehicle_is_labeled_first():
    queue = [track(i, (400 + 6 * i, 300 + 2 * i, 480 + 6 * i, 360 + 2 * i)) for i in range(8)]
    nearest, all_of_them = road(), road()
    draw_vehicles(nearest, queue[-1:])
    draw_vehicles(all_of_them, queue)
    x, y, w, h = where(nearest, INK)
    label = (slice(y, y + h), slice(x, x + w))
    assert (all_of_them.frame[label] == nearest.frame[label]).all()


def test_far_vehicle_has_a_label_only_when_counted():
    far = track(1, (600, 100, 630, 122))
    canvas = road()
    draw_vehicles(canvas, [far])
    assert has(canvas, WHITE) and not has(canvas, INK)
    draw_vehicles(canvas, [far], {1: "counted"})
    assert has(canvas, INK)


@pytest.mark.parametrize(
    ("step", "show_trails", "drawn"), [(8, False, False), (8, True, True), (0, True, False)]
)
def test_trails(step, show_trails, drawn):
    """A step of 0 is a parked car, with a box that jitters by a pixel."""
    path = [(460 + step * i + i % 2, 340) for i in range(40)]
    without, canvas = road(), road()
    draw_vehicles(without, [CAR])
    draw_vehicles(canvas, [track(1, CAR.bbox, history=path)], show_trails=show_trails)
    assert (canvas.frame != without.frame).any() == drawn


def test_show_speed():
    without, with_speeds = road(), road()
    draw_vehicles(without, [CAR])
    draw_vehicles(with_speeds, [CAR], show_speed=True)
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
def test_label_of_a_line_is_beside_it(line):
    drawn = road()
    drawn.count_line(*line, "north", 12, 4)
    drawn.write_labels()
    (label,) = drawn._labels
    x1, y1, x2, y2 = label
    assert x1 >= 0 and x2 <= 1280 and y1 >= 0 and y2 <= 720
    assert x2 - x1 > 150 and y2 - y1 > 18
    assert not cv2.clipLine((x1, y1, x2 - x1, y2 - y1), *line)[0]


def test_label_of_a_line_avoids_the_other_lines():
    """These are the two directions of a highway, close together."""
    lines = [((922, 242), (876, 400)), ((600, 678), (797, 369))]
    canvas = road()
    for line in lines:
        canvas.count_line(*line, "left", 88, 0)
    canvas.write_labels()
    assert len(canvas._labels) == 2
    for x1, y1, x2, y2 in canvas._labels:
        assert not any(cv2.clipLine((x1, y1, x2 - x1, y2 - y1), *line)[0] for line in lines)


@pytest.mark.parametrize(("alert", "color", "other"), [(False, YELLOW, RED), (True, RED, YELLOW)])
def test_color_of_a_line(alert, color, other):
    canvas = road()
    canvas.count_line((0, 300), (1280, 300), "line1", 1, 0, alert)
    canvas.write_labels()
    assert tuple(canvas.frame[300, 900]) == color  # far from its label
    assert not has(canvas, other)


@pytest.mark.parametrize("angle", [0, 180])
def test_direction_of_an_arrow(angle):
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
def test_inward_angle(line, angle):
    assert inward_angle(*line) == angle


def test_zone():
    canvas = road()
    canvas.zone([(100, 100), (300, 100), (300, 300), (100, 300)], "z")
    canvas.write_labels()
    assert has(canvas, BLUE)
    corners = [canvas.frame[y, x] for x in (110, 290) for y in (150, 290)]
    assert all((corner != 90).any() for corner in corners)
    assert (canvas.frame[250, 400] == 90).all()
    ((_, _, _, bottom),) = canvas._labels
    assert 80 < bottom <= 100  # just above the zone


def test_label_stays_out_of_the_zone_next_to_it():
    """Its first place is taken, and below its own zone it would be in the other one."""
    left_zone = [(100, 100), (500, 100), (500, 600), (100, 600)]
    right_zone = [(300, 110), (900, 110), (900, 300), (510, 300)]
    canvas = road()
    canvas.zone(left_zone, "northbound   3 inside   118 km/h on average")
    canvas.zone(right_zone, "southbound   3 inside")
    canvas.write_labels()
    _, (left, _, right, bottom) = canvas._labels
    assert left > 500 and right <= 901 and bottom <= 110


def test_labels_do_not_overlap():
    canvas = road()
    canvas.zone([(300, 200), (600, 200), (600, 400), (300, 400)], "shoulder   1 inside")
    canvas.count_line((590, 190), (800, 400), "eastbound", 12, 0)
    canvas.write_labels()
    draw_vehicles(canvas, [track(1, (300, 205, 420, 300)), track(2, (560, 210, 660, 300))])
    boxes = canvas._labels
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_objects_outside_the_picture():
    """Drawing them must not raise an error."""
    canvas = road()
    draw_vehicles(canvas, [track(1, (-80, -40, 30, 50)), track(2, (1250, 700, 1400, 900))])
    draw_vehicles(canvas, [track(3, (-300, -300, -200, -200))], {3: "counted"})
    canvas.zone([(-200, 100), (200, 100), (200, 900)], "zone1")
    canvas.zone([(2000, 2000), (2100, 2000), (2100, 2100)], "far away")
    canvas.count_line((-100, 300), (3000, 300), "line1", 0, 0)
    canvas.write_labels()
    draw_vehicles(Canvas(np.zeros((8, 8, 3), dtype=np.uint8)), [track(4, (0, 0, 8, 8))])


@pytest.mark.parametrize("scale", [1, 2])
def test_shapes(scale):
    """With a mask as large as the frame, and with one half as large."""
    mask = np.zeros((720 // scale, 1280 // scale), dtype=np.float32)
    mask[100 // scale : 200 // scale, 100 // scale : 200 // scale] = 1
    canvas = road()
    canvas.shapes([Detection([100, 100, 200, 200], "car", 0.9, mask=mask)])
    assert canvas.frame[150, 150].min() > 90 and (canvas.frame[300, 300] == 90).all()


def test_measured_speed_is_always_shown():
    """Next to the name if there is room, or else alone."""
    near, far = CAR, track(2, [900, 200, 930, 220])
    canvas = road()
    canvas.names([near, far], speeds={1: 97.4, 2: 101.6})
    wanted = road()
    for text, (left, top) in {"car 1  97 km/h": (400, 300), "102 km/h": (900, 200)}.items():
        wanted.label(text, [(left, top - wanted.label_size(text)[1])])
    assert np.array_equal(canvas.frame, wanted.frame)
