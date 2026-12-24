"""Predicting where a box will be."""

import numpy as np

from flowcount.motion import BoxMotion


def box(x, y=100.0, w=80.0, h=60.0):
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def test_learns_a_steady_speed_and_predicts_with_it():
    motion = BoxMotion(box(100))
    for i in range(1, 20):
        motion.predict()
        motion.correct(box(100 + 7 * i))
    assert np.allclose(motion.velocity, (7, 0), atol=0.05)
    for _ in range(5):  # hidden for 5 frames
        motion.predict()
    assert np.allclose(motion.bbox, box(100 + 7 * 24), atol=1.0)


def test_first_two_sightings_are_enough_for_a_speed():
    motion = BoxMotion(box(100))
    motion.predict()
    motion.correct(box(130))
    assert abs(motion.velocity[0] - 30) < 1.5  # no speed was known yet


def test_trembles_less_than_the_detections():
    rng = np.random.default_rng(0)
    motion, seen, smoothed = BoxMotion(box(200)), [], []
    for _ in range(200):
        x = 200 + rng.normal(0, 3)
        motion.predict()
        motion.correct(box(x))
        seen.append(x)
        smoothed.append(motion.value[0])
    assert np.std(smoothed[20:]) < 0.9 * np.std(seen[20:])


def test_box_never_turns_inside_out():
    motion = BoxMotion(box(100, w=40, h=40))
    for size in (30, 20, 10):  # shrinking fast, then gone
        motion.predict()
        motion.correct(box(100, w=size, h=size))
    for _ in range(50):
        motion.predict()
    x1, y1, x2, y2 = motion.bbox
    assert x2 > x1 and y2 > y1


def test_notices_when_a_vehicle_stops():
    motion = BoxMotion(box(0))
    for x in [10 * i for i in range(1, 100)] + [990] * 10:
        motion.predict()
        motion.correct(box(x))
    assert abs(motion.velocity[0]) < 1.5 and abs(motion.value[0] - 990) < 5
