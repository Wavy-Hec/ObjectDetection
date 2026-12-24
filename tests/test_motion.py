"""Predicting where a box will be."""

import numpy as np

from flowcount.motion import BoxMotion


def box(x, y=100.0, w=80.0, h=60.0):
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def test_steady_speed():
    motion = BoxMotion(box(100))
    for i in range(1, 20):
        motion.predict()
        motion.correct(box(100 + 7 * i))
    assert np.allclose(motion.velocity, (7, 0), atol=0.05)
    for _ in range(5):  # occluded
        motion.predict()
    assert np.allclose(motion.bbox, box(100 + 7 * 24), atol=1.0)


def test_speed_after_two_detections():
    motion = BoxMotion(box(100))
    motion.predict()
    motion.correct(box(130))
    assert abs(motion.velocity[0] - 30) < 1.5


def test_jitter_is_reduced():
    detected = np.random.default_rng(0).normal(200, 3, size=200)
    motion, filtered = BoxMotion(box(200)), []
    for x in detected:
        motion.predict()
        motion.correct(box(x))
        filtered.append(motion.value[0])
    assert np.std(filtered[20:]) < 0.9 * np.std(detected[20:])


def test_shrinking_box_keeps_a_positive_size():
    motion = BoxMotion(box(100, w=40, h=40))
    for size in (30, 20, 10):
        motion.predict()
        motion.correct(box(100, w=size, h=size))
    for _ in range(50):
        motion.predict()
    x1, y1, x2, y2 = motion.bbox
    assert x2 > x1 and y2 > y1


def test_vehicle_stops():
    motion = BoxMotion(box(0))
    for x in [10 * i for i in range(1, 100)] + [990] * 10:
        motion.predict()
        motion.correct(box(x))
    assert abs(motion.velocity[0]) < 1.5 and abs(motion.value[0] - 990) < 5
