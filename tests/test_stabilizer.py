"""Pictures that stand still although the camera moves. The scene is a frame of the sample clip."""

import cv2
import numpy as np
import pytest

from flowcount import sample, stabilizer
from flowcount.stabilizer import Stabilizer, SteadySource
from flowcount.video_source import VideoFileSource

STILL = np.eye(3)


def shift(x, y=0):
    """A camera that has turned a little, so that everything is x, y pixels farther."""
    return np.array([[1.0, 0, x], [0, 1.0, y], [0, 0, 1.0]])


@pytest.fixture(scope="module")
def scene():
    with VideoFileSource(str(sample.VIDEO)) as clip:
        return clip.read()[1]


def seen(scene, camera):
    return cv2.warpPerspective(scene, camera, (scene.shape[1], scene.shape[0]))


def difference(a, b):
    """Mean difference of two pictures, without the edges."""
    return np.abs(a[120:-120, 120:-120].astype(int) - b[120:-120, 120:-120]).mean()


@pytest.mark.parametrize(
    "camera",
    [
        shift(12, -5),
        shift(70, 30),
        cv2.getRotationMatrix2D((640, 360), 2, 1.0),  # it has rolled by 2 degrees
    ],
)
def test_picture_is_moved_back(scene, camera):
    steady = Stabilizer()
    steady.steady(scene)
    camera = np.vstack([camera, [0, 0, 1]])[:3]
    moved = seen(scene, camera)
    assert difference(moved, scene) > 8
    assert difference(steady.steady(moved), scene) < 2.5


def test_first_pictures_are_black(scene):
    """Some cameras need a moment. The first real picture is the one to compare with."""
    steady = Stabilizer()
    for frame in [np.zeros_like(scene)] * 3 + [scene]:
        assert np.array_equal(steady.steady(frame), frame)
    assert difference(steady.steady(seen(scene, shift(20))), scene) < 2.5


def test_frame_without_an_answer(scene):
    """The last movement still holds."""
    steady = Stabilizer()
    steady.steady(scene)
    steady.steady(seen(scene, shift(20)))
    before = steady.moved
    steady.steady(np.zeros_like(scene))
    assert np.array_equal(steady.moved, before)


def test_things_that_move_by_themselves(scene):
    """A truck that covers a third of the picture doesn't drag the rest along."""
    steady = Stabilizer()
    for i in range(8):
        frame = scene.copy()
        x = 100 + 40 * i
        frame[200:600, x : x + 700] = np.roll(scene, 300, axis=1)[200:600, 100:800]
        steady.steady(frame)
        assert np.abs(steady.moved - STILL).max() < 0.5


def test_knock_is_reported_once(scene, monkeypatch, caplog):
    monkeypatch.setattr(stabilizer, "LASTING", 5)
    steady = Stabilizer()
    knocked = seen(scene, shift(64))  # 5% of the width
    for frame in [scene] * 3 + [knocked] * 12:
        picture = steady.steady(frame)
    assert [record.getMessage() for record in caplog.records] == [
        "The camera has moved by 5% of the picture's width"
    ]
    assert difference(picture, scene) < 2.5


def test_another_scene(scene, monkeypatch, caplog):
    monkeypatch.setattr(stabilizer, "LASTING", 3)
    steady = Stabilizer()
    for frame in [scene] * 2 + [np.rot90(scene, 2).copy()] * 20:
        steady.steady(frame)
    assert caplog.text.count("The camera shows something else") == 1


def test_steady_source():
    with SteadySource(VideoFileSource(str(sample.VIDEO))) as clip:
        assert (clip.width, clip.height, clip.total_frames, clip.is_live) == (1280, 720, 675, False)
        ok, first = clip.read()
        clip.read()
        assert ok and clip.timestamp > 0
        clip.rewind()
        assert np.array_equal(clip.read()[1], first)


def test_end_of_the_video():
    clip = SteadySource(VideoFileSource(str(sample.VIDEO)))
    clip.source.read = lambda: (False, None)
    assert clip.read() == (False, None)
    clip.release()
