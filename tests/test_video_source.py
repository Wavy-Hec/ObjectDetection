"""Webcams, network cameras and video files. The cameras are fake, the videos are tiny."""

import threading
import time

import cv2
import numpy as np
import pytest

from flowcount.video_source import (
    CameraSource,
    LatestFrameGrabber,
    StreamSource,
    VideoFileSource,
    VideoSource,
    VideoSourceError,
    WebcamSource,
    create_video_source,
)
from flowcount.video_writer import VideoWriter

CAMERA = "rtsp://camera.example/1"


class FakeCapture:
    """Used in place of cv2.VideoCapture. Every property that isn't listed is 0."""

    properties: dict = {}
    requested: dict = {}

    def __init__(self, *args):
        pass

    def isOpened(self):
        return True

    def get(self, prop):
        return self.properties.get(prop, 0)

    def set(self, prop, value):
        self.requested[prop] = value
        return True

    def read(self):
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def release(self):
        pass


@pytest.fixture
def capture(monkeypatch):
    """Replaces OpenCV's capture. Returns the class, so that a test can change it."""

    class Capture(FakeCapture):
        properties = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480}
        requested: dict = {}

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(CameraSource, "FIRST_WAIT_S", 0)
    return Capture


@pytest.fixture
def clip(tmp_path):
    """A real 25 fps video of 10 frames."""
    writer = VideoWriter(tmp_path / "clip.mp4", 25, (64, 48))
    for i in range(10):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8), i / 25)
    writer.close()
    return tmp_path / "clip.mp4"


def times_of(source, frames):
    times = []
    for _ in range(frames):
        assert source.read()[0]
        times.append(source.timestamp)
    return times


# Addresses


@pytest.mark.parametrize("webcam", ["0", 1])
def test_number_is_a_webcam(capture, webcam):
    source = create_video_source(webcam, webcam_width=640, webcam_height=480, webcam_fps=15)
    assert isinstance(source, WebcamSource) and source.is_live
    assert capture.requested[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert capture.requested[cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert capture.requested[cv2.CAP_PROP_FPS] == 15


@pytest.mark.parametrize(
    ("address", "frames", "kind"),
    [
        (CAMERA, 0, StreamSource),
        ("rtmp://camera.example/1", 0, StreamSource),
        ("http://camera.example/mjpeg", 0, StreamSource),
        ("https://example.com/traffic.mp4", 500, VideoFileSource),
    ],
)
def test_addresses(capture, address, frames, kind):
    capture.properties[cv2.CAP_PROP_FRAME_COUNT] = frames
    source = create_video_source(address)
    assert isinstance(source, kind)
    assert source.is_live == (kind is StreamSource)


@pytest.mark.parametrize(
    ("address", "shown"),
    [
        ("rtsp://admin:s3cret@10.0.0.5:554/stream1", "rtsp://10.0.0.5:554/stream1"),
        ("rtsp://admin:p@s3cret@camera/1", "rtsp://camera/1"),
        ("rtsp://camera/user=a&password=s3cret&channel=1", "user=a&password=***&channel=1"),
        (
            "rtsp://dvr/user=a_password=s3cret_channel=1_stream=0",
            "a_password=***_channel=1_stream=0",
        ),
        ("https://admin:s3cret@cams.example/day.mp4?token=s3cret", "day.mp4?token=***"),
        ("https://cams.example/day.mp4?access_token=s3cret", "day.mp4?access_token=***"),
        ("https://cams.example/day.mp4?id=7&sig=s3cret", "day.mp4?id=7&sig=***"),
    ],
)
def test_passwords_stay_out_of_sight(capture, monkeypatch, caplog, address, shown):
    caplog.set_level("INFO")
    if ".mp4" in address:
        capture.properties[cv2.CAP_PROP_FRAME_COUNT] = 500
    source = create_video_source(address)
    assert source.name.endswith(shown)
    assert "s3cret" not in source.name + caplog.text

    monkeypatch.setattr(capture, "isOpened", lambda self: False)
    with pytest.raises(VideoSourceError) as problem:
        source._open()
    assert "s3cret" not in str(problem.value)


# Video files


def test_video_file(clip):
    with create_video_source(str(clip)) as source:
        assert (source.name, source.width, source.height) == ("clip.mp4", 64, 48)
        assert (source.fps, source.total_frames, source.is_live) == (25, 10, False)
        assert times_of(source, 10) == pytest.approx(np.arange(10) / 25, abs=0.002)
        assert not source.read()[0]


def test_uneven_frame_rate(capture, monkeypatch):
    """Phones film at an uneven rate. The times are then those in the file."""
    clock = iter([0, 40, 80, 400, 440])
    monkeypatch.setattr(
        capture, "get", lambda self, prop: next(clock) if prop == cv2.CAP_PROP_POS_MSEC else 25
    )
    source = VideoFileSource("https://example.com/phone.mp4")
    assert times_of(source, 5) == [0.0, 0.04, 0.08, 0.4, 0.44]


def test_video_without_times(capture):
    capture.properties[cv2.CAP_PROP_FPS] = 10
    source = VideoFileSource("https://example.com/old.avi")
    assert times_of(source, 3) == pytest.approx([0.0, 0.1, 0.2])


@pytest.mark.parametrize(("reported", "used"), [(29.97, 29.97), (0, 30), (90000, 30)])
def test_frame_rate(capture, reported, used):
    capture.properties[cv2.CAP_PROP_FPS] = reported
    assert StreamSource(CAMERA).fps == used


def test_webm_with_a_rate_of_1000(capture):
    """The browser stores times in milliseconds, so a video of 4 seconds has a count of 4000."""
    capture.properties[cv2.CAP_PROP_FPS] = 1000
    capture.properties[cv2.CAP_PROP_FRAME_COUNT] = 4000
    source = VideoFileSource("https://example.com/screen.webm")
    assert (source.fps, source.total_frames) == (30, 120)


def test_rewind(clip):
    with VideoFileSource(str(clip)) as source:
        times_of(source, 8)
        source.rewind()
        assert times_of(source, 1) == [0.0]


def test_rewind_after_the_file_was_moved(clip):
    with VideoFileSource(str(clip)) as source:
        source.read()
        clip.rename(clip.with_name("moved.mp4"))
        with pytest.raises(VideoSourceError):
            source.rewind()
        assert source.read()[0]


@pytest.mark.parametrize("name", ["nope.mp4", "."])
def test_wrong_path(tmp_path, name):
    path = tmp_path / name
    with pytest.raises(VideoSourceError, match=str(path)):
        create_video_source(str(path))


def test_damaged_video_without_a_picture_size(capture, tmp_path):
    (tmp_path / "day.mp4").touch()
    capture.properties[cv2.CAP_PROP_FRAME_WIDTH] = 0
    with pytest.raises(VideoSourceError, match="no picture in day.mp4 can be read"):
        create_video_source(str(tmp_path / "day.mp4"))


# Cameras


def test_camera_uses_the_computers_clock(capture, monkeypatch):
    """Also after the clock was changed."""
    source = StreamSource(CAMERA)
    for now in (1000.0, 1_800_000_000.0):
        monkeypatch.setattr(time, "time", lambda now=now: now)
        assert times_of(source, 1) == [now]


@pytest.mark.parametrize(
    ("camera", "hint"), [("0", "is it connected"), (CAMERA, "check the address")]
)
def test_camera_not_found(capture, monkeypatch, camera, hint):
    monkeypatch.setattr(capture, "isOpened", lambda self: False)
    with pytest.raises(VideoSourceError, match=hint):
        create_video_source(camera)


@pytest.mark.parametrize("camera", ["0", CAMERA])
def test_lost_camera_is_opened_again(capture, monkeypatch, camera):
    source = create_video_source(camera)
    unplugged = source.cap
    assert source.read()[0] and source.cap is unplugged  # not opened again while it works
    picture = np.zeros((4, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(capture, "read", lambda self: (self is not unplugged, picture))
    ok, frame = source.read()
    assert ok and frame is picture
    assert source.cap is not unplugged


def test_camera_stays_lost(capture, monkeypatch):
    source = StreamSource(CAMERA)
    monkeypatch.setattr(capture, "read", lambda self: (False, None))
    monkeypatch.setattr(capture, "isOpened", lambda self: False)
    assert source.read() == (False, None)


def test_time_limits_of_a_network_camera(capture, monkeypatch):
    opened_with = []
    monkeypatch.setattr(capture, "__init__", lambda self, *given: opened_with.extend(given))
    StreamSource(CAMERA)
    *_, limits = opened_with
    assert limits == [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        5000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        5000,
    ]


# LatestFrameGrabber


class FakeCamera(VideoSource):
    """Its frames and timestamps are 1, 2, 3 and so on. ``works`` says which reads succeed."""

    name, width, height, fps, is_live = "fake", 2, 2, 30, True

    def __init__(self, works=lambda number: True):
        self.works = works
        self.reads = 0

    def read(self):
        time.sleep(0.001)
        self.reads += 1
        self.timestamp = float(self.reads)
        if not self.works(self.reads):
            return False, None
        return True, np.full((2, 2, 3), self.reads % 256, dtype=np.uint8)

    def release(self):
        pass


def test_grabber_skips_to_the_newest_frame():
    with LatestFrameGrabber(FakeCamera()) as grabber:
        stamps = []
        for _ in range(5):
            ok, frame = grabber.read()
            assert ok
            assert frame[0, 0, 0] == grabber.timestamp % 256
            stamps.append(grabber.timestamp)
            time.sleep(0.01)  # slower than the camera
    assert stamps == sorted(set(stamps))
    assert stamps[-1] > 5


def test_grabber_returns_a_frame_only_once():
    with LatestFrameGrabber(FakeCamera(lambda number: number == 1), 0.05) as grabber:
        assert [grabber.read()[0], grabber.read()[0]] == [True, False]


def test_grabber_after_an_outage():
    with LatestFrameGrabber(FakeCamera(lambda number: number > 1)) as grabber:
        assert grabber.is_live
        assert (grabber.name, grabber.width, grabber.height, grabber.fps) == ("fake", 2, 2, 30)
        assert grabber.read()[0]


def test_grabber_timeout():
    with LatestFrameGrabber(FakeCamera(lambda number: False), read_timeout=0.05) as grabber:
        assert grabber.read() == (False, None)


def test_grabber_closes_the_camera_on_its_own_thread():
    """OpenCV can crash if another thread closes the camera during a read."""
    camera, closed_by = FakeCamera(), []
    camera.release = lambda: closed_by.append(threading.current_thread().name)
    with LatestFrameGrabber(camera) as grabber:
        grabber.read()
    assert closed_by == ["camera"]
