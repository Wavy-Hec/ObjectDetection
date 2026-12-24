"""Where frames come from. Cameras are faked; files are real, but tiny."""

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


class FakeCapture:
    """Stands in for cv2.VideoCapture. Every property not listed reads as 0."""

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
    """Replace OpenCV's capture; returns the class so a test can adjust it."""

    class Capture(FakeCapture):
        properties = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480}
        requested: dict = {}

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    return Capture


@pytest.fixture
def clip(tmp_path):
    """A real 25 fps video of 10 frames."""
    writer = VideoWriter(tmp_path / "clip.mp4", 25, (64, 48))
    for i in range(10):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8), i / 25)
    writer.close()
    return tmp_path / "clip.mp4"


@pytest.mark.parametrize("webcam", ["0", 1])
def test_numbers_are_webcams(capture, webcam):
    source = create_video_source(webcam, webcam_width=640, webcam_height=480, webcam_fps=15)
    assert isinstance(source, WebcamSource) and source.is_live
    assert capture.requested[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert capture.requested[cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert capture.requested[cv2.CAP_PROP_FPS] == 15


def test_addresses_are_streams_unless_they_are_files(capture):
    assert isinstance(create_video_source("rtsp://camera.example/1"), StreamSource)
    assert isinstance(create_video_source("http://camera.example/mjpeg"), StreamSource)
    capture.properties[cv2.CAP_PROP_FRAME_COUNT] = 500  # it has an end
    web_file = create_video_source("https://example.com/traffic.mp4")
    assert isinstance(web_file, VideoFileSource) and not web_file.is_live


@pytest.mark.parametrize("make", [lambda p: p / "nope.mp4", lambda p: p])
def test_a_wrong_path_says_so(tmp_path, make):
    path = make(tmp_path)
    with pytest.raises(VideoSourceError, match=str(path)):
        create_video_source(str(path))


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


@pytest.mark.parametrize("scheme", ["rtsp", "rtmp"])
def test_network_cameras_are_not_taken_for_videos(capture, scheme):
    assert create_video_source(f"{scheme}://camera.example/1").is_live


def test_file_properties_and_times(clip):
    with create_video_source(str(clip)) as source:
        assert (source.name, source.width, source.height) == ("clip.mp4", 64, 48)
        assert (source.fps, source.total_frames, source.is_live) == (25, 10, False)
        times = []
        while source.read()[0]:
            times.append(source.timestamp)
    assert np.allclose(times, np.arange(10) / 25, atol=0.002)


def test_uneven_recordings_use_the_files_own_clock(capture, monkeypatch):
    """Phones film at a varying rate, so frame number / fps drifts."""
    clock = iter([0, 40, 80, 400, 440])
    monkeypatch.setattr(
        capture,
        "get",
        lambda self, p: next(clock) if p == cv2.CAP_PROP_POS_MSEC else 25,
    )
    source = VideoFileSource("https://example.com/phone.mp4")
    times = []
    for _ in range(5):
        source.read()
        times.append(source.timestamp)
    assert times == [0.0, 0.04, 0.08, 0.4, 0.44]


def test_files_without_a_clock_count_frames(capture):
    capture.properties[cv2.CAP_PROP_FPS] = 10
    source = VideoFileSource("https://example.com/old.avi")
    times = []
    for _ in range(3):
        source.read()
        times.append(source.timestamp)
    assert np.allclose(times, [0.0, 0.1, 0.2])


@pytest.mark.parametrize(("reported", "used"), [(29.97, 29.97), (0, 30), (90000, 30)])
def test_frame_rate_keeps_its_decimals_and_is_never_nonsense(capture, reported, used):
    capture.properties[cv2.CAP_PROP_FPS] = reported
    assert StreamSource("rtsp://camera.example/1").fps == used


def test_recordings_from_a_browser_do_not_have_1000_frames_a_second(capture):
    """A .webm file says 1000 because its times are in milliseconds."""
    capture.properties[cv2.CAP_PROP_FPS] = 1000
    capture.properties[cv2.CAP_PROP_FRAME_COUNT] = 4000  # so it lasts 4 seconds
    source = VideoFileSource("https://example.com/screen.webm")
    assert (source.fps, source.total_frames) == (30, 120)


def test_a_file_that_was_moved_can_still_be_read_to_the_end(clip):
    source = VideoFileSource(str(clip))
    source.read()
    clip.rename(clip.with_name("moved.mp4"))
    with pytest.raises(VideoSourceError):
        source.rewind()
    assert source.read()[0]


def test_a_camera_goes_by_the_computers_clock(capture, monkeypatch):
    """Also when that is corrected during the run, as on a small computer without a battery."""
    source = StreamSource("rtsp://camera.example/1")
    for now in (1000.0, 1_800_000_000.0):
        monkeypatch.setattr(time, "time", lambda now=now: now)
        source.read()
        assert source.timestamp == now


@pytest.mark.parametrize(
    ("camera", "hint"), [("0", "is it connected"), ("rtsp://camera.example/1", "check the address")]
)
def test_a_camera_that_is_not_there_says_so(capture, monkeypatch, camera, hint):
    monkeypatch.setattr(capture, "isOpened", lambda self: False)
    with pytest.raises(VideoSourceError, match=hint):
        create_video_source(camera)


@pytest.mark.parametrize("camera", ["0", "rtsp://camera.example/1"])
def test_a_camera_that_drops_out_is_opened_again(capture, monkeypatch, camera):
    monkeypatch.setattr(CameraSource, "FIRST_WAIT_S", 0)
    source = create_video_source(camera)
    unplugged = source.cap
    assert source.read()[0] and source.cap is unplugged  # it works, so it isn't opened again
    monkeypatch.setattr(
        capture, "read", lambda self: (self is not unplugged, np.zeros((4, 4, 3), dtype=np.uint8))
    )
    ok, frame = source.read()
    assert ok and frame is not None
    assert source.cap is not unplugged


def test_a_camera_that_stays_away_does_not_end_the_run(capture, monkeypatch):
    monkeypatch.setattr(CameraSource, "FIRST_WAIT_S", 0)
    source = StreamSource("rtsp://camera.example/1")
    monkeypatch.setattr(capture, "read", lambda self: (False, None))
    monkeypatch.setattr(capture, "isOpened", lambda self: False)
    assert source.read() == (False, None)


class FakeCamera(VideoSource):
    name, width, height, fps, is_live = "fake", 2, 2, 30, True

    def __init__(self, fail_first=0):
        self.reads = 0
        self.fail_first = fail_first

    def read(self):
        time.sleep(0.001)
        self.reads += 1
        self.timestamp = float(self.reads)
        if self.reads <= self.fail_first:
            return False, None
        return True, np.full((2, 2, 3), self.reads % 256, dtype=np.uint8)

    def release(self):
        pass


def test_grabber_gives_each_frame_once_and_only_the_newest():
    with LatestFrameGrabber(FakeCamera()) as grabber:
        stamps = []
        for _ in range(5):
            ok, frame = grabber.read()
            assert ok
            assert frame[0, 0, 0] == grabber.timestamp % 256  # they belong together
            stamps.append(grabber.timestamp)
            time.sleep(0.01)  # slower than the camera
    assert stamps == sorted(set(stamps))
    assert stamps[-1] > 5  # it skipped some


def test_grabber_survives_an_outage():
    grabber = LatestFrameGrabber(FakeCamera(fail_first=1))
    assert grabber.is_live  # or its first missing frame would end the count
    assert (grabber.name, grabber.width, grabber.height, grabber.fps) == ("fake", 2, 2, 30)
    ok, frame = grabber.read()
    assert ok and frame is not None
    grabber.release()


def test_grabber_gives_up_waiting_but_not_trying():
    grabber = LatestFrameGrabber(FakeCamera(fail_first=10**9), read_timeout=0.05)
    assert grabber.read() == (False, None)
    grabber.release()


@pytest.mark.parametrize("address", ["rtsp://camera.example/1", "http://camera.example/mjpeg"])
def test_a_dead_camera_cannot_block_for_minutes(capture, monkeypatch, address):
    opened_with = []
    monkeypatch.setattr(capture, "__init__", lambda self, *given: opened_with.append(given[1:]))
    create_video_source(address)
    limits = (cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
    assert set(opened_with) == {(cv2.CAP_FFMPEG, limits)}


def test_rewinding_starts_the_clock_again(clip):
    with VideoFileSource(str(clip)) as source:
        for _ in range(8):
            source.read()
        source.rewind()
        source.read()
        assert source.timestamp == 0.0


def test_grabber_never_gives_a_frame_twice():
    """Also when the camera is slower than the computer."""

    class OnePicture(FakeCamera):
        def read(self):
            ok, frame = super().read()
            return (True, frame) if self.reads == 1 else (False, None)

    grabber = LatestFrameGrabber(OnePicture(), read_timeout=0.05)
    assert [grabber.read()[0], grabber.read()[0]] == [True, False]
    grabber.release()


def test_no_other_thread_closes_the_camera():
    """Closing a camera during a read on another thread can crash Python."""
    camera, closed_by = FakeCamera(), []
    camera.release = lambda: closed_by.append(threading.current_thread().name)
    grabber = LatestFrameGrabber(camera)
    grabber.read()
    grabber.release()
    assert closed_by == ["camera"]


def test_a_video_without_a_picture_size_is_an_error(capture, tmp_path):
    """Badly damaged files can still be opened."""
    (tmp_path / "day.mp4").touch()
    capture.properties[cv2.CAP_PROP_FRAME_WIDTH] = 0
    with pytest.raises(VideoSourceError, match="no picture in day.mp4 can be read"):
        create_video_source(str(tmp_path / "day.mp4"))
