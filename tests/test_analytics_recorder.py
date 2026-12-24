"""Event clips and saved video, on real but tiny files."""

import cv2
import numpy as np
import pytest

from flowcount.analytics import ALERTS, Event, EventClipRecorder
from flowcount.video_writer import VideoWriter

FPS = 10
SIZE = (64, 48)


def frame(brightness=0):
    return np.full((SIZE[1], SIZE[0], 3), brightness, dtype=np.uint8)


def event(kind="line_cross", track_id=1):
    return Event(kind, track_id, "car", 0, 0.0, {})


def length(path):
    video = cv2.VideoCapture(str(path))
    frames = 0
    while video.read()[0]:
        frames += 1
    return frames


@pytest.fixture
def recorder(tmp_path):
    return EventClipRecorder(tmp_path, fps=FPS, before_s=0.3, after_s=0.5)


def test_clip_covers_the_moments_before_and_after(recorder):
    for i in range(30):
        recorder.process(frame(), [event()] if i == 10 else [], i / FPS)
    assert len(recorder.clips) == 1
    assert length(recorder.clips[0]) == 3 + 1 + 5  # before, the event itself, after


def test_events_close_together_share_a_clip(recorder):
    for i in range(30):
        recorder.process(frame(), [event()] if i in (10, 13) else [], i / FPS)
    assert len(recorder.clips) == 1
    assert length(recorder.clips[0]) == 3 + 1 + 3 + 5


def test_steady_traffic_does_not_make_one_endless_clip(recorder):
    recorder.MAX_CLIP_S = 1.0
    for i in range(40):
        recorder.process(frame(), [event()], i / FPS)
    recorder.close()
    assert len(recorder.clips) >= 3


def test_only_the_wanted_events_make_clips(tmp_path):
    recorder = EventClipRecorder(tmp_path, fps=FPS, only=ALERTS)
    recorder.process(frame(), [event("line_cross")], 0.0)
    recorder.process(frame(), [event("line_cross"), event("wrong_way", 7)], 0.1)
    recorder.close()
    assert ["wrong_way_car_7" in clip.name for clip in recorder.clips] == [True]


def test_a_second_run_never_overwrites_the_first(tmp_path):
    clips = []
    for _ in range(3):  # three runs within the same second
        recorder = EventClipRecorder(tmp_path, fps=FPS)
        recorder.process(frame(), [event()], 0.0)
        recorder.close()
        clips += recorder.clips
    assert len(set(clips)) == 3 and all(clip.exists() for clip in clips)


def test_large_frames_are_shrunk(tmp_path):
    recorder = EventClipRecorder(tmp_path, fps=FPS)
    recorder.process(np.zeros((1080, 1920, 3), dtype=np.uint8), [event()], 0.0)
    recorder.close()
    assert cv2.VideoCapture(str(recorder.clips[0])).read()[1].shape == (720, 1280, 3)


@pytest.mark.parametrize("every", [1, 2, 5])
def test_playback_lasts_as_long_as_the_recording(tmp_path, every):
    """A slow computer that only manages every 5th frame must not make a sped-up film."""
    writer = VideoWriter(tmp_path / "out.mp4", FPS, SIZE)
    for i in range(0, 51, every):  # 5 seconds
        writer.write(frame(), 1000 + i / FPS)
    writer.close()
    assert length(tmp_path / "out.mp4") == 51


def test_a_camera_outage_is_not_filled_with_copies(tmp_path):
    writer = VideoWriter(tmp_path / "out.mp4", FPS, SIZE)
    for seconds in (0.0, 0.1, 0.2, 3600.0, 3600.1):
        writer.write(frame(), seconds)
    writer.close()
    assert writer.frames_written == 5


def test_unwritable_video_is_an_error_at_once(tmp_path):
    with pytest.raises(OSError, match="cannot write video"):
        VideoWriter(tmp_path / "no_extension", FPS, SIZE)


def test_a_clip_right_after_another_does_not_repeat_it(recorder):
    for i in range(30):
        recorder.process(frame(), [event()] if i in (10, 16) else [], i / FPS)
    assert [length(clip) for clip in recorder.clips] == [3 + 1 + 5, 1 + 5]


def test_the_computers_clock_can_be_set_back_during_a_run(tmp_path, recorder):
    writer = VideoWriter(tmp_path / "out.mp4", FPS, SIZE)
    for i in range(60):
        now = i / FPS - (600 if i >= 30 else 0)
        writer.write(frame(), now)
        recorder.process(frame(), [event()] if i in (28, 50) else [], now)
    writer.close()
    assert length(writer.path) == 60
    assert len(recorder.clips) == 2 and max(map(length, recorder.clips)) <= 10
    assert len(recorder._recent) <= 4  # it doesn't collect ten minutes of pictures


@pytest.mark.parametrize("at", [25, 28, 56])
def test_a_clip_goes_on_after_the_event(tmp_path, at):
    """28 / 30 + 3 - 3 is a tiny bit more than 28 / 30, so compare the times themselves."""
    recorder = EventClipRecorder(tmp_path, fps=30, before_s=2, after_s=3)
    for i in range(at, at + 120):
        recorder.process(frame(), [event()] if i == at else [], i / 30)
    assert length(recorder.clips[0]) in (91, 92)  # the event itself, and 3 seconds


@pytest.mark.parametrize("fps", [119.947, 239.934])
def test_slow_motion_from_a_phone_can_be_saved(tmp_path, fps):
    writer = VideoWriter(tmp_path / "slow.mp4", fps, SIZE)
    writer.write(frame(), 0.0)
    writer.close()
    assert length(tmp_path / "slow.mp4") == 1


def test_a_video_cut_off_by_a_full_disk_is_an_error(tmp_path):
    class DiskIsFull:
        def write(self, picture):
            pass

        def release(self):
            (tmp_path / "part.mp4").write_bytes(b"the first half of a video")

    writer = VideoWriter(tmp_path / "part.mp4", FPS, SIZE)
    writer._out = DiskIsFull()
    writer.write(frame(), 0.0)
    with pytest.raises(OSError, match="Is the disk full"):
        writer.close()
