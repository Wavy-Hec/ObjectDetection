"""Event clips, with real but tiny files."""

import cv2
import numpy as np
import pytest
from helpers import video_length

from flowcount.analytics import ALERTS, Event, EventClipRecorder

FPS = 10
FRAME = np.zeros((48, 64, 3), dtype=np.uint8)


def event(kind="line_cross", track_id=1):
    return Event(kind, track_id, "car", 0, 0.0)


@pytest.fixture
def recorder(tmp_path):
    return EventClipRecorder(tmp_path, fps=FPS, before_s=0.3, after_s=0.5)


def record(recorder, events_at, frames=30, start=0):
    """Play a video with an event at each of these frames. Returns the length of every clip."""
    for i in range(frames):
        events = [event()] if i in events_at else []
        recorder.process(FRAME, events, start + i / FPS)
    return [video_length(clip) for clip in recorder.clips]


@pytest.mark.parametrize(
    ("events_at", "lengths"),
    [
        ([10], [3 + 1 + 5]),  # before, the event itself, after
        ([10, 13], [3 + 1 + 3 + 5]),  # they share a clip
        ([10, 16], [3 + 1 + 5, 1 + 5]),  # the second clip doesn't repeat the first
    ],
)
def test_length_of_the_clips(recorder, events_at, lengths):
    assert record(recorder, events_at) == lengths


@pytest.mark.parametrize("at", [25, 28, 56])
def test_seconds_after_the_event(tmp_path, at):
    """28 / 30 + 3 - 3 is a tiny bit more than 28 / 30, so compare the times themselves."""
    recorder = EventClipRecorder(tmp_path, fps=30, before_s=2, after_s=3)
    recorder.process(FRAME, [event()], at / 30)
    for i in range(at + 1, at + 120):
        recorder.process(FRAME, [], i / 30)
    assert video_length(recorder.clips[0]) in (91, 92)  # the event itself, and 3 seconds


def test_steady_traffic_is_split_into_clips(recorder):
    recorder.MAX_CLIP_S = 1.0
    record(recorder, range(40), frames=40)
    recorder.close()
    assert len(recorder.clips) >= 3


def test_computer_clock_is_set_back(recorder):
    record(recorder, [28], start=1000)
    record(recorder, [20], start=400)
    lengths = record(recorder, [], start=0)
    assert len(lengths) == 2 and max(lengths) <= 10
    assert len(recorder._recent) <= 4


def test_only_some_kinds_of_event(tmp_path):
    recorder = EventClipRecorder(tmp_path, fps=FPS, only=ALERTS)
    recorder.process(FRAME, [event("line_cross")], 0.0)
    recorder.process(FRAME, [event("line_cross"), event("wrong_way", 7)], 0.1)
    recorder.close()
    (clip,) = recorder.clips
    assert "wrong_way_car_7" in clip.name


def test_three_runs_in_the_same_second(tmp_path):
    clips = []
    for _ in range(3):
        recorder = EventClipRecorder(tmp_path, fps=FPS)
        recorder.process(FRAME, [event()], 0.0)
        recorder.close()
        clips += recorder.clips
    assert len(set(clips)) == 3 and all(clip.exists() for clip in clips)


def test_large_frames_are_shrunk(tmp_path):
    recorder = EventClipRecorder(tmp_path, fps=FPS)
    recorder.process(np.zeros((1080, 1920, 3), dtype=np.uint8), [event()], 0.0)
    recorder.close()
    assert cv2.VideoCapture(str(recorder.clips[0])).read()[1].shape == (720, 1280, 3)
