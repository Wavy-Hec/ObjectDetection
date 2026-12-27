"""What several tests use."""

import cv2

from flowcount.analytics import FrameContext
from flowcount.tracker import Track


def track(number, box, label="car", **more):
    """A vehicle that YOLO sees in this frame."""
    known = {"confidence": 0.9, "age": 0, "hits": 5, "time_since_update": 0, **more}
    return Track(number, list(box), label, **known)


def watch(analyzer, frames, fps=10, first=0):
    """Show an analyzer one list of tracks per frame. Returns the events."""
    events = []
    for i, tracks in enumerate(frames, first):
        events += analyzer.update(FrameContext(tracks, i, i / fps))
    return events


def kinds(events):
    return [event.kind for event in events]


class FakeCanvas:
    """Keeps the text that a zone writes on the video."""

    def zone(self, polygon, text, alert):
        self.text = text

    def things(self, boxes):
        pass


def video_length(path):
    """The number of frames that can be read."""
    video, frames = cv2.VideoCapture(str(path)), 0
    while video.read()[0]:
        frames += 1
    return frames


def disk_is_full(*_):
    raise OSError("No space left on device")
