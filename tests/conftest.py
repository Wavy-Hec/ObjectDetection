"""Stand-ins shared by the tests, so that nothing needs YOLO or a camera."""

from dataclasses import dataclass, field

import cv2
import numpy as np
import pytest

from flowcount.analytics import FrameContext
from flowcount.detector import Detection
from flowcount.video_writer import VideoWriter


@dataclass
class FakeTrack:
    """A Track, as far as the counters can tell."""

    id: int
    bbox: list[float]
    class_label: str = "person"
    velocity: tuple[float, float] = (0.0, 0.0)
    history: list[tuple[float, float]] = field(default_factory=list)
    age: int = 0
    confidence: float = 0.9
    time_since_update: int = 0

    def get_center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def get_speed(self):
        return (self.velocity[0] ** 2 + self.velocity[1] ** 2) ** 0.5


@pytest.fixture
def make_track():
    def _make(track_id, bbox, class_label="person", velocity=(0.0, 0.0), **more):
        return FakeTrack(track_id, list(bbox), class_label, velocity, **more)

    return _make


@pytest.fixture
def make_ctx():
    def _make(tracks, frame_index=1, timestamp=0.0, frame=None):
        return FrameContext(tracks, frame_index, timestamp, frame)

    return _make


class BlobDetector:
    """Finds bright rectangles: enough of a "YOLO" for the ``road_video``."""

    model_name = "blobs"

    def load(self):
        pass

    def detect(self, frame):
        bright = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 128).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(bright)
        return [
            Detection([float(x), float(y), float(x + w), float(y + h)], "car", 0.9)
            for x, y, w, h, area in stats[1:count]
            if area > 200
        ]


@pytest.fixture
def blob_detector():
    return BlobDetector()


@pytest.fixture
def road_video(tmp_path):
    """Two seconds at 25 fps, 320x240: one car drives down on the left, one up on the right."""
    path = tmp_path / "road.mp4"
    writer = VideoWriter(path, 25, (320, 240))
    for i in range(50):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        y = 10 + 4 * i
        cv2.rectangle(frame, (60, y), (100, y + 28), (255, 255, 255), -1)
        cv2.rectangle(frame, (220, 210 - y), (260, 238 - y), (255, 255, 255), -1)
        writer.write(frame, i / 25)
    writer.close()
    return path
