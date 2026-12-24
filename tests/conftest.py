"""Stand-ins shared by the tests, so that nothing needs YOLO or a camera."""

import cv2
import numpy as np
import pytest

from flowcount.detector import Detection
from flowcount.video_writer import VideoWriter


class BlobDetector:
    """Finds bright rectangles. That is enough for the ``road_video``."""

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
