"""Everything that happens to one frame: find the vehicles, follow them, count, draw.

The command line and the dashboard both run on this, so they count the same way.

    pipeline = Pipeline(ObjectDetector(), Tracker())
    result = pipeline.process_frame(frame)
    cv2.imshow("FlowCount", result.frame)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .analytics import AnalyticsManager, Event, FrameContext
from .detector import Detection
from .tracker import Track
from .visualization import Canvas


@dataclass
class ProcessResult:
    """What came out of one frame."""

    frame: np.ndarray  # with everything drawn on it, unless annotate was False
    frame_index: int  # counted from 1
    tracks: list[Track]  # the vehicles in view
    detections: list[Detection]  # YOLO's boxes; empty if it didn't look at this frame
    detection_ran: bool  # False for the frames that detect_every skips
    events: list[Event] = field(default_factory=list)
    fps: float = 0.0  # frames processed per second, lately


class Pipeline:
    # How long a vehicle stays yellow after it was counted.
    COUNTED_FLASH_FRAMES = 12

    def __init__(
        self,
        detector,
        tracker,
        *,
        analytics_manager: AnalyticsManager | None = None,
        detect_every: int = 1,
        show_trails: bool = False,
        show_speed: bool = False,
    ):
        """
        Args:
            detector: Anything with a ``detect(frame)`` method that returns Detections.
            tracker: A Tracker.
            analytics_manager: What to count, export and record.
            detect_every: Run the detector on every Nth frame only. In between,
                the tracker moves the boxes along at their last speed.
            show_trails: Draw the path each vehicle took.
            show_speed: Write each vehicle's speed next to its name.
        """
        self.detector = detector
        self.tracker = tracker
        self.analytics_manager = analytics_manager or AnalyticsManager()
        self.detect_every = max(1, int(detect_every))
        self.show_trails = show_trails
        self.show_speed = show_speed
        self.frame_index = 0

        self._finished_at: deque[float] = deque(maxlen=30)
        # track id -> (what happened to it, at which frame), for its color
        self._happened: dict[int, tuple[str, int]] = {}

    def process_frame(
        self, frame: np.ndarray, *, annotate: bool = True, timestamp: float | None = None
    ) -> ProcessResult:
        """Process the next frame.

        Args:
            frame: A BGR picture, as OpenCV gives it. It is not changed.
            annotate: Draw on a copy of the frame. Turn it off to save time when
                nobody will see the picture.
            timestamp: When this frame was, in seconds: ``video.timestamp``.
                Without it, now.
        """
        if timestamp is None:
            timestamp = time.time()

        detection_ran = self.frame_index % self.detect_every == 0
        # Before the frame is counted, because this can fail. The dashboard then skips the frame.
        detections = self.detector.detect(frame) if detection_ran else []
        self.frame_index += 1
        tracks = self.tracker.update(detections) if detection_ran else self.tracker.predict_only()

        events = self.analytics_manager.update(
            FrameContext(tracks, self.frame_index, timestamp, frame)
        )
        for event in events:
            if event.kind in ("line_cross", "wrong_way"):
                self._happened[event.track_id] = (event.kind, self.frame_index)

        picture = self._draw(frame.copy(), tracks, detections) if annotate else frame
        self.analytics_manager.record(picture, events, timestamp)
        return ProcessResult(
            picture, self.frame_index, tracks, detections, detection_ran, events, self._fps()
        )

    def _fps(self) -> float:
        """Call once per frame. The average over the last 30."""
        self._finished_at.append(time.perf_counter())
        seconds = self._finished_at[-1] - self._finished_at[0]
        return (len(self._finished_at) - 1) / seconds if seconds > 0 else 0.0

    def _draw(
        self, picture: np.ndarray, tracks: list[Track], detections: list[Detection]
    ) -> np.ndarray:
        canvas, marks = Canvas(picture), self._marks(tracks)
        canvas.shapes(detections)
        canvas.boxes(tracks, marks, self.show_trails)
        self.analytics_manager.draw(canvas)  # on top of the boxes, so that the counts stay readable
        canvas.names(tracks, marks, self.show_speed)
        return picture

    def _marks(self, tracks: list[Track]) -> dict[int, str]:
        """Which vehicles in view to color: just counted, or going the wrong way."""
        in_view = {t.id for t in tracks}
        self._happened = {i: what for i, what in self._happened.items() if i in in_view}
        return {
            track_id: "wrong_way" if kind == "wrong_way" else "counted"
            for track_id, (kind, frame) in self._happened.items()
            if kind == "wrong_way" or self.frame_index - frame < self.COUNTED_FLASH_FRAMES
        }
