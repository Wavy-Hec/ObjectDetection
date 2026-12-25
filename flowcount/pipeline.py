"""All steps for one frame: detect the vehicles, track them, count and draw.

Used by the command line and the dashboard.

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
    """The result for one frame."""

    frame: np.ndarray  # with everything drawn on it, unless annotate was False
    frame_index: int  # counted from 1
    tracks: list[Track]  # the vehicles in view
    detections: list[Detection]  # YOLO's boxes; empty if it didn't run
    events: list[Event] = field(default_factory=list)
    fps: float = 0.0  # frames processed per second, the average of the last 30


class Pipeline:
    # Frames a vehicle stays yellow after it was counted.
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
            analytics_manager: The lines, zones, exports and recordings.
            detect_every: Run the detector only on every Nth frame. In between,
                the tracker predicts the boxes.
            show_trails: Draw the path each vehicle took.
            show_speed: Also write each vehicle's speed in pixels per frame.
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
        self._speeds: dict[int, float] = {}  # track id -> its real speed, once it is measured

    def process_frame(
        self, frame: np.ndarray, *, annotate: bool = True, timestamp: float | None = None
    ) -> ProcessResult:
        """Process the next frame.

        Args:
            frame: A BGR image from OpenCV. It is not changed.
            annotate: Draw on a copy of the frame. False saves time if the picture
                isn't needed.
            timestamp: The time of this frame in seconds, as in ``video.timestamp``.
                The default is the current time.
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
        self._remember(events, {track.id for track in tracks})

        picture = self._draw(frame.copy(), tracks, detections) if annotate else frame
        self.analytics_manager.record(picture, events, timestamp)
        return ProcessResult(picture, self.frame_index, tracks, detections, events, self._fps())

    def _remember(self, events: list[Event], in_view: set[int]) -> None:
        """Note what the picture has to show, and forget the vehicles that are gone."""
        for event in events:
            if event.kind in ("line_cross", "wrong_way"):
                self._happened[event.track_id] = (event.kind, self.frame_index)
            if "speed_kmh" in event.data:
                self._speeds[event.track_id] = event.data["speed_kmh"]
        self._happened = {i: what for i, what in self._happened.items() if i in in_view}
        self._speeds = {i: speed for i, speed in self._speeds.items() if i in in_view}

    def _fps(self) -> float:
        """The average over the last 30 frames. Call it once per frame."""
        self._finished_at.append(time.perf_counter())
        seconds = self._finished_at[-1] - self._finished_at[0]
        return (len(self._finished_at) - 1) / seconds if seconds > 0 else 0.0

    def _draw(
        self, picture: np.ndarray, tracks: list[Track], detections: list[Detection]
    ) -> np.ndarray:
        canvas = Canvas(picture)
        marks = self._marks()
        canvas.shapes(detections)
        canvas.boxes(tracks, marks, self.show_trails)
        self.analytics_manager.draw(canvas)  # after the boxes, so that they don't hide the counts
        canvas.names(tracks, marks, self.show_speed, self._speeds)
        return picture

    def _marks(self) -> dict[int, str]:
        """{track id: "counted" or "wrong_way"} for the vehicles to color."""
        return {
            track_id: "wrong_way" if kind == "wrong_way" else "counted"
            for track_id, (kind, frame) in self._happened.items()
            if kind == "wrong_way" or self.frame_index - frame < self.COUNTED_FLASH_FRAMES
        }
