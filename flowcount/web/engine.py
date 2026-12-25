"""Counts on a background thread for the dashboard.

The thread runs the same Pipeline as the command line. After every frame it
publishes the picture and the numbers. Web requests only read what was published
last, so a slow viewer can't hold up the counting.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .. import sample
from ..analytics import AnalyticsManager, Event, HeatmapAccumulator, Zone
from ..analytics.base import Analyzer
from ..config import AppConfig
from ..layout import Layout
from ..options import build_tracker, ended_early, measure_detect_every
from ..pipeline import Pipeline, ProcessResult
from ..video_source import VideoSource, create_video_source
from .stats import PageStats

logger = logging.getLogger(__name__)

HEATMAP_EVERY_S = 2.0
NO_SIGNAL_AFTER_S = 5.0
RETRY_AFTER_S = 1.0  # after an error
SAMPLE_PAUSE_S = 5.0  # between the end of the sample clip and its next start

# How long stop() waits for the frame that is being processed, and then for the files and for
# alerts that are still being sent.
STOP_TIMEOUT_S = 5.0
SAVE_TIMEOUT_S = 15.0

# Pictures for the page are shrunk to this width. Counting uses the full size;
# sending a 4K camera at full size would take about 280 Mbit/s per viewer.
STREAM_WIDTH = 1280
JPEG_QUALITY = 80


class DashboardEngine:
    """Counts on a background thread and keeps the latest results for the web pages."""

    def __init__(
        self,
        source: VideoSource,
        detector,
        layout: Layout,
        config: AppConfig | None = None,
        layout_file: Path | None = None,
        detect_every: int | None = 1,
        open_exporters: Callable[[], list] = list,
        is_sample: bool = False,
    ):
        """
        Args:
            layout_file: Where edited lines and zones are saved; None keeps them
                in memory only.
            detect_every: Run the detector on every Nth frame. None measures
                what this computer can keep up with.
            open_exporters: Makes the exporters. Called again each time a video
                is counted from the start.
            is_sample: Start over, from zero, when the video has ended.
        """
        self.source = source
        self.detector = detector
        self.config = config or AppConfig()
        self.layout_file = layout_file
        self.detect_every = detect_every
        self.open_exporters = open_exporters
        self.is_sample = is_sample
        self.duration = source.total_frames / source.fps  # 0 for a camera

        # Used by the counting thread only.
        self.pipeline: Pipeline | None = None
        self.analytics = AnalyticsManager()
        self.heatmap = HeatmapAccumulator()
        self.page = PageStats(self.duration)
        self._next_heatmap_at = 0.0
        self._finished_at = 0.0

        # Shared with the web requests, so they are only changed under the lock.
        self._lock = threading.Lock()
        self.layout = layout.scaled_to(source.width, source.height)
        self._layout_changed = False
        self._layout_version = 0  # goes up with every change, so that open pages notice
        self._stats: dict = {}
        self._jpeg: bytes | None = None
        self._picture_number = 0
        self._clean_frame: np.ndarray | None = None
        self._heatmap_jpeg: bytes | None = None
        self._last_frame_at: float | None = None
        self._no_picture = False
        self._error: str | None = None
        self._finished = False
        self._saved = False  # the files are closed, or are being closed
        self._final_problem: str | None = None  # what the page says at the end, if not all is well

        self.closing = False  # tells the video streams to end
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start counting. Returns at once, because loading a model can take a while."""
        self._running = True
        self._thread = threading.Thread(target=self._work, name="counting", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None or not self._running:
            return  # not started, or stopped already
        self._running = False
        self._thread.join(STOP_TIMEOUT_S)
        # If it is still waiting for a silent camera, this closes the files. If it is closing
        # them itself, let it finish.
        if self._thread.is_alive() and self._save() is None:
            self._thread.join(SAVE_TIMEOUT_S)

    def _work(self) -> None:
        # A video is played at its own speed. A camera sets the pace itself, and waiting
        # here would leave no time to catch up after a slow frame.
        period = 0.0 if self.source.is_live else 1.0 / self.source.fps
        while self._running:
            started = time.monotonic()
            problem = None
            try:
                # First, because tick() opens the output files, and that empties them.
                if hasattr(self.detector, "load"):
                    self.detector.load()
                if self._running:  # stop() may have been called while the model was loading
                    self.tick()
            except Exception as error:  # the page shows it, and the next frame may work
                problem = describe(error)
                if problem != self._error:
                    logger.exception("could not process a frame")
            with self._lock:
                self._error = problem
            time_left = period - (time.monotonic() - started)
            time.sleep(RETRY_AFTER_S if problem else max(0.0, time_left))
        # Closed on the thread that uses it: OpenCV can crash if a camera is closed
        # while another thread is still reading from it.
        self.source.release()
        self._save()

    def _save(self) -> list[Event] | None:
        """Close the files and return the last events, or None if somebody else has done that."""
        with self._lock:
            if self._saved:
                return None
            self._saved = True
        return self.analytics.finish()

    def tick(self) -> None:
        """Process one frame and publish the results."""
        self._use_new_layout()
        if self._finished:
            if not self.is_sample or time.monotonic() < self._finished_at + SAMPLE_PAUSE_S:
                return
            self._start_over()
        if self.pipeline is None:
            self.pipeline = self._begin()

        ok, frame = self.source.read()
        with self._lock:
            self._no_picture = not ok
        if ok and frame is not None:
            self._publish(frame, self._process(self.pipeline, frame))
        elif not self.source.is_live:
            self._finish()

    def _begin(self) -> Pipeline:
        """Set all counts to zero and open the output files."""
        exporters = self.open_exporters()
        self.heatmap = HeatmapAccumulator()
        self._next_heatmap_at = 0.0
        self.analytics = AnalyticsManager(self._analyzers(), exporters)
        self.page = PageStats(self.duration)
        return Pipeline(
            self.detector,
            build_tracker(self.config),
            analytics_manager=self.analytics,
            detect_every=self.detect_every or 1,
            show_trails=self.config.visualization.show_trails,
        )

    def _process(self, pipeline: Pipeline, frame: np.ndarray) -> ProcessResult:
        if self.detect_every is None:
            self.detect_every = measure_detect_every(self.detector, frame, self.source.fps)
            pipeline.detect_every = self.detect_every
        try:
            result = pipeline.process_frame(frame, timestamp=self.source.timestamp)
        except Exception as error:
            with self._lock:
                self._final_problem = (
                    f"The counts are incomplete, because a frame was skipped: {describe(error)}"
                )
            raise
        self.page.add(result.events, self.source.timestamp)
        return result

    def _publish(self, frame: np.ndarray, result: ProcessResult) -> None:
        now = time.monotonic()
        heatmap_jpeg = self._heatmap_jpeg
        if now >= self._next_heatmap_at:
            self._next_heatmap_at = now + HEATMAP_EVERY_S
            heatmap_jpeg = to_jpeg(self.heatmap.overlay(frame))
        jpeg = to_jpeg(result.frame)
        stats = self.page.numbers(result, self.analytics.analyzers)
        with self._lock:
            self._stats, self._jpeg, self._heatmap_jpeg = stats, jpeg, heatmap_jpeg
            self._clean_frame = frame
            self._last_frame_at = now
            self._picture_number += 1

    def _finish(self) -> None:
        """The video has ended: close the files and publish the last events."""
        self.page.add(self._save() or [], self.source.timestamp)
        problem = None
        if self.analytics.problems:
            problem = f"Not everything was saved: {self.analytics.problems[0]}"
        if early := ended_early(self.source):
            problem = f"The counts are incomplete: {early}"
            logger.warning(problem)
        self._finished_at = time.monotonic()
        speeds = {a.name: a.average_speed for a in self.analytics.analyzers if isinstance(a, Zone)}
        with self._lock:
            self._finished = True
            self._final_problem = self._final_problem or problem
            # Vehicles that were still in a zone got their speed only now.
            zones = self._stats.get("zones", [])
            zones = [{**zone, "average_kmh": speeds.get(zone["name"])} for zone in zones]
            self._stats = {**self._stats, "zones": zones, "events": list(self.page.events)}

    def _start_over(self) -> None:
        """Count a video again from its first frame."""
        self.source.rewind()  # first, because this fails if the file has been moved
        if hasattr(self.detector, "rewind"):
            self.detector.rewind()
        if not self._saved:
            self.analytics.discard()
        self.analytics = AnalyticsManager()
        self.pipeline = None
        with self._lock:
            self._finished = self._saved = False
            self._final_problem = None

    def _use_new_layout(self) -> None:
        """Switch to edited lines and zones, if there are any."""
        if self.pipeline is None or not self._layout_changed:
            return
        if self.source.is_live:
            events = self.analytics.replace(self._analyzers())
            self.page.add(events, self.source.timestamp)
        else:
            self._start_over()

    def _analyzers(self) -> list[Analyzer]:
        """The counters for the current layout. Lines and zones that didn't move are kept."""
        with self._lock:
            layout = self.layout
            self._layout_changed = False
        counters = layout.analyzers(self.config.tracker.max_age, self.analytics.analyzers)
        return [*counters, self.heatmap]

    def change_layout(self, layout: Layout) -> None:
        """Use another layout from the next frame on, and save it if there is a file for it."""
        layout = layout.scaled_to(self.source.width, self.source.height)
        with self._lock:  # around both, so that the file and the count can't differ
            if self.layout_file:
                layout.save(self.layout_file)
            self.layout = layout
            self._layout_changed = True
            self._layout_version += 1

    @property
    def mode(self) -> str:
        """sample, video or camera."""
        if self.is_sample:
            return "sample"
        return "camera" if self.source.is_live else "video"

    def status(self) -> str:
        """warming, ok, no signal, finished or error."""
        if self._error or (self._finished and self._final_problem):
            return "error"
        if self._finished:
            return "finished"
        if self._last_frame_at is None:
            return "no signal" if self._no_picture else "warming"
        silent = time.monotonic() - self._last_frame_at > NO_SIGNAL_AFTER_S
        return "no signal" if silent and self.source.is_live else "ok"

    def stats(self) -> dict:
        """The latest numbers, and how the engine is doing."""
        with self._lock:
            return {
                "status": self.status(),
                "error": self._error or (self._final_problem if self._finished else None),
                "mode": self.mode,
                "source": self.source.name,
                "duration": self.duration,
                "detect_every": self.detect_every,
                "layout_version": self._layout_version,
                **self._stats,
            }

    def latest(self) -> tuple[int, bytes | None]:
        """The newest picture as a JPEG, after a number that goes up with every picture."""
        with self._lock:
            return self._picture_number, self._jpeg

    def clean_jpeg(self) -> bytes | None:
        """The newest picture without anything drawn on it."""
        with self._lock:
            frame = self._clean_frame
        return None if frame is None else to_jpeg(frame)

    def heatmap_jpeg(self) -> bytes | None:
        with self._lock:
            return self._heatmap_jpeg


def describe(error: Exception) -> str:
    """The message of an error, or its type if it has none."""
    return str(error) or type(error).__name__


def to_jpeg(picture: np.ndarray) -> bytes:
    height, width = picture.shape[:2]
    if width > STREAM_WIDTH:
        size = (STREAM_WIDTH, round(height * STREAM_WIDTH / width))
        picture = cv2.resize(picture, size, interpolation=cv2.INTER_LINEAR)  # AREA is 3x slower
    _, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return data.tobytes()


def sample_engine() -> DashboardEngine:
    """The clip that comes with FlowCount, with the boxes that YOLO found in it earlier."""
    source = create_video_source(str(sample.VIDEO))
    source.name = "I-580 in Richmond, California"
    return DashboardEngine(
        source, sample.RecordedBoxes(), Layout.load(sample.LAYOUT), is_sample=True
    )
