"""Hands every frame to all counters, exporters and the clip recorder."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Sequence

import numpy as np

from ..visualization import Canvas
from .base import Analyzer, Event, FrameContext
from .recorder import EventClipRecorder

logger = logging.getLogger(__name__)


class AnalyticsManager:
    """Holds the counters, the exporters and the clip recorder for the Pipeline."""

    def __init__(
        self,
        analyzers: Sequence[Analyzer] = (),
        exporters: Sequence = (),
        recorder: EventClipRecorder | None = None,
    ):
        self.analyzers = list(analyzers)
        self.exporters = list(exporters)
        self.recorder = recorder
        self.problems: list[Exception] = []  # what went wrong in finish()

    def update(self, ctx: FrameContext) -> list[Event]:
        """Count this frame, export it, and return what happened in it."""
        events = [event for analyzer in self.analyzers for event in analyzer.update(ctx)]
        for exporter in self.exporters:
            exporter.write_tracks(ctx)
        self._publish(events)
        return events

    def _publish(self, events: list[Event]) -> None:
        for event in events:
            logger.info("%s", event.summary())
        if events:
            for exporter in self.exporters:
                exporter.write_events(events)

    def draw(self, canvas: Canvas) -> None:
        for analyzer in self.analyzers:
            analyzer.draw(canvas)

    def record(self, frame: np.ndarray, events: list[Event], timestamp: float) -> None:
        """Offer the finished picture to the clip recorder."""
        if self.recorder is not None:
            self.recorder.process(frame, events, timestamp)

    def finish(self) -> list[Event]:
        """Call once at the end: closes open zone visits, files and clips.

        If the disk is full, the rest is still finished. ``problems`` says what went
        wrong, and ``exporters`` keeps only those whose files are complete.
        """
        events = self.finish_some(self.analyzers)
        self.exporters = [exporter for exporter in self.exporters if self.attempt(exporter.close)]
        if self.recorder is not None:
            self.attempt(self.recorder.close)
        return events

    def finish_some(self, analyzers: Sequence[Analyzer]) -> list[Event]:
        """Close and export the zone visits that are still open in these."""
        events = [event for analyzer in analyzers for event in analyzer.finish()]
        self.attempt(lambda: self._publish(events))
        return events

    def attempt(self, step: Callable[[], None]) -> bool:
        try:
            step()
        except (OSError, sqlite3.Error) as problem:
            logger.error("Could not finish saving: %s", problem)
            self.problems.append(problem)
            return False
        return True

    def discard(self) -> None:
        """Stop without keeping this run: the numbers of half a video would be wrong."""
        for exporter in self.exporters:
            exporter.discard()

    def report(self) -> str:
        """What was counted, as text for the end of a run."""
        parts = [analyzer.report() for analyzer in self.analyzers]
        return "\n\n".join(part for part in parts if part)
