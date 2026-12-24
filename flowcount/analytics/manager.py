"""Hands every frame to all counters, exporters and the clip recorder."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Sequence

import numpy as np

from ..visualization import Canvas
from .base import ENDED_BY_EXIT, Analyzer, Event, FrameContext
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
        self._log(events)
        for exporter in self.exporters:
            exporter.write_tracks(ctx)
            if events:
                exporter.write_events(events)
        return events

    @staticmethod
    def _log(events: list[Event]) -> None:
        for event in events:
            if event.kind not in ENDED_BY_EXIT:
                logger.info("%s", event.summary())

    def draw(self, canvas: Canvas) -> None:
        for analyzer in self.analyzers:
            analyzer.draw(canvas)

    def record(self, frame: np.ndarray, events: list[Event], timestamp: float) -> None:
        """Offer the finished picture to the clip recorder."""
        if self.recorder is not None:
            self.recorder.process(frame, events, timestamp)

    def replace(self, analyzers: Sequence[Analyzer]) -> list[Event]:
        """Go on with these instead, and close the visits in zones that are gone."""
        gone = [analyzer for analyzer in self.analyzers if analyzer not in analyzers]
        self.analyzers = list(analyzers)
        events = [event for analyzer in gone for event in analyzer.finish()]
        self._log(events)
        for exporter in self.exporters:
            exporter.write_events(events)
        return events

    def finish(self) -> list[Event]:
        """Call once at the end: closes open zone visits, files and clips.

        If the disk is full, the rest is still finished. ``problems`` says what went
        wrong, and ``exporters`` keeps only those whose files are complete.
        """
        events = [event for analyzer in self.analyzers for event in analyzer.finish()]
        self._log(events)
        complete = []
        for exporter in self.exporters:  # one by one: the disk of only one of them may be full
            is_written = not events or self.attempt(exporter.write_events, events)
            if self.attempt(exporter.close) and is_written:
                complete.append(exporter)
        self.exporters = complete
        if self.recorder is not None:
            self.attempt(self.recorder.close)
        return events

    def attempt(self, step: Callable[..., None], *arguments) -> bool:
        """Do one step of the saving. If it fails, note why, so that the rest can go on."""
        try:
            step(*arguments)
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
