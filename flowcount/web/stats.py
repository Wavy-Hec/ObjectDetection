"""The numbers on the dashboard: counts, zones, the latest events and the chart."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence

from ..analytics import ALERTS, Event, LineCrossingCounter, Zone
from ..analytics.base import ENDED_BY_EXIT, Analyzer
from ..pipeline import ProcessResult

EVENTS_KEPT = 30

# The chart has one column for each of these many seconds.
COLUMN_SECONDS = (5, 10, 30, 60, 300, 600, 1800, 3600)
CAMERA_COLUMN_S = 60
MAX_VIDEO_COLUMNS = 20
COLUMNS_KEPT = 60


class PageStats:
    """The numbers of one run. A video that is counted again gets a new PageStats."""

    def __init__(self, duration: float):
        """``duration`` is the length of the video in seconds, or 0 for a camera."""
        self.column_s = column_length(duration)
        self.since = time.time()  # when counting started
        self.timestamp = 0.0  # of the latest frame
        self.events: deque[dict] = deque(maxlen=EVENTS_KEPT)
        self.history: deque[list] = deque(maxlen=COLUMNS_KEPT)  # [start, in, out]

    def add(self, events: list[Event], timestamp: float) -> None:
        """Add the events of a frame to the list and to the chart."""
        self.timestamp = timestamp
        start = timestamp // self.column_s * self.column_s
        if not self.history or start > self.history[-1][0]:
            self.history.append([start, 0, 0])
        for event in events:
            if event.kind in ENDED_BY_EXIT:
                continue
            if event.kind == "line_cross":
                index = 1 if event.data["direction"] == "in" else 2
                self.history[-1][index] += 1
            self.events.append(
                {
                    "time": timestamp,
                    "kind": event.kind,
                    "text": event.summary(),
                    "where": event.data.get("line") or event.data.get("zone"),
                    "alert": event.kind in ALERTS,
                }
            )

    def numbers(self, result: ProcessResult, analyzers: Sequence[Analyzer]) -> dict:
        """Everything the page shows about a frame, ready to be sent as JSON."""
        lines = [a for a in analyzers if isinstance(a, LineCrossingCounter)]
        zones = [a for a in analyzers if isinstance(a, Zone)]
        return {
            "since": self.since,
            "time": self.timestamp,
            "fps": round(result.fps, 1),
            "frame": result.frame_index,
            "tracks": len(result.tracks),
            "counts": {
                "in": sum(line.total_in for line in lines),
                "out": sum(line.total_out for line in lines),
                "by_class": count_by_class(lines),
            },
            "lines": [
                {"name": line.name, "in": line.total_in, "out": line.total_out} for line in lines
            ],
            "zones": [
                {
                    "name": zone.name,
                    "inside": zone.inside,
                    "longest_s": round(zone.longest_stay, 1),
                    "average_kmh": zone.average_speed,
                    "alert": zone.alert,
                }
                for zone in zones
            ],
            "column_s": self.column_s,
            "history": [list(column) for column in self.history],
            "events": list(self.events),
        }


def column_length(duration: float) -> int:
    """How many seconds one column of the chart stands for."""
    if not duration:
        return CAMERA_COLUMN_S
    for seconds in COLUMN_SECONDS:
        if duration / seconds <= MAX_VIDEO_COLUMNS:
            return seconds
    return COLUMN_SECONDS[-1]


def count_by_class(lines: list[LineCrossingCounter]) -> dict[str, dict[str, int]]:
    """All lines added up, like {"car": {"in": 3, "out": 1}}."""
    counts: dict[str, dict[str, int]] = {}
    for line in lines:
        for direction in ("in", "out"):
            for label, n in line.counts[direction].items():
                counts.setdefault(label, {"in": 0, "out": 0})[direction] += n
    return counts
