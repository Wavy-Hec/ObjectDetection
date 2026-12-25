"""The classes and functions that all analyzers use."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..visualization import Canvas

Point = tuple[float, float]


@dataclass
class FrameContext:
    """Everything an analyzer needs about the current frame."""

    tracks: list[Any]  # flowcount.tracker.Track, or anything with the same attributes
    frame_index: int
    timestamp: float  # seconds: video time for files, clock time for cameras
    frame: np.ndarray | None = None  # with nothing drawn on it


# Events that somebody should look at. When an alert is over, there is another event with
# "_clear" at the end of its name. Only "wrong_way" has none.
ALERTS = frozenset({"wrong_way", "dwell", "stalled", "intrusion", "congestion", "debris"})

# These always come together with a zone_exit, so the log and the dashboard don't list them.
ENDED_BY_EXIT = frozenset({"dwell_clear", "intrusion_clear"})


@dataclass
class Event:
    """Something that happened, such as a crossing."""

    kind: str  # "line_cross", "zone_enter", "zone_exit", one of ALERTS, or "dwell_clear" etc.
    track_id: int  # for "debris", a number of its own
    class_label: str
    frame_index: int
    timestamp: float
    data: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """What happened, in words."""
        vehicle = f"{self.class_label} {self.track_id}"
        line, zone = self.data.get("line"), self.data.get("zone")
        direction, dwell = self.data.get("direction"), how_long(self.data.get("dwell_s", 0))
        vehicles, speed = self.data.get("vehicles"), self.data.get("speed_kmh")
        at_speed = f" at {speed:.0f} km/h" if speed is not None else ""
        return {
            "line_cross": f"{vehicle} crossed {line} ({direction})",
            "wrong_way": f"{vehicle} went the wrong way over {line}",
            "zone_enter": f"{vehicle} entered {zone}",
            "zone_exit": f"{vehicle} left {zone} after {dwell}{at_speed}",
            "dwell": f"{vehicle} has been in {zone} for {dwell}",
            "dwell_clear": f"{vehicle} is no longer in {zone}",
            "stalled": f"{vehicle} has stood still in {zone} for {dwell}",
            "stalled_clear": f"{vehicle} no longer stands in {zone}, after {dwell}",
            "intrusion": f"{vehicle} is in {zone}",
            "intrusion_clear": f"{vehicle} is no longer in {zone}, after {dwell}",
            "congestion": f"{vehicles} vehicles stand still in {zone}",
            "congestion_clear": f"the queue in {zone} is gone after {dwell}",
            "debris": f"something has been lying in {zone} for {dwell}",
            "debris_clear": f"what was lying in {zone} is gone after {dwell}",
        }.get(self.kind, f"{vehicle}: {self.kind}")


class Analyzer(ABC):
    """Measures one thing about the vehicles. Make a subclass to measure something new."""

    @abstractmethod
    def update(self, ctx: FrameContext) -> list[Event]:
        """Look at the tracks of one frame, and return what happened."""

    def draw(self, canvas: Canvas) -> None:  # noqa: B027 (optional)
        """Draw onto the frame, if there is something to show. The pixels are canvas.frame."""

    def finish(self) -> list[Event]:
        """Called once at the end. Returns the last events."""
        return []

    def remove(self) -> list[Event]:
        """Called instead if the dashboard takes it out while the counting goes on."""
        return self.finish()

    def report(self) -> str:
        """Text for the summary at the end. Can be empty."""
        return ""


def how_long(seconds: float) -> str:
    """A length of time in words: "42 s", or "12:30 min" from 100 seconds on."""
    seconds = round(seconds)
    return f"{seconds} s" if seconds < 100 else f"{seconds // 60}:{seconds % 60:02} min"


def box_size(track) -> float:
    """Shorter side of a track's box, in pixels. Margins are a fraction of it."""
    x1, y1, x2, y2 = track.bbox
    return min(x2 - x1, y2 - y1)


def orient(a: Point, b: Point, c: Point) -> float:
    """The cross product of a -> b and a -> c, which says on which side of a -> b c is.

    It is positive on the right-hand side when walking from a to b, as seen on the screen,
    where y points down. Divided by the length of a -> b, it is the distance from the line.
    """
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    """True if the segment p1-p2 crosses the segment p3-p4."""
    d1 = orient(p3, p4, p1)
    d2 = orient(p3, p4, p2)
    d3 = orient(p1, p2, p3)
    d4 = orient(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))
