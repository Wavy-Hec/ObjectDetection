"""The classes and functions that all analyzers use."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..visualization import Canvas

Point = tuple[float, float]


@dataclass
class FrameContext:
    """Everything an analyzer needs about the current frame."""

    tracks: list[Any]  # flowcount.tracker.Track, or anything shaped like it
    frame_index: int
    timestamp: float  # seconds: video time for files, clock time for cameras
    frame: np.ndarray | None = None  # as it came from the camera, nothing drawn on it


# Events that somebody should look at. When one is over, there is another event with "_clear"
# at the end of its name, except for wrong-way drivers.
ALERTS = frozenset({"wrong_way", "dwell", "stalled", "intrusion", "congestion"})

# These always come together with a zone_exit, so the log and the dashboard don't list them.
ENDED_BY_EXIT = frozenset({"dwell_clear", "intrusion_clear"})


@dataclass
class Event:
    """Something that happened, such as a crossing."""

    kind: str  # "line_cross", "zone_enter", "zone_exit", one of ALERTS, or "dwell_clear" etc.
    track_id: int
    class_label: str
    frame_index: int
    timestamp: float
    data: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """What happened, in words."""
        who = f"{self.class_label} {self.track_id}"
        line, zone = self.data.get("line"), self.data.get("zone")
        direction, dwell = self.data.get("direction"), how_long(self.data.get("dwell_s", 0))
        vehicles = self.data.get("vehicles")
        return {
            "line_cross": f"{who} crossed {line}, {direction}",
            "wrong_way": f"{who} went the wrong way over {line}",
            "zone_enter": f"{who} entered {zone}",
            "zone_exit": f"{who} left {zone} after {dwell}",
            "dwell": f"{who} has been in {zone} for {dwell}",
            "dwell_clear": f"{who} is no longer in {zone}",
            "stalled": f"{who} has stood still in {zone} for {dwell}",
            "stalled_clear": f"{who} no longer stands in {zone}, after {dwell}",
            "intrusion": f"{who} is in {zone}",
            "intrusion_clear": f"{who} is no longer in {zone}, after {dwell}",
            "congestion": f"{vehicles} vehicles stand still in {zone}",
            "congestion_clear": f"the queue in {zone} is gone after {dwell}",
        }.get(self.kind, f"{who}: {self.kind}")


class Analyzer(ABC):
    """Measures something about the vehicles. Make a subclass to measure something new."""

    @abstractmethod
    def update(self, ctx: FrameContext) -> list[Event]:
        """Look at the tracks of one frame, and return what happened."""

    def draw(self, canvas: Canvas) -> None:  # noqa: B027 (optional)
        """Draw onto the picture, if there is something to show. The pixels are canvas.frame."""

    def finish(self) -> list[Event]:
        """Called once at the end; return any last events."""
        return []

    def report(self) -> str:
        """Text for the summary at the end, or nothing."""
        return ""


def how_long(seconds: float) -> str:
    """A length of time in words: "42 s", or "12:30 min" once it gets long."""
    seconds = round(seconds)
    return f"{seconds} s" if seconds < 100 else f"{seconds // 60}:{seconds % 60:02} min"


def box_size(track) -> float:
    """Shorter side of a track's box, in pixels. Margins are a fraction of it."""
    x1, y1, x2, y2 = track.bbox
    return min(x2 - x1, y2 - y1)


def orient(a: Point, b: Point, c: Point) -> float:
    """Which side of the line a -> b the point c is on.

    Positive is the right-hand side when walking from a to b, as seen on screen
    (image coordinates have y pointing down). The size is twice the area of abc.
    """
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    """True if the path p1-p2 crosses the line p3-p4."""
    d1 = orient(p3, p4, p1)
    d2 = orient(p3, p4, p2)
    d3 = orient(p1, p2, p3)
    d4 = orient(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def save_picture(path: str | Path, picture: np.ndarray | None) -> bool:
    """Write a picture, creating its folder. False if there is no picture to write."""
    if picture is None:
        return False
    check_picture_name(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), picture):
        raise OSError(f"cannot write a picture to {path}")
    return True


def check_picture_name(path: str | Path) -> None:
    if not str(path).lower().endswith((".jpg", ".jpeg", ".png")):
        raise ValueError(f"cannot write a picture to {path} (use a name ending in .jpg or .png)")
