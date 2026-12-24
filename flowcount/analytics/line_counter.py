"""Counting lines: how many vehicles crossed, in each direction.

A vehicle is counted when the middle of its box is past the line by LINE_MARGIN. Boxes jitter
by a pixel or two, so without a margin a vehicle waiting on the line would be counted again
and again. It can be counted once more after it has moved away.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..boxes import is_elsewhere
from ..visualization import Canvas
from .base import Analyzer, Event, FrameContext, Point, box_size, orient, segments_intersect

# How far past the line the middle of a box must be, as a fraction of the box's shorter side.
LINE_MARGIN = 0.1


class LineCrossingCounter(Analyzer):
    # Forget a vehicle this many frames after it was last seen, so that memory use stays
    # constant. Layout makes it longer if the tracker's max_age is.
    FORGET_AFTER_FRAMES = 300

    # How long the line stays red after a wrong-way crossing.
    ALERT_FLASH_FRAMES = 30

    def __init__(
        self,
        p1: Point,
        p2: Point,
        name: str = "line",
        classes: set[str] | None = None,
        expected_direction: str | None = None,
    ):
        """
        Args:
            p1, p2: Endpoints of the counting line, in pixels. Standing at p1
                and looking at p2, "in" is the right-hand side. Swap the two
                points to swap "in" and "out".
            name: Label for this line (used in events and overlay).
            classes: Count only these class labels (None = all).
            expected_direction: "in" or "out". A crossing in the opposite
                direction also returns a ``wrong_way`` event, and the line
                is drawn in red for a moment.
        """
        if expected_direction not in (None, "in", "out"):
            raise ValueError("expected_direction must be 'in', 'out' or None")
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        if self.p1 == self.p2:
            raise ValueError("a counting line needs two different points")
        self.name = name
        self.classes = classes
        self.expected_direction = expected_direction
        # direction -> class label -> number of vehicles
        self.counts: dict[str, dict[str, int]] = {"in": defaultdict(int), "out": defaultdict(int)}
        self.wrong_way = 0
        # track id -> (center, side) when it was last past the margin, or when it was first seen
        self._last_clear: dict[int, tuple[Point, str]] = {}
        self._last_seen: dict[int, int] = {}  # track id -> frame index
        self._counted: dict[int, list[float]] = {}  # track id -> its box when it was counted
        self.forget_after = self.FORGET_AFTER_FRAMES
        self._alert_until_frame = -1
        self._frame_index = 0
        self._first_frame: int | None = None  # when this line started counting

    @property
    def total_in(self) -> int:
        return sum(self.counts["in"].values())

    @property
    def total_out(self) -> int:
        return sum(self.counts["out"].values())

    def signed_distance(self, point: Point) -> float:
        """Pixels from the line, as if it had no ends. Positive on the "in" side."""
        length = float(np.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]))
        return orient(self.p1, self.p2, point) / length

    def update(self, ctx: FrameContext) -> list[Event]:
        events: list[Event] = []
        self._frame_index = ctx.frame_index
        if self._first_frame is None:
            self._first_frame = ctx.frame_index
        for track in ctx.tracks:
            if self.classes and track.class_label not in self.classes:
                continue
            self._last_seen[track.id] = ctx.frame_index
            side = self._crossed_to(track, ctx)
            if side is None:
                continue
            self._counted[track.id] = track.bbox
            self.counts[side][track.class_label] += 1
            events.append(self._event("line_cross", track, side, ctx))
            if self.expected_direction and side != self.expected_direction:
                self.wrong_way += 1
                self._alert_until_frame = ctx.frame_index + self.ALERT_FLASH_FRAMES
                events.append(self._event("wrong_way", track, side, ctx))

        self._forget_old(ctx.frame_index)
        return events

    def _forget_old(self, frame_index: int) -> None:
        for track_id, last_seen in list(self._last_seen.items()):
            if frame_index - last_seen > self.forget_after:
                del self._last_seen[track_id]
                self._last_clear.pop(track_id, None)
                self._counted.pop(track_id, None)

    def _crossed_to(self, track, ctx: FrameContext) -> str | None:
        """The side a vehicle has just crossed to, "in" or "out", or None if it hasn't."""
        center = track.get_center()
        distance = self.signed_distance(center)
        side = "in" if distance > 0 else "out"

        if track.id not in self._last_clear:
            origin = self._where_it_came_from(track, ctx)
            offset = self.signed_distance(origin)
            if offset == 0:
                return None  # exactly on the line: wait for the next frame
            self._last_clear[track.id] = (origin, "in" if offset > 0 else "out")
        old_center, old_side = self._last_clear[track.id]

        # A counted vehicle has to move away before it can be counted again. Until then, its
        # box only jumps to the other side because something hides a part of it.
        if track.id in self._counted:
            is_off_the_line = abs(distance) >= self._reach(track)
            if is_off_the_line and is_elsewhere(track.bbox, self._counted[track.id]):
                del self._counted[track.id]
            elif side != old_side:
                return None

        if abs(distance) < LINE_MARGIN * box_size(track):
            return None
        self._last_clear[track.id] = (center, side)
        # A line has two ends, and driving around them is not crossing it.
        if side != old_side and segments_intersect(old_center, center, self.p1, self.p2):
            return side
        return None

    def _reach(self, track) -> float:
        """How far a vehicle's box extends from its middle toward the line.

        That is half its width and height, projected onto the direction at right angles to
        the line. For a level line it is half the height.
        """
        x1, y1, x2, y2 = track.bbox
        across, down = abs(self.p2[0] - self.p1[0]), abs(self.p2[1] - self.p1[1])
        return ((x2 - x1) * down + (y2 - y1) * across) / 2 / float(np.hypot(across, down))

    def _where_it_came_from(self, track, ctx: FrameContext) -> Point:
        """Where a vehicle was when it was first detected.

        The tracker shows a vehicle only after a few detections, and a fast one can cross in
        that time. If the line is newer than the vehicle, because it was just drawn in the
        dashboard, this is where the vehicle is now.
        """
        first_frame = ctx.frame_index - track.age
        if track.history and first_frame >= self._first_frame:
            return track.history[0]
        return track.get_center()

    def _event(self, kind: str, track, direction: str, ctx: FrameContext) -> Event:
        return Event(
            kind=kind,
            track_id=track.id,
            class_label=track.class_label,
            frame_index=ctx.frame_index,
            timestamp=ctx.timestamp,
            data={"line": self.name, "direction": direction},
        )

    def report(self) -> str:
        """A table with one row per class, and the total."""
        labels = sorted({*self.counts["in"], *self.counts["out"]})
        rows = [(label, self.counts["in"][label], self.counts["out"][label]) for label in labels]
        rows.append(("total", self.total_in, self.total_out))
        lines = [f"{self.name:<20}{'in':>7}{'out':>7}"]
        lines += [f"  {name:<18}{ins:>7,}{outs:>7,}" for name, ins, outs in rows]
        if self.expected_direction:
            lines.append(f"  {'wrong way':<18}{self.wrong_way:>7,}")
        return "\n".join(lines)

    def draw(self, canvas: Canvas) -> None:
        alert = self._frame_index <= self._alert_until_frame
        canvas.count_line(self.p1, self.p2, self.name, self.total_in, self.total_out, alert)
