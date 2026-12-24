"""Counting lines: how many vehicles went across, each way.

A vehicle is counted when the middle of its box has clearly left the line behind.
A box moves by a pixel or two even when the vehicle stands still. Without a margin,
a bus waiting on the line would be counted in and out again for as long as it waits.
For the same reason a vehicle is only counted again after it has left the line behind.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..boxes import is_elsewhere
from ..visualization import Canvas
from .base import Analyzer, Event, FrameContext, Point, box_size, orient, segments_intersect

# How far past the line a vehicle's center must be before it counts, as a
# fraction of its box's shorter side.
LINE_MARGIN = 0.1


class LineCrossingCounter(Analyzer):
    # Forget a vehicle this many frames after it was last seen, to keep memory
    # small. Layout makes it longer if the tracker's max_age is.
    FORGET_AFTER_FRAMES = 300

    # How long the overlay stays red after a wrong-way crossing.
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
            p1, p2: Endpoints of the counting line (image coordinates). Standing
                at p1 and looking at p2, "in" is the right-hand side. Swap the
                two points to swap "in" and "out".
            name: Label for this line (used in events and overlay).
            classes: Restrict counting to these class labels (None = all).
            expected_direction: "in" or "out". Crossings in the opposite
                direction additionally emit a ``wrong_way`` event and turn the
                drawn line red for a moment.
        """
        if expected_direction not in (None, "in", "out"):
            raise ValueError("expected_direction must be 'in', 'out', or None")
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        if self.p1 == self.p2:
            raise ValueError("a counting line needs two different points")
        self.name = name
        self.classes = classes
        self.expected_direction = expected_direction
        # counts[direction][class_label] = n
        self.counts: dict[str, dict[str, int]] = {"in": defaultdict(int), "out": defaultdict(int)}
        self.wrong_way = 0
        # track_id -> (center, side) when first seen, then whenever it is clear of the line
        self._last_clear: dict[int, tuple[Point, str]] = {}
        self._last_seen: dict[int, int] = {}  # track_id -> frame_index
        self._counted: dict[int, list[float]] = {}  # track_id -> its box when it was counted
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
        """Pixels from the (infinitely extended) line; positive on the "in" side."""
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
            center = track.get_center()
            distance = self.signed_distance(center)
            side = "in" if distance > 0 else "out"
            before = self._last_clear.get(track.id)
            if before is None:
                # First sighting: note its side even if it is close to the line,
                # or a vehicle first picked up right beside it is never counted.
                origin = self._where_it_came_from(track, ctx)
                offset = self.signed_distance(origin)
                if offset == 0:
                    continue
                before = (origin, "in" if offset > 0 else "out")
                self._last_clear[track.id] = before
            if counted_at := self._counted.get(track.id):
                if abs(distance) >= self._reach(track) and is_elsewhere(track.bbox, counted_at):
                    del self._counted[track.id]  # it has left the line behind, and may come back
                elif side != before[1]:
                    continue  # it still stands there, and something hides a part of it
            if abs(distance) < LINE_MARGIN * box_size(track):
                continue  # on the line: wait until it is clearly on one side
            self._last_clear[track.id] = (center, side)
            if before[1] == side:
                continue
            if not segments_intersect(before[0], center, self.p1, self.p2):
                continue  # changed sides by driving around the end of the line

            self._counted[track.id] = track.bbox
            self.counts[side][track.class_label] += 1
            events.append(self._event("line_cross", track, side, ctx))
            if self.expected_direction and side != self.expected_direction:
                self.wrong_way += 1
                self._alert_until_frame = ctx.frame_index + self.ALERT_FLASH_FRAMES
                events.append(self._event("wrong_way", track, side, ctx))

        for tid, seen in list(self._last_seen.items()):
            if ctx.frame_index - seen > self.forget_after:
                del self._last_seen[tid]
                self._last_clear.pop(tid, None)
                self._counted.pop(tid, None)
        return events

    def _reach(self, track) -> float:
        """How far a vehicle's box extends from its center toward the line."""
        x1, y1, x2, y2 = track.bbox
        across, down = abs(self.p2[0] - self.p1[0]), abs(self.p2[1] - self.p1[1])
        return ((x2 - x1) * down + (y2 - y1) * across) / 2 / float(np.hypot(across, down))

    def _where_it_came_from(self, track, ctx: FrameContext) -> Point:
        """Where a vehicle was before this line first saw it.

        The tracker shows a vehicle only after a few detections, and a fast one
        can cross in that time, so go back to where it was first detected. Not
        for a vehicle older than the line itself (one just drawn in the
        dashboard): whatever it did before that doesn't count.
        """
        born = ctx.frame_index - track.age
        return (
            track.history[0] if track.history and born >= self._first_frame else track.get_center()
        )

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
        """A small table: one row per class, then the total."""
        labels = sorted({*self.counts["in"], *self.counts["out"]})
        rows = [(label, self.counts["in"][label], self.counts["out"][label]) for label in labels]
        lines = [f"{self.name:<20}{'in':>7}{'out':>7}"]
        lines += [
            f"  {name:<18}{ins:>7,}{outs:>7,}"
            for name, ins, outs in [*rows, ("total", self.total_in, self.total_out)]
        ]
        if self.expected_direction:
            lines.append(f"  {'wrong way':<18}{self.wrong_way:>7,}")
        return "\n".join(lines)

    def draw(self, canvas: Canvas) -> None:
        alert = self._frame_index <= self._alert_until_frame
        canvas.count_line(self.p1, self.p2, self.name, self.total_in, self.total_out, alert)
