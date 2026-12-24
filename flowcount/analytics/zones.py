"""Zones: how many vehicles are inside an area, and how long each one stays.

A vehicle is inside when the point where it touches the road is: the middle of
its box's lower edge. The middle of the box won't do, because a tall truck in the
next lane would then count too.

One stay is one visit. A parked car whose box trembles across the zone's edge, or
that is hidden for a moment by something driving past, hasn't left. The same goes
if it comes back with a new number, or if YOLO sees it as two vehicles for a while,
as it does with a truck and its trailer.

Times come from ``FrameContext.timestamp``: video time for files, clock time for
cameras.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..boxes import share_inside
from ..visualization import Canvas
from .base import Analyzer, Event, FrameContext, Point, box_size, how_long

# How far outside the edge counts as having left, as a fraction of the box's
# shorter side (the same idea, and the same value, as a line's margin).
EXIT_MARGIN = 0.1

# A vehicle hasn't moved while at least this much of its box lies where it was, and two
# boxes are in the same place if this much of one lies inside the other. The box of a
# parked car changes a lot: a truck passing in front hides half of it, or YOLO draws it
# around the trailer as well.
SAME_PLACE = 0.5

# A vehicle that drives away from a low camera gets smaller, and its box stays inside the
# old one. So it has also driven off when three sides of the box have moved by more than
# this fraction of its size. Something in front of a parked car moves only one or two.
SIDE_MOVED = 0.2

# Two vehicles that can both be seen are one only if this much of one box lies inside the
# other. In a row of parked cars, each box covers half of the next. For trucks and buses
# SAME_PLACE is enough, because YOLO may see a truck and its trailer apart.
SAME_VEHICLE = 0.8

# A vehicle that was standing may be hidden for as long as it has stood there, but for
# no more than this many seconds. After that it has left.
LONGEST_HIDDEN_S = 10

# More seconds than this between two frames only mean that the computer's clock was
# set. A small computer without a battery does that a while after it has started.
CLOCK_WAS_SET_S = 3600


@dataclass(eq=False)
class _Visit:
    """One vehicle's stay."""

    track_id: int  # its number when it came in
    class_label: str
    began: int  # frame numbers
    last_seen_frame: int
    last_seen: float  # timestamp
    box: list[float]  # where it was then
    place: list[float]  # its box where it stands, or last stood
    stood_since: float = 0.0  # seconds into its stay when it came to that place
    stay: float = 0.0  # seconds
    numbers: dict[int, int] = field(default_factory=dict)  # track id -> last seen in this frame
    alerted: bool = False

    def has_moved(self, track) -> bool:
        """Seen somewhere else. That it is expected somewhere else is not enough."""
        return track.time_since_update == 0 and share_inside(track.bbox, self.place) < SAME_PLACE

    def has_driven_off(self, track) -> bool:
        """It has moved, or it is farther away and its box still lies inside the old one."""
        x1, y1, x2, y2 = self.place
        sizes = (x2 - x1, y2 - y1) * 2
        sides = zip(track.bbox, self.place, sizes, strict=True)
        moved = sum(abs(now - then) > SIDE_MOVED * size for now, then, size in sides)
        return self.has_moved(track) or (track.time_since_update == 0 and moved >= 3)

    def shares_place(self, box: Sequence[float]) -> float:
        """How much of a box lies where this vehicle is, or the other way round."""
        return max(
            max(share_inside(box, here), share_inside(here, box)) for here in (self.box, self.place)
        )

    def see(self, track, ctx: FrameContext) -> None:
        self.class_label = track.class_label
        passed = ctx.timestamp - self.last_seen
        if 0 < passed < CLOCK_WAS_SET_S:
            self.stay += passed
        if self.has_moved(track):
            self.place, self.stood_since = track.bbox, self.stay
        self.last_seen, self.last_seen_frame, self.box = ctx.timestamp, ctx.frame_index, track.bbox
        self.numbers[track.id] = ctx.frame_index


class Zone(Analyzer):
    def __init__(
        self,
        polygon: Sequence[Point],
        name: str = "zone",
        dwell_alert_s: float | None = None,
        classes: set[str] | None = None,
        grace_frames: int = 30,
    ):
        """
        Args:
            polygon: The corners, three or more, in pixels.
            name: Label for this zone (used in events and on the picture).
            dwell_alert_s: Report a vehicle that stays at least this many seconds.
            classes: Watch only these class labels (None = all).
            grace_frames: Keep a visit open at least this long while the vehicle
                can't be seen. See LONGEST_HIDDEN_S for those that were standing.
        """
        if len(polygon) < 3:
            raise ValueError("a zone needs at least 3 points")
        self.polygon = polygon
        self.name = name
        self.dwell_alert_s = dwell_alert_s
        self.classes = classes
        self.grace_frames = grace_frames
        self.visits = 0
        self.longest_visit_s = 0.0
        self._outline = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
        self._open: list[_Visit] = []
        self._first_seen: dict[int, list[float]] = {}  # track id -> its box then

    @property
    def inside(self) -> int:
        """How many vehicles are inside right now."""
        return len(self._open)

    @property
    def longest_stay(self) -> float:
        """How long the one that has been inside longest is there already, in seconds."""
        return max((visit.stay for visit in self._open), default=0.0)

    def is_too_long(self, stay: float) -> bool:
        return self.dwell_alert_s is not None and stay >= self.dwell_alert_s

    def update(self, ctx: FrameContext) -> list[Event]:
        events: list[Event] = []
        self._first_seen = {t.id: self._first_seen.get(t.id, t.bbox) for t in ctx.tracks}
        for track in ctx.tracks:
            if self.classes and track.class_label not in self.classes:
                continue
            x1, _, x2, y2 = track.bbox
            depth = cv2.pointPolygonTest(self._outline, ((x1 + x2) / 2, y2), True)  # pixels
            visit = next((v for v in self._open if track.id in v.numbers), None)
            if visit is None:
                if depth < 0 or track.time_since_update:
                    continue  # outside, or only expected to be in here
                visit = self._already_here(track, ctx)
                if visit is None:
                    now, box = ctx.frame_index, track.bbox
                    visit = _Visit(track.id, track.class_label, now, now, ctx.timestamp, box, box)
                    self._open.append(visit)
                    self.visits += 1
                    events.append(self._event("zone_enter", visit))

            has_left = depth < -EXIT_MARGIN * box_size(track) and visit.has_driven_off(track)
            visit.see(track, ctx)
            if has_left:
                del visit.numbers[track.id]
                # Unless that was only one of two boxes, and the other one is still here.
                seen_lately = ctx.frame_index - self.grace_frames
                if not any(frame >= seen_lately for frame in visit.numbers.values()):
                    events.append(self._close(visit))
            elif not visit.alerted and self.is_too_long(visit.stay):
                visit.alerted = True
                events.append(self._event("dwell", visit))

        for visit in list(self._open):
            patience = min(visit.stay - visit.stood_since, LONGEST_HIDDEN_S)
            if (
                ctx.frame_index - visit.last_seen_frame > self.grace_frames
                and ctx.timestamp - visit.last_seen > patience
            ):
                events.append(self._close(visit))
        return events

    def _already_here(self, track, ctx: FrameContext) -> _Visit | None:
        """The visit that a vehicle with a new number belongs to, if there is one.

        Nothing appears in the middle of a zone. If it was first seen where a vehicle is
        already, it is that one: with a new number, or boxed a second time. That may have
        been just outside, because of a half hidden car only the roof can be seen.
        """
        first = self._first_seen[track.id]
        is_person = track.class_label == "person"  # who gets out of a truck is not the truck
        others = [
            visit
            for visit in self._open
            if visit.began < ctx.frame_index and (visit.class_label == "person") == is_person
        ]
        if not others:
            return None
        best = max(others, key=lambda visit: visit.shares_place(first))
        seen_now = {t.id for t in ctx.tracks if t.time_since_update == 0}
        may_be_in_parts = {"truck", "bus"} & {track.class_label, best.class_label}
        both_seen = seen_now & best.numbers.keys() and not may_be_in_parts
        needed = SAME_VEHICLE if both_seen else SAME_PLACE
        return best if best.shares_place(first) >= needed else None

    def _close(self, visit: _Visit) -> Event:
        self._open.remove(visit)
        self.longest_visit_s = max(self.longest_visit_s, visit.stay)
        return self._event("zone_exit", visit)

    def finish(self) -> list[Event]:
        """Whoever is still inside when the video ends gets an exit too, so no stay is lost."""
        return [self._close(visit) for visit in list(self._open)]

    def _event(self, kind: str, visit: _Visit) -> Event:
        """Dated when the vehicle was last seen, which for a lost one is when it left."""
        data: dict = {"zone": self.name}
        if kind != "zone_enter":
            data["dwell_s"] = round(visit.stay, 2)
        return Event(
            kind, visit.track_id, visit.class_label, visit.last_seen_frame, visit.last_seen, data
        )

    def report(self) -> str:
        visits = "visit" if self.visits == 1 else "visits"
        longest = how_long(max(self.longest_visit_s, self.longest_stay))
        return f"{self.name:<20}{self.visits:>7,} {visits}, longest {longest}"

    def draw(self, canvas: Canvas) -> None:
        text = f"{self.name}   {self.inside} inside"
        if self.inside and self.dwell_alert_s is not None:
            text += f"   {how_long(self.longest_stay)}"
        canvas.zone(self.polygon, text, alert=self.is_too_long(self.longest_stay))
