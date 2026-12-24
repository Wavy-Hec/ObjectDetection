"""Zones: how many vehicles are inside an area, and how long each one stays.

A vehicle is inside when the middle of the lower edge of its box is inside, because that
is about where it touches the road.

A visit goes on when the box jitters across the edge, when the vehicle is hidden for a
moment, and when the tracker gives it a new number. docs/DESIGN.md has the exact rules.

Times come from ``FrameContext.timestamp``: video time for files, clock time for cameras.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ..boxes import SAME_PLACE, is_elsewhere
from ..visualization import Canvas
from .base import Analyzer, Event, FrameContext, Point, box_size, how_long
from .stalls import StallWatch
from .visits import Visit

# How far outside the edge a vehicle has to be to have left, as a fraction of the shorter
# side of its box. The same as LINE_MARGIN, for the same reason.
EXIT_MARGIN = 0.1

# Two boxes detected at the same time are one vehicle only if this much of one lies inside
# the other. SAME_PLACE isn't enough: the boxes of parked cars in a row can overlap by half.
SAME_VEHICLE = 0.8


class Zone(Analyzer):
    def __init__(
        self,
        polygon: Sequence[Point],
        name: str = "zone",
        dwell_alert_s: float | None = None,
        stalled_alert_s: float | None = None,
        intrusion_alert_s: float | None = None,
        classes: set[str] | None = None,
        grace_frames: int = 30,
    ):
        """
        Args:
            polygon: The corners, three or more, in pixels.
            name: Label for this zone (used in events and on the picture).
            dwell_alert_s: Report anything that stays this many seconds.
            stalled_alert_s: Report a vehicle that stands still for this many seconds.
            intrusion_alert_s: Report a person who is inside for this many seconds.
            classes: Watch only these class labels (None = all).
            grace_frames: Keep a visit open at least this long while the vehicle
                can't be seen. One that was standing may be hidden for longer.
        """
        if len(polygon) < 3:
            raise ValueError("a zone needs at least 3 points")
        self.polygon = polygon
        self.name = name
        self.dwell_alert_s = dwell_alert_s
        self.stalled_alert_s = stalled_alert_s
        self.intrusion_alert_s = intrusion_alert_s
        self.classes = classes
        self.grace_frames = grace_frames
        self.visits = 0
        self.longest_visit_s = 0.0
        self._outline = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
        self._open: list[Visit] = []
        self._stalls = StallWatch()
        self._first_boxes: dict[int, list[float]] = {}  # track id -> its box when it appeared

    @property
    def inside(self) -> int:
        """How many vehicles are inside right now."""
        return len(self._open)

    @property
    def longest_stay(self) -> float:
        """The longest stay of the vehicles inside right now, in seconds."""
        return max((visit.stay for visit in self._open), default=0.0)

    @property
    def alert(self) -> str | None:
        """The alert that is on now. If there are several, the most urgent one."""
        reported = {alert for visit in self._open for alert in visit.alerts}
        if "intrusion" in reported:
            return "intrusion"
        return self._stalls.alert or ("dwell" if "dwell" in reported else None)

    def update(self, ctx: FrameContext) -> list[Event]:
        events = self._follow(ctx)
        events += self._check_stays()
        if self.stalled_alert_s is not None:
            events += self._stalls.update(self.name, self.stalled_alert_s, self._open, ctx)
        return events + self._give_up_on_lost(ctx)

    def _follow(self, ctx: FrameContext) -> list[Event]:
        """Open and close visits, and keep the others up to date."""
        events: list[Event] = []
        self._first_boxes = {t.id: self._first_boxes.get(t.id, t.bbox) for t in ctx.tracks}
        for track in ctx.tracks:
            if self.classes and track.class_label not in self.classes:
                continue
            x1, _, x2, y2 = track.bbox
            depth = cv2.pointPolygonTest(self._outline, ((x1 + x2) / 2, y2), True)  # pixels
            detected = track.time_since_update == 0  # and not only predicted
            visit = next((v for v in self._open if track.id in v.numbers), None)
            if visit is None:
                if depth < 0 or not detected:
                    continue
                visit = self._already_here(track, ctx)
                if visit is None:
                    visit = Visit.start(track, ctx)
                    self._open.append(visit)
                    self.visits += 1
                    events.append(self._event("zone_enter", visit))

            is_outside = depth < -EXIT_MARGIN * box_size(track)
            has_left = is_outside and detected and is_elsewhere(track.bbox, visit.place)
            visit.see(track, ctx)
            if has_left:
                del visit.numbers[track.id]
                # If this was one of two boxes on a vehicle, the other one may still be here.
                seen_lately = ctx.frame_index - self.grace_frames
                if not any(frame >= seen_lately for frame in visit.numbers.values()):
                    events += self._leave(visit)
        return events

    def _already_here(self, track, ctx: FrameContext) -> Visit | None:
        """Find the open visit that a vehicle with a new number belongs to, if there is one.

        The tracker can lose a parked vehicle and give it a new number, or YOLO can draw a
        second box on it. In both cases a new number appears where a vehicle already is.
        This compares the first box with that number, which may lie just outside the zone:
        if a car is half hidden, YOLO finds only its roof.
        """
        first = self._first_boxes[track.id]
        is_person = track.class_label == "person"  # a driver who gets out is a separate visit
        others = [
            visit
            for visit in self._open
            if visit.first_frame < ctx.frame_index and (visit.class_label == "person") == is_person
        ]
        if not others:
            return None
        best = max(others, key=lambda visit: visit.shares_place(first))

        detected_now = {t.id for t in ctx.tracks if t.time_since_update == 0}
        both_detected = not detected_now.isdisjoint(best.numbers)
        # YOLO may see a truck and its trailer as two.
        has_trailer = not {"truck", "bus"}.isdisjoint((track.class_label, best.class_label))
        needed = SAME_VEHICLE if both_detected and not has_trailer else SAME_PLACE
        return best if best.shares_place(first) >= needed else None

    def _check_stays(self) -> list[Event]:
        """The ``dwell`` and ``intrusion`` alerts, once per visit."""
        events = []
        for visit in self._open:
            limits = {"dwell": self.dwell_alert_s}
            if visit.class_label == "person":
                limits["intrusion"] = self.intrusion_alert_s
            for alert, seconds in limits.items():
                if seconds is not None and visit.stay >= seconds and alert not in visit.alerts:
                    visit.alerts.add(alert)
                    events.append(self._event(alert, visit))
        return events

    def _give_up_on_lost(self, ctx: FrameContext) -> list[Event]:
        """Close the visits of vehicles that haven't been seen for too long."""
        lost = [
            visit
            for visit in self._open
            if ctx.frame_index - visit.last_frame > self.grace_frames
            and ctx.timestamp - visit.last_seen > visit.may_be_hidden_for
        ]
        return [event for visit in lost for event in self._leave(visit)]

    def _leave(self, visit: Visit) -> list[Event]:
        """Close a visit, and end the alerts about it."""
        ended = [self._event(f"{alert}_clear", visit) for alert in sorted(visit.alerts)]
        return [*ended, self._close(visit)]

    def _close(self, visit: Visit) -> Event:
        self._open.remove(visit)
        self.longest_visit_s = max(self.longest_visit_s, visit.stay)
        return self._event("zone_exit", visit)

    def finish(self) -> list[Event]:
        """Close all open visits at the end of the video."""
        return [self._close(visit) for visit in list(self._open)]

    def _event(self, kind: str, visit: Visit) -> Event:
        """An event with the time when the vehicle was last seen."""
        data: dict = {"zone": self.name}
        if kind != "zone_enter":
            data["dwell_s"] = round(visit.stay, 2)
        number, label = visit.track_id, visit.class_label
        return Event(kind, number, label, visit.last_frame, visit.last_seen, data)

    def report(self) -> str:
        visits = "visit" if self.visits == 1 else "visits"
        longest = how_long(max(self.longest_visit_s, self.longest_stay))
        return f"{self.name:<20}{self.visits:>7,} {visits}, longest {longest}"

    def draw(self, canvas: Canvas) -> None:
        text = f"{self.name}   {self.inside} inside"
        if self.inside:
            text += f"   {how_long(self.longest_stay)}"
        if self.alert not in (None, "dwell"):
            text += f"   {self.alert}"
        canvas.zone(self.polygon, text, alert=self.alert is not None)
