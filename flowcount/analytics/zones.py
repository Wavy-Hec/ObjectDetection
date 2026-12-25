"""Zones: how many vehicles are inside an area, and how long each one stays.

A vehicle is inside when the middle of the lower edge of its box is inside, because that
is about where it touches the road.

A visit goes on when the box jitters across the edge, when the vehicle is hidden for a
moment, and when the tracker gives it a new track id. docs/DESIGN.md has the exact rules.

The events carry ``FrameContext.timestamp``: video time for files, clock time for cameras.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ..boxes import SAME_PLACE, is_elsewhere
from ..visualization import Canvas
from .base import Analyzer, Event, FrameContext, Point, box_size, how_long
from .debris import RoadWatch
from .speed import Speedometer, is_cut_off, is_four_sided
from .stalls import StallWatch
from .visits import Moment, Stopwatch, Visit

# How far outside the edge a vehicle has to be to have left, as a fraction of the shorter
# side of its box. Boxes jitter, so a vehicle on the edge would go in and out without it.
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
        debris_alert_s: float | None = None,
        grace_frames: int = 30,
        length: float | None = None,
    ):
        """
        Args:
            polygon: The corners, three or more, in pixels.
            name: Label for this zone (used in events and overlay).
            dwell_alert_s: Report anything that stays this many seconds.
            stalled_alert_s: Report a vehicle that stands still for this many seconds.
            intrusion_alert_s: Report a person who is inside for this many seconds.
            debris_alert_s: Report a thing that lies there for this many seconds.
            grace_frames: Keep a visit open at least this long while the vehicle
                can't be seen. One that was standing may be hidden for longer.
            length: The zone's real length in meters, in the direction in which vehicles
                drive, to measure their speeds. This needs four corners.
        """
        if len(polygon) < 3:
            raise ValueError("a zone needs at least 3 points")
        if length and not is_four_sided(polygon):
            raise ValueError("a zone with a length needs four corners in order, without a dent")
        self.polygon = polygon
        self.name = name
        self.dwell_alert_s = dwell_alert_s
        self.stalled_alert_s = stalled_alert_s
        self.intrusion_alert_s = intrusion_alert_s
        self.debris_alert_s = debris_alert_s
        self.grace_frames = grace_frames
        self.length = length
        self.visits = 0
        self.longest_visit_s = 0.0
        self._outline = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
        self._open: list[Visit] = []
        self._stalls = StallWatch()
        self._road = RoadWatch(polygon)
        self._stopwatch = Stopwatch()
        self._speedometer = Speedometer(polygon, length) if length else None
        self._measured = 0  # how many vehicles got a speed
        self._sum_of_speeds = 0.0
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
    def average_speed(self) -> int | None:
        """In km/h, of all vehicles that were measured."""
        return round(self._sum_of_speeds / self._measured) if self._measured else None

    @property
    def alert(self) -> str | None:
        """The alert that is on now. If there are several, the most urgent one."""
        reported = {alert for visit in self._open for alert in visit.alerts}
        if "intrusion" in reported:
            return "intrusion"
        if self._stalls.alert:
            return self._stalls.alert
        if self._road.things:
            return "debris"
        return "dwell" if "dwell" in reported else None

    def update(self, ctx: FrameContext) -> list[Event]:
        now = self._stopwatch.read(ctx)
        self._first_boxes = {t.id: self._first_boxes.get(t.id, t.bbox) for t in ctx.tracks}
        events: list[Event] = []
        for track in ctx.tracks:
            events += self._follow(track, ctx, now)
        events += self._check_stays()
        if self.stalled_alert_s is None:
            events += self._stalls.end_all()
        else:
            events += self._stalls.update(self.name, self.stalled_alert_s, self._open, now)
        if self.debris_alert_s is None:
            events += self._road.end_all(now)
        else:
            events += self._road.update(self.name, self.debris_alert_s, ctx, now)
        return events + self._close_lost(now)

    def _follow(self, track, ctx: FrameContext, now: Moment) -> list[Event]:
        """Open, continue or close the visit that a track belongs to."""
        events = []
        visit = next((v for v in self._open if track.id in v.track_ids), None)
        if visit is None:
            if not self._is_seen_inside(track):
                return []  # outside, or only predicted to be inside
            visit = self._find_by_place(track, ctx)
        if visit is None:
            visit = Visit.start(track, now)
            self._open.append(visit)
            self.visits += 1
            events.append(self._event("zone_enter", visit))

        has_left = self._has_left(track, visit)
        visit.update(track, now)
        if self._speedometer and self._shows_the_place(track, visit, ctx):
            self._speedometer.add(visit.places, now.seconds, foot(track))
        if has_left:
            del visit.track_ids[track.id]
            # If YOLO drew two boxes on this vehicle, the other one may still be inside.
            oldest = ctx.frame_index - self.grace_frames
            if all(last_frame < oldest for last_frame in visit.track_ids.values()):
                events += self._leave(visit)
        return events

    def _depth(self, track) -> float:
        """Pixels from the zone's edge to where the vehicle is. Negative outside the zone."""
        return cv2.pointPolygonTest(self._outline, foot(track), True)

    def _is_seen_inside(self, track) -> bool:
        return track.time_since_update == 0 and self._depth(track) >= 0

    def _shows_the_place(self, track, visit: Visit, ctx: FrameContext) -> bool:
        """True if this frame shows where on the road the vehicle of a visit is."""
        return (
            track.id == visit.track_id
            and self._is_seen_inside(track)
            and not is_cut_off(track.bbox, ctx.frame)
        )

    def _has_left(self, track, visit: Visit) -> bool:
        """True if YOLO detected the vehicle outside, and away from where it stood."""
        return (
            track.time_since_update == 0
            and self._depth(track) < -EXIT_MARGIN * box_size(track)
            and is_elsewhere(track.bbox, visit.place)
        )

    def _find_by_place(self, track, ctx: FrameContext) -> Visit | None:
        """Find the open visit that a vehicle with a new track id belongs to, if there is one.

        The tracker can lose a parked vehicle and give it a new id, or YOLO can draw a second
        box on it. In both cases a new id appears where a vehicle already is. This compares
        the first box with that id, which may lie just outside the zone: if a car is half
        hidden, YOLO finds only its roof.
        """
        first_box = self._first_boxes[track.id]
        is_person = track.class_label == "person"  # a driver who gets out is a separate visit
        candidates = [
            visit
            for visit in self._open
            if visit.first.frame_index < ctx.frame_index
            and (visit.class_label == "person") == is_person
        ]
        best = max(candidates, key=lambda visit: visit.overlap(first_box), default=None)
        if best is None:
            return None

        both_detected = any(t.id in best.track_ids and t.time_since_update == 0 for t in ctx.tracks)
        # YOLO may see a truck and its trailer as two vehicles.
        may_have_trailer = {track.class_label, best.class_label} & {"truck", "bus"}
        needed = SAME_VEHICLE if both_detected and not may_have_trailer else SAME_PLACE
        return best if best.overlap(first_box) >= needed else None

    def _check_stays(self) -> list[Event]:
        """The ``dwell`` and ``intrusion`` alerts, once per visit.

        An alert that is switched off in the dashboard ends.
        """
        events = []
        for visit in self._open:
            limits = {"dwell": self.dwell_alert_s}
            if visit.class_label == "person":
                limits["intrusion"] = self.intrusion_alert_s
            for alert, seconds in limits.items():
                if seconds is None and alert in visit.alerts:
                    visit.alerts.remove(alert)
                    events.append(self._event(f"{alert}_clear", visit))
                if seconds is not None and visit.stay >= seconds and alert not in visit.alerts:
                    visit.alerts.add(alert)
                    events.append(self._event(alert, visit))
        return events

    def _close_lost(self, now: Moment) -> list[Event]:
        """Close the visits of vehicles that haven't been seen for too long."""
        lost = [
            visit
            for visit in self._open
            if now.frame_index - visit.last.frame_index > self.grace_frames
            and now.seconds - visit.last.seconds > visit.max_hidden_s
        ]
        return [event for visit in lost for event in self._leave(visit)]

    def _leave(self, visit: Visit) -> list[Event]:
        """Close a visit, and end the alerts about it."""
        ended = [self._event(f"{alert}_clear", visit) for alert in sorted(visit.alerts)]
        return [*ended, self._close(visit)]

    def _close(self, visit: Visit) -> Event:
        self._open.remove(visit)
        self.longest_visit_s = max(self.longest_visit_s, visit.stay)
        event = self._event("zone_exit", visit)
        # People also cross the road, and its width isn't known.
        if self._speedometer and visit.class_label != "person":
            speed = self._speedometer.speed(visit.places)
            if speed is not None:
                self._measured += 1
                self._sum_of_speeds += speed
                event.data["speed_kmh"] = round(speed, 1)
        return event

    def finish(self) -> list[Event]:
        """Close all open visits at the end of the video."""
        return [self._close(visit) for visit in list(self._open)]

    def remove(self) -> list[Event]:
        """Close all visits and end all alerts."""
        ended = self._stalls.end_all()
        if self._stopwatch.last:
            ended += self._road.end_all(self._stopwatch.last)
        return ended + [event for visit in list(self._open) for event in self._leave(visit)]

    def _event(self, kind: str, visit: Visit) -> Event:
        """An event with the time when the vehicle was last seen."""
        data: dict = {"zone": self.name}
        if kind != "zone_enter":
            data["dwell_s"] = round(visit.stay, 2)
        last = visit.last
        return Event(
            kind, visit.track_id, visit.class_label, last.frame_index, last.timestamp, data
        )

    def report(self) -> str:
        visits = "visit" if self.visits == 1 else "visits"
        longest = how_long(max(self.longest_visit_s, self.longest_stay))
        text = f"{self.name:<20}{self.visits:>7,} {visits}, longest {longest}"
        if self.average_speed is not None:
            text += f", {self.average_speed} km/h on average"
        return text

    def draw(self, canvas: Canvas) -> None:
        text = f"{self.name}   {self.inside} inside"
        if self.average_speed is not None and self.alert is None:
            text += f"   {self.average_speed} km/h on average"
        elif self.inside:
            text += f"   {how_long(self.longest_stay)}"
        if self.alert not in (None, "dwell"):
            text += f"   {self.alert}"
        canvas.zone(self.polygon, text, alert=self.alert is not None)
        canvas.things([thing.box for thing in self._road.things])


def foot(track) -> Point:
    """About where a vehicle touches the road: the middle of the lower edge of its box."""
    x1, _, x2, y2 = track.bbox
    return (x1 + x2) / 2, y2
