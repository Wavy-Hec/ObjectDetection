"""Vehicles that stand still in a zone, and queues.

A vehicle that was reported is remembered by its place and not by its number. Now and
then a number jumps from a parked car to one that drives past, and the parked car gets a
new one. That must not end the alert or start a second one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..boxes import SAME_PLACE, share_of_smaller
from .base import Event, FrameContext
from .visits import LONGEST_HIDDEN_S, Visit

# This many vehicles standing still are a queue. It gets one alert, and not one for each.
CONGESTION_VEHICLES = 3

# Seconds in one place until a vehicle counts as part of a queue.
STANDS_AFTER_S = 3


@dataclass(eq=False)
class _Alert:
    began: Event
    place: Sequence[float]  # box of the vehicle it is about
    last_frame: int  # in which it was still true
    last_seen: float  # timestamp of that frame

    def is_about(self, visit: Visit) -> bool:
        return share_of_smaller(visit.standstill.box, self.place) >= SAME_PLACE

    def goes_on(self, ctx: FrameContext) -> None:
        self.last_frame, self.last_seen = ctx.frame_index, ctx.timestamp

    def is_over(self, ctx: FrameContext) -> bool:
        """Not at once, because something may just be in front of the vehicles."""
        return ctx.timestamp - self.last_seen > LONGEST_HIDDEN_S

    def end(self) -> Event:
        """An event with the time when it was last true."""
        began = self.began
        lasted = began.data["dwell_s"] + self.last_seen - began.timestamp
        data = {"zone": began.data["zone"], "dwell_s": round(lasted, 2)}
        kind, number, label = f"{began.kind}_clear", began.track_id, began.class_label
        return Event(kind, number, label, self.last_frame, self.last_seen, data)


class StallWatch:
    """Finds standing vehicles among a zone's visits."""

    def __init__(self) -> None:
        self._stalls: list[_Alert] = []
        self._queue: _Alert | None = None

    @property
    def alert(self) -> str | None:
        if self._stalls:
            return "stalled"
        return "congestion" if self._queue else None

    def update(
        self, zone: str, seconds: float, visits: Sequence[Visit], ctx: FrameContext
    ) -> list[Event]:
        """Report what has stood still for so many seconds, and what no longer does."""
        standing = [
            visit
            for visit in visits
            if visit.class_label != "person"
            and visit.standstill.last_there == ctx.timestamp
            and visit.standstill.seconds >= min(STANDS_AFTER_S, seconds)
        ]
        too_long = [visit for visit in standing if visit.standstill.seconds >= seconds]
        events = []

        if len(standing) >= CONGESTION_VEHICLES:
            if self._queue:
                self._queue.goes_on(ctx)
            elif too_long:
                first = max(too_long, key=lambda visit: visit.standstill.seconds)
                self._queue = self._begin("congestion", zone, first, vehicles=len(standing))
                events.append(self._queue.began)
        elif self._queue and self._queue.is_over(ctx):
            events.append(self._queue.end())
            self._queue = None

        for stall in list(self._stalls):
            if any(stall.is_about(visit) for visit in standing):
                stall.goes_on(ctx)
            elif stall.is_over(ctx):
                events.append(stall.end())
                self._stalls.remove(stall)
        if not self._queue:
            for visit in too_long:
                if not any(stall.is_about(visit) for stall in self._stalls):
                    self._stalls.append(self._begin("stalled", zone, visit))
                    events.append(self._stalls[-1].began)
        return events

    @staticmethod
    def _begin(kind: str, zone: str, visit: Visit, **details) -> _Alert:
        data = {"zone": zone, "dwell_s": round(visit.standstill.seconds, 2), **details}
        frame, now = visit.last_frame, visit.last_seen
        event = Event(kind, visit.track_id, visit.class_label, frame, now, data)
        return _Alert(event, visit.standstill.box, frame, now)
