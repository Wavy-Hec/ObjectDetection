"""Vehicles that stand still in a zone, and queues.

A reported vehicle is remembered by its place. Its track id wouldn't do, because the tracker
sometimes gives the id of a parked car to one that drives past.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..boxes import SAME_PLACE, share_of_smaller
from .base import Event, FrameContext
from .visits import LONGEST_HIDDEN_S, Visit

# This many vehicles standing still are a queue. It gets one alert for all of them.
CONGESTION_VEHICLES = 3

# Seconds in one place until a vehicle counts as part of a queue.
STANDS_AFTER_S = 3


@dataclass(eq=False)
class _Alert:
    event: Event  # the one that reported it
    place: Sequence[float]  # box of the vehicle it is about
    last_frame: int  # the last one in which it was still true
    last_seen: float  # timestamp of that frame

    @classmethod
    def start(cls, kind: str, zone: str, visit: Visit, ctx: FrameContext, **details) -> _Alert:
        frame, now, stood = ctx.frame_index, ctx.timestamp, visit.standstill.seconds
        data = {"zone": zone, "dwell_s": round(stood, 2), **details}
        event = Event(kind, visit.track_id, visit.class_label, frame, now, data)
        return cls(event, visit.standstill.box, frame, now)

    def is_about(self, visit: Visit) -> bool:
        return share_of_smaller(visit.standstill.box, self.place) >= SAME_PLACE

    def renew(self, ctx: FrameContext) -> None:
        """Note that it is still true in this frame."""
        self.last_frame, self.last_seen = ctx.frame_index, ctx.timestamp

    def is_over(self, ctx: FrameContext) -> bool:
        """False for some seconds more, because something may only hide the vehicle."""
        return ctx.timestamp - self.last_seen > LONGEST_HIDDEN_S

    def end(self) -> Event:
        """The ``_clear`` event, with the time when the alert was last true."""
        began = self.event
        lasted = began.data["dwell_s"] + self.last_seen - began.timestamp
        data = {"zone": began.data["zone"], "dwell_s": round(lasted, 2)}
        kind, track_id, label = f"{began.kind}_clear", began.track_id, began.class_label
        return Event(kind, track_id, label, self.last_frame, self.last_seen, data)


class StallWatch:
    """The ``stalled`` and ``congestion`` alerts of one zone."""

    def __init__(self) -> None:
        self._stalls: list[_Alert] = []
        self._congestion: _Alert | None = None

    @property
    def alert(self) -> str | None:
        """The alert that is on now. If both are, "stalled"."""
        if self._stalls:
            return "stalled"
        return "congestion" if self._congestion else None

    def update(
        self, zone: str, seconds: float, visits: Sequence[Visit], ctx: FrameContext
    ) -> list[Event]:
        """Report vehicles that have stood still for this many seconds, and alerts that end."""
        standing = [
            visit
            for visit in visits
            if visit.class_label != "person"
            and visit.standstill.last_there == ctx.timestamp
            and visit.standstill.seconds >= min(STANDS_AFTER_S, seconds)
        ]
        stalled = [visit for visit in standing if visit.standstill.seconds >= seconds]
        events = self._check_congestion(zone, standing, stalled, ctx)
        return events + self._check_stalls(zone, standing, stalled, ctx)

    def _check_congestion(
        self, zone: str, standing: list[Visit], stalled: list[Visit], ctx: FrameContext
    ) -> list[Event]:
        if len(standing) >= CONGESTION_VEHICLES:
            if self._congestion:
                self._congestion.renew(ctx)
            elif stalled:
                first = max(stalled, key=lambda visit: visit.standstill.seconds)
                self._congestion = _Alert.start(
                    "congestion", zone, first, ctx, vehicles=len(standing)
                )
                return [self._congestion.event]
        elif self._congestion and self._congestion.is_over(ctx):
            ended = self._congestion.end()
            self._congestion = None
            return [ended]
        return []

    def _check_stalls(
        self, zone: str, standing: list[Visit], stalled: list[Visit], ctx: FrameContext
    ) -> list[Event]:
        events = []
        for stall in list(self._stalls):
            if any(stall.is_about(visit) for visit in standing):
                stall.renew(ctx)
            elif stall.is_over(ctx):
                self._stalls.remove(stall)
                events.append(stall.end())
        if self._congestion:
            return events  # no new ones, because the queue has its own alert
        for visit in stalled:
            if not any(stall.is_about(visit) for stall in self._stalls):
                self._stalls.append(_Alert.start("stalled", zone, visit, ctx))
                events.append(self._stalls[-1].event)
        return events
