"""Vehicles that stand still in a zone, and queues.

A reported vehicle is remembered by its place. Its track id wouldn't do, because the tracker
sometimes gives the id of a parked car to one that drives past.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..boxes import SAME_PLACE, share_of_smaller
from .base import Event
from .visits import LONGEST_HIDDEN_S, Moment, Standstill, Visit

# This many vehicles standing still are a queue. It gets one alert for all of them.
CONGESTION_VEHICLES = 3

# Seconds in one place until a vehicle counts as part of a queue.
STANDS_AFTER_S = 3


@dataclass(eq=False)
class _Alert:
    event: Event  # the one that reported it
    visit: Visit
    standstill: Standstill
    last: Moment  # the last one in which it was still true

    @classmethod
    def start(cls, kind: str, zone: str, visit: Visit, now: Moment, **details) -> _Alert:
        data = {"zone": zone, "dwell_s": round(visit.standstill.seconds, 2), **details}
        track_id, label = visit.track_id, visit.class_label
        event = Event(kind, track_id, label, now.frame_index, now.timestamp, data)
        return cls(event, visit, visit.standstill, now)

    def is_about(self, visit: Visit) -> bool:
        return share_of_smaller(visit.standstill.box, self.standstill.box) >= SAME_PLACE

    def is_over(self, now: Moment) -> bool:
        """False for some seconds more, because something may only hide the vehicle."""
        return now.seconds - self.last.seconds > LONGEST_HIDDEN_S

    def end(self) -> Event:
        """The ``_clear`` event, with the time when the alert was last true."""
        began, last = self.event, self.last
        lasted = round(last.seconds - self.standstill.since, 2)
        data = {"zone": began.data["zone"], "dwell_s": lasted}
        kind, track_id, label = f"{began.kind}_clear", began.track_id, began.class_label
        return Event(kind, track_id, label, last.frame_index, last.timestamp, data)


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
        self, zone: str, seconds: float, visits: Sequence[Visit], now: Moment
    ) -> list[Event]:
        """Report vehicles that have stood still for this many seconds, and alerts that end."""
        standing = [
            visit
            for visit in visits
            if visit.class_label != "person"
            and visit.standstill.until == now.seconds
            and visit.standstill.seconds >= min(STANDS_AFTER_S, seconds)
        ]
        stalled = [visit for visit in standing if visit.standstill.seconds >= seconds]
        events = self._check_congestion(zone, standing, stalled, now)
        return events + self._check_stalls(zone, standing, stalled, now)

    def end_all(self) -> list[Event]:
        """End all alerts, for when they are switched off or the zone is removed."""
        alerts = [*self._stalls, self._congestion] if self._congestion else self._stalls
        self._stalls, self._congestion = [], None
        return [alert.end() for alert in alerts]

    def _check_congestion(
        self, zone: str, standing: list[Visit], stalled: list[Visit], now: Moment
    ) -> list[Event]:
        if len(standing) >= CONGESTION_VEHICLES:
            if self._congestion:
                self._congestion.last = now
            elif stalled:
                first = max(stalled, key=lambda visit: visit.standstill.seconds)
                self._congestion = _Alert.start(
                    "congestion", zone, first, now, vehicles=len(standing)
                )
                return [self._congestion.event]
        elif self._congestion and self._congestion.is_over(now):
            ended = self._congestion.end()
            self._congestion = None
            return [ended]
        return []

    def _check_stalls(
        self, zone: str, standing: list[Visit], stalled: list[Visit], now: Moment
    ) -> list[Event]:
        for stall in self._stalls:
            if any(stall.is_about(visit) for visit in standing):
                stall.last = now
        ended = [stall for stall in self._stalls if stall.is_over(now)]
        new: list[_Alert] = []
        if not self._congestion:  # a queue has its own alert
            for visit in stalled:
                if not any(stall.is_about(visit) for stall in self._stalls):
                    new.append(_Alert.start("stalled", zone, visit, now))
                    # If it was reported at another place before, that alert ends first.
                    ended += [
                        stall
                        for stall in self._stalls
                        if stall.visit is visit and stall.last != now and stall not in ended
                    ]
        self._stalls = [stall for stall in self._stalls if stall not in ended] + new
        return [stall.end() for stall in ended] + [stall.event for stall in new]
