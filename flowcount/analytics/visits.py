"""One vehicle's stay in a zone."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from ..boxes import SAME_PLACE, share_inside, share_of_smaller
from .base import FrameContext
from .speed import Place

# A vehicle that was standing may be hidden for as long as it had stood there, but for no more
# than this many seconds.
LONGEST_HIDDEN_S = 10

# If more seconds than this pass between two frames, the computer's clock was changed (a
# Raspberry Pi sets it some time after it has started).
CLOCK_WAS_SET_S = 3600


class Moment(NamedTuple):
    frame_index: int
    timestamp: float  # by the computer's clock, or the time in the video
    seconds: float  # since the first frame, also if the computer's clock is changed


class Stopwatch:
    """Tells how much time has really passed."""

    def __init__(self) -> None:
        self.last: Moment | None = None

    def read(self, ctx: FrameContext) -> Moment:
        seconds = 0.0
        if self.last is not None:
            passed = ctx.timestamp - self.last.timestamp
            seconds = self.last.seconds + (passed if 0 < passed < CLOCK_WAS_SET_S else 0.0)
        self.last = Moment(ctx.frame_index, ctx.timestamp, seconds)
        return self.last


@dataclass(eq=False)
class Standstill:
    """A place where a vehicle has been standing, maybe only for a moment."""

    box: Sequence[float]
    since: float  # Moment.seconds, like the next one
    until: float

    @property
    def seconds(self) -> float:
        return self.until - self.since


@dataclass(eq=False)
class Visit:
    track_id: int  # the first one it had
    class_label: str
    first: Moment
    last: Moment  # when it was last seen
    box: Sequence[float]  # at that moment
    place: Sequence[float]  # its box where it stands or last stood
    place_since: float  # Moment.seconds when it came there
    standstills: list[Standstill]  # the same for the alerts: see _time_standstill()
    track_ids: dict[int, int] = field(default_factory=dict)  # track id -> last frame with it
    alerts: set[str] = field(default_factory=set)  # "dwell" and "intrusion", once reported
    places: list[Place] = field(default_factory=list)  # where it was when, for its speed

    @classmethod
    def start(cls, track, now: Moment) -> Visit:
        return cls(
            track_id=track.id,
            class_label=track.class_label,
            first=now,
            last=now,
            box=track.bbox,
            place=track.bbox,
            place_since=now.seconds,
            standstills=[Standstill(track.bbox, now.seconds, now.seconds)],
        )

    @property
    def stay(self) -> float:
        """How many seconds it has been inside."""
        return self.last.seconds - self.first.seconds

    @property
    def standstill(self) -> Standstill:
        """The present one."""
        return self.standstills[-1]

    @property
    def max_hidden_s(self) -> float:
        """How many seconds the vehicle may be hidden before it counts as gone."""
        stood = [self.last.seconds - self.place_since, *(s.seconds for s in self.standstills)]
        return min(max(stood), LONGEST_HIDDEN_S)

    def update(self, track, now: Moment) -> None:
        """Note that the vehicle is in this frame."""
        if track.time_since_update == 0:
            # is_elsewhere() would be wrong here. The box of a parked truck gets much smaller
            # when YOLO leaves out the trailer.
            if share_inside(track.bbox, self.place) < SAME_PLACE:
                self.place, self.place_since = track.bbox, now.seconds
            self._time_standstill(track.bbox, now.seconds)
        self.last, self.box = now, track.bbox
        self.class_label = track.class_label
        self.track_ids[track.id] = now.frame_index

    def _time_standstill(self, box: Sequence[float], now: float) -> None:
        """Continue a standstill, or begin a new one.

        When something drives past in front of a parked vehicle, its box can jump for a moment.
        So the place where it stood is remembered for some seconds. If the vehicle is there
        again, it never left.
        """
        for number, standstill in enumerate(self.standstills, start=1):
            if share_inside(box, standstill.box) >= SAME_PLACE:
                standstill.until = now
                del self.standstills[number:]
                break
        else:
            self.standstills.append(Standstill(box, now, now))
        self.standstills = [
            standstill
            for standstill in self.standstills
            if now - standstill.until <= min(standstill.seconds, LONGEST_HIDDEN_S)
        ]

    def overlap(self, box: Sequence[float]) -> float:
        """How much a box and the vehicle's own share, as a fraction of the smaller one."""
        return max(share_of_smaller(box, self.box), share_of_smaller(box, self.place))
