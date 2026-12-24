"""One vehicle's stay in a zone."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..boxes import SAME_PLACE, share_inside, share_of_smaller
from .base import FrameContext

# A vehicle that was standing may be hidden for as long as it had stood there, but for no more
# than this many seconds.
LONGEST_HIDDEN_S = 10

# If more seconds than this pass between two frames, the computer's clock was changed (a
# Raspberry Pi sets it some time after it has started). That gap isn't added to a stay.
CLOCK_WAS_SET_S = 3600


class Standstill:
    """How long a vehicle has stood in one place.

    When something drives past in front of it, its box can jump for a moment. So a vehicle has
    only moved if it stays away from its old place. Times are in seconds.
    """

    def __init__(self, box: Sequence[float], now: float):
        self.box = box
        self.began = self.last_there = now

    @property
    def seconds(self) -> float:
        return self.last_there - self.began

    def update(self, box: Sequence[float], now: float) -> None:
        if share_inside(box, self.box) >= SAME_PLACE:
            self.last_there = now
        elif now - self.last_there > min(self.seconds, LONGEST_HIDDEN_S):
            self.box, self.began, self.last_there = box, now, now


@dataclass(eq=False)
class Visit:
    track_id: int  # the first one it had
    class_label: str
    first_frame: int
    last_frame: int  # the last one with this vehicle
    last_seen: float  # timestamp of that frame
    box: Sequence[float]  # in that frame
    place: Sequence[float]  # its box where it stands or last stood
    standstill: Standstill
    stay: float = 0.0  # seconds inside
    stay_before_place: float = 0.0  # its stay when it came to that place
    track_ids: dict[int, int] = field(default_factory=dict)  # track id -> last frame with it
    alerts: set[str] = field(default_factory=set)  # "dwell" and "intrusion", once reported

    @classmethod
    def start(cls, track, ctx: FrameContext) -> Visit:
        return cls(
            track_id=track.id,
            class_label=track.class_label,
            first_frame=ctx.frame_index,
            last_frame=ctx.frame_index,
            last_seen=ctx.timestamp,
            box=track.bbox,
            place=track.bbox,
            standstill=Standstill(track.bbox, ctx.timestamp),
        )

    @property
    def max_hidden_s(self) -> float:
        """How many seconds the vehicle may be hidden before it counts as gone."""
        return min(self.stay - self.stay_before_place, LONGEST_HIDDEN_S)

    def update(self, track, ctx: FrameContext) -> None:
        """Note that the vehicle is in this frame."""
        passed = ctx.timestamp - self.last_seen
        if 0 < passed < CLOCK_WAS_SET_S:
            self.stay += passed
        if track.time_since_update == 0:
            self.standstill.update(track.bbox, ctx.timestamp)
            # is_elsewhere() would be wrong here. The box of a parked truck gets much smaller
            # when YOLO leaves out the trailer.
            if share_inside(track.bbox, self.place) < SAME_PLACE:
                self.place, self.stay_before_place = track.bbox, self.stay
        self.last_frame, self.last_seen, self.box = ctx.frame_index, ctx.timestamp, track.bbox
        self.class_label = track.class_label
        self.track_ids[track.id] = ctx.frame_index

    def overlap(self, box: Sequence[float]) -> float:
        """How much a box and the vehicle's own share, as a fraction of the smaller one."""
        return max(share_of_smaller(box, self.box), share_of_smaller(box, self.place))
