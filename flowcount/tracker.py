"""Follows every vehicle from frame to frame and gives it a number.

A vehicle being followed is called a track. For every track this predicts where
its box should be in the next frame, then pairs the predictions with YOLO's new
boxes so that they overlap as much as possible in total. That is the idea of
SORT (Bewley et al., 2016). As in ByteTrack (Zhang et al., 2022) it happens in
two rounds: first the boxes YOLO is sure of, then the unsure ones, which are
often vehicles half hidden behind something. Only a sure box starts a new track.

Four rules keep one vehicle from getting two numbers:

* YOLO may call a vehicle a car in one frame and a truck in the next. Classes in
  ``lookalikes`` count as one kind when matching. The label shown is the one
  YOLO has been surest of in total.
* When YOLO draws two boxes on one vehicle, one as a car and one as a truck,
  only the surer box is used.
* YOLO boxes the person on a bicycle or motorcycle separately. The two become one
  box around both, with the name of the bike. If it overlooks one of them for a
  moment, the other still belongs to the same track.
* A vehicle seen only once has no known speed yet, so its box is grown for the
  second match. Otherwise the new box of a fast car doesn't overlap the old one, and the
  car gets a second number.

Example:
    detector, tracker = ObjectDetector(), Tracker()
    for frame in video:
        for track in tracker.update(detector.detect(frame)):
            print(track.id, track.class_label, track.bbox)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .boxes import grow, overlap, overlaps, share_inside
from .detector import Detection
from .motion import BoxMotion

# COCO classes YOLO mixes up from one frame to the next.
LOOKALIKES = ("car", "truck", "bus")

# Two lookalike boxes that overlap more than this are one vehicle boxed twice.
DOUBLE_BOX_IOU = 0.7

# What people ride. YOLO mixes these two up as well.
BIKES = ("bicycle", "motorcycle")

# How far below the bike's box a rider's feet may be, as a fraction of its height.
# Anybody with their feet lower than that is standing in front of it.
FEET_BELOW_BIKE = 0.1

# A bike is parked if nobody was on it this many detections ago, and it was in the same
# place, to within a tenth of its size. People near it are only walking past.
PARKED_AFTER = 30

# When YOLO sees only the rider or only the bike, that box is much smaller than the one
# around both. It belongs to them if this much of it lies inside.
RIDER_INSIDE = 0.7

# How far to grow a box on every side while its track has no speed yet: this fraction
# of its size, for every frame since YOLO last looked.
NEWBORN_GROW = 0.3

# Detected centers kept per track: for drawing trails, and for a line to see where a
# vehicle came from.
HISTORY_LENGTH = 60


@dataclass
class Track:
    """One vehicle in one frame, as the rest of FlowCount sees it."""

    id: int
    bbox: list[float]  # [x1, y1, x2, y2]
    class_label: str
    confidence: float  # of the latest detection
    age: int  # frames since it was first detected
    hits: int  # detections so far, not necessarily in a row
    time_since_update: int  # frames since the last detection; above 0 the box is a prediction
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels per frame
    history: list[tuple[float, float]] = field(
        default_factory=list
    )  # detected centers, oldest first
    class_id: int = -1

    def __repr__(self):
        return (
            f"Track(id={self.id}, {self.class_label}, "
            f"conf={self.confidence:.2f}, speed={self.get_speed():.1f}px/frame)"
        )

    def get_speed(self) -> float:
        """Speed in pixels per frame."""
        return float(np.hypot(*self.velocity))

    def get_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class _Rider(Detection):
    """A bike and the person on it, as one."""

    def __init__(self, bike: Detection, person: Detection):
        (x1, y1, x2, y2), (left, top, right, bottom) = bike.bbox, person.bbox
        around_both = [min(x1, left), min(y1, top), max(x2, right), max(y2, bottom)]
        surer = max(bike.confidence, person.confidence)
        super().__init__(around_both, bike.class_label, surer, bike.class_id)

    @staticmethod
    def fits(person: Detection, bike: Detection) -> bool:
        """Is this person on this bike, going by where the two boxes are?"""
        (x1, y1, x2, y2), (left, top, right, bottom) = bike.bbox, person.bbox
        feet_are_on_it = y1 <= bottom <= y2 + FEET_BELOW_BIKE * (y2 - y1)
        return x1 <= (left + right) / 2 <= x2 and top <= y1 and feet_are_on_it


class _Followed:
    """One object the tracker is following."""

    def __init__(self, track_id: int, det: Detection):
        self.id = track_id
        self.motion = BoxMotion(det.bbox)
        self.hits = 1  # the first detection counts: min_hits == detections needed
        self.age = 0
        self.time_since_update = 0  # frames since the last detection
        self.misses = 0  # how often YOLO has looked since then
        self.confidence = det.confidence
        self.votes: defaultdict[tuple[str, int], float] = defaultdict(float)
        self.history: list[tuple[float, float]] = []
        self._note(det)

    def _note(self, det: Detection) -> None:
        if isinstance(det, _Rider):  # what looked like a person until now is on a bike
            for name in [name for name in self.votes if name[0] == "person"]:
                del self.votes[name]
        self.votes[det.class_label, det.class_id] += det.confidence
        x1, y1, x2, y2 = det.bbox
        self.history = [*self.history, ((x1 + x2) / 2, (y1 + y2) / 2)][-HISTORY_LENGTH:]

    def predict(self) -> None:
        self.motion.predict()
        self.age += 1
        self.time_since_update += 1

    def update(self, det: Detection) -> None:
        self.motion.correct(det.bbox)
        self.hits += 1
        self.time_since_update = 0
        self.misses = 0
        self.confidence = det.confidence
        self._note(det)

    def is_part_of(self, det: Detection) -> bool:
        """Is one of the two a bike with its rider, and the other only one of them?"""
        names = {self.label[0], det.class_label}
        if names == {"person"} or not names <= {"person", *BIKES}:
            return False
        mine, theirs = self.motion.bbox, det.bbox
        return max(share_inside(mine, theirs), share_inside(theirs, mine)) >= RIDER_INSIDE

    def update_from_part(self, det: Detection) -> None:
        """If YOLO saw only the rider, take both to be where they were expected."""
        if det.class_label == "person":
            self.motion.rate[2:] = 0  # they keep their size, as in miss()
            det = Detection(self.motion.bbox, self.label[0], det.confidence, self.label[1])
        self.update(det)

    def miss(self) -> None:
        """YOLO did not see it: it is probably behind something.

        On the way there it looked narrower and narrower. It isn't really
        shrinking, so from here on expect it to keep its size.
        """
        self.misses += 1
        self.motion.rate[2:] = 0

    @property
    def label(self) -> tuple[str, int]:
        """(class name, class id) YOLO has been most sure of over this track's life."""
        return max(self.votes, key=self.votes.__getitem__)

    def as_track(self) -> Track:
        class_label, class_id = self.label
        return Track(
            id=self.id,
            bbox=self.motion.bbox,
            class_label=class_label,
            confidence=self.confidence,
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
            velocity=self.motion.velocity,
            history=list(self.history),
            class_id=class_id,
        )


class Tracker:
    """Follows every detected object from frame to frame."""

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        class_aware: bool = True,
        track_high_thresh: float = 0.35,
        track_low_thresh: float = 0.1,
        output_coast: int = 1,
        lookalikes: Sequence[str] = LOOKALIKES,
    ):
        """
        Args:
            max_age: Forget a vehicle after this many frames without a detection.
            min_hits: Detections needed before a new track is trusted and shown.
            iou_threshold: Minimum overlap for a box to belong to a track.
            class_aware: Never match a box to a track of another kind, so a
                person can't take over a car's id.
            track_high_thresh: Confidence a box needs to start a new track.
            track_low_thresh: Boxes between this and ``track_high_thresh`` can
                only keep an existing track going, never start one.
            output_coast: Keep showing a trusted track at its predicted position
                for this many missed detections, so that it doesn't blink when
                YOLO overlooks it once.
            lookalikes: Classes that count as one kind of object.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.class_aware = class_aware
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.output_coast = output_coast
        self.lookalikes = frozenset(lookalikes)
        self.followed: list[_Followed] = []
        self._next_id = 1
        self._skipped = 0  # frames since the last update()

    def update(self, detections: list[Detection]) -> list[Track]:
        """Move on one frame, with YOLO's boxes for it. Returns the tracks to show."""
        self._predict()
        frames, self._skipped = self._skipped + 1, 0

        detections = self._one_box_each(detections)
        sure = [d for d in detections if d.confidence >= self.track_high_thresh]
        unsure = [
            d for d in detections if self.track_low_thresh <= d.confidence < self.track_high_thresh
        ]

        # Round 1: the sure boxes and every track. Round 2: the unsure boxes
        # and the tracks that are still without one.
        new, waiting = self._match(sure, self.followed, frames)
        _, hidden = self._match(unsure, waiting, frames)
        for det in new:
            rider = next((t for t in hidden if t.time_since_update and t.is_part_of(det)), None)
            if rider:
                rider.update_from_part(det)
            else:
                self.followed.append(_Followed(self._next_id, det))
                self._next_id += 1
        for track in hidden:
            if track.time_since_update:
                track.miss()

        # Forget what nobody has seen for too long.
        self.followed = [t for t in self.followed if t.time_since_update <= self.max_age]
        return self._in_view()

    def predict_only(self) -> list[Track]:
        """Move on one frame that YOLO doesn't look at. Returns the tracks to show."""
        self._predict()
        self._skipped += 1
        return self._in_view()

    def _predict(self) -> None:
        for obj in self.followed:
            obj.predict()

    def _in_view(self) -> list[Track]:
        """The tracks that are trusted and not hidden for too long."""
        return [
            t.as_track()
            for t in self.followed
            if t.hits >= self.min_hits and t.misses <= self.output_coast
        ]

    def _kind(self, label: str) -> str:
        """What a class counts as when matching: things YOLO mixes up share one kind."""
        if label in self.lookalikes:
            return "lookalike"
        # From far away it often sees only the person on a bike.
        return "person or bike" if label == "person" or label in BIKES else label

    def _one_box_each(self, detections: list[Detection]) -> list[Detection]:
        """Where YOLO drew several boxes on one vehicle, make it one."""
        people = [d for d in detections if d.class_label == "person"]
        bikes = [d for d in detections if d.class_label in BIKES and not self._is_parked(d)]
        single: list[Detection] = []
        for det in detections:
            if det in bikes:
                rider = next((person for person in people if _Rider.fits(person, det)), None)
                single.append(_Rider(det, rider) if rider else det)
            elif not (det.class_label == "person" and any(_Rider.fits(det, b) for b in bikes)):
                single.append(det)

        # Of two boxes for the same vehicle, say one as a car and one as a truck, keep the surer.
        kept: list[Detection] = []
        for det in sorted(single, key=lambda d: -d.confidence):
            alike = next((g for g in (self.lookalikes, BIKES) if det.class_label in g), ())
            if not any(
                other.class_label in alike and overlap(det.bbox, other.bbox) > DOUBLE_BOX_IOU
                for other in kept
            ):
                kept.append(det)
        return kept

    def _is_parked(self, bike: Detection) -> bool:
        """Has it been standing here for a while with nobody on it?"""
        x1, y1, x2, y2 = bike.bbox
        # With somebody on it, the middle of the box was higher.
        middle, near = np.array([x1 + x2, y1 + y2]) / 2, 0.1 * min(x2 - x1, y2 - y1)
        return any(
            obj.label[0] in BIKES
            and len(obj.history) >= PARKED_AFTER
            and all(np.hypot(*(middle - obj.history[i])) < near for i in (-PARKED_AFTER, -1))
            for obj in self.followed
        )

    def _match(
        self, detections: list[Detection], tracks: list[_Followed], frames: int
    ) -> tuple[list[Detection], list[_Followed]]:
        """Give the tracks their new boxes, so that they overlap most in total.

        ``frames`` is how many went by since YOLO last looked. Returns the
        detections and the tracks that are left over.
        """
        if not detections or not tracks:
            return list(detections), list(tracks)

        boxes = np.array([d.bbox for d in detections], dtype=float)
        states = np.array([t.motion.bbox for t in tracks])
        scores = overlaps(boxes, states)

        newborn = np.array([t.hits == 1 for t in tracks])
        if newborn.any():
            by = NEWBORN_GROW * frames
            scores[:, newborn] = overlaps(grow(boxes, by), grow(states[newborn], by))
        if self.class_aware:
            wanted = np.array([self._kind(d.class_label) for d in detections])
            have = np.array([self._kind(t.label[0]) for t in tracks])
            scores[wanted[:, None] != have[None, :]] = 0.0  # never matched across kinds

        used, found = set(), set()
        for d, t in zip(*linear_sum_assignment(-scores), strict=True):
            if scores[d, t] >= self.iou_threshold:
                tracks[t].update(detections[d])
                used.add(d)
                found.add(t)
        return (
            [det for d, det in enumerate(detections) if d not in used],
            [track for t, track in enumerate(tracks) if t not in found],
        )
