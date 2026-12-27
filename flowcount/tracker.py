"""Follows every vehicle from frame to frame and gives it a number.

A vehicle being followed is called a track. The tracker predicts where the box of each track
should be in the next frame, then pairs the predictions with YOLO's new boxes so that they
overlap as much as possible in total (SORT, Bewley et al., 2016). It does this in two rounds,
as in ByteTrack (Zhang et al., 2022): first the boxes with a high confidence, then the others.
Only a box with a high confidence starts a new track.

docs/DESIGN.md explains how one vehicle is kept from getting two numbers.

Example:
    detector, tracker = ObjectDetector(), Tracker()
    for frame in video:
        for track in tracker.update(detector.detect(frame)):
            print(track.id, track.class_label, track.bbox)
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .boxes import SAME_VEHICLE, grow, iou, iou_matrix, share_of_smaller
from .detector import Detection
from .motion import BoxMotion
from .riders import BIKES, BikeWithRider, join_riders

# YOLO often mixes these up from one frame to the next.
LOOKALIKES = ("car", "truck", "bus")

# Two boxes of lookalikes that overlap more than this are one vehicle.
DOUBLE_BOX_IOU = 0.7

# If one of the two lies inside the other, this much overlap is enough to keep the second one
# from starting a new vehicle.
SECOND_BOX_IOU = 0.3

# After one detection a track has no speed yet, and the next box of a fast car may not overlap
# the first one, above all with --detect-every. So for this match both boxes are grown on every
# side by this fraction of their size, for each frame since YOLO last ran.
NEWBORN_GROW = 0.3

# If YOLO finds only the rider or only the bike, that box belongs to the track of both when
# this much of it lies inside.
RIDER_INSIDE = 0.7

# A bike is parked if nobody was on it this many detections ago, and it was in the same place,
# to within this fraction of its size.
PARKED_AFTER = 30
PARKED_WITHIN = 0.1

# Positions kept per track, to draw its path and to see where it came from.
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
    # Centers of its detected boxes, oldest first.
    history: list[tuple[float, float]] = field(default_factory=list)

    def __repr__(self):
        return (
            f"Track(id={self.id}, {self.class_label}, "
            f"conf={self.confidence:.2f}, speed={self.get_speed():.1f}px/frame)"
        )

    def get_speed(self) -> float:
        """Speed in pixels per frame."""
        return math.hypot(*self.velocity)

    def get_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class _Followed:
    """What the tracker knows about one vehicle."""

    def __init__(self, track_id: int, det: Detection):
        self.id = track_id
        self.motion = BoxMotion(det.bbox)
        self.hits = 1
        self.age = 0
        self.time_since_update = 0  # frames since the last detection
        self.misses = 0  # how often YOLO has run since then
        self.confidence = det.confidence
        # class name -> confidence of all its detections added up
        self.votes: defaultdict[str, float] = defaultdict(float)
        self.history: deque[tuple[float, float]] = deque(maxlen=HISTORY_LENGTH)
        self._remember(det)

    def _remember(self, det: Detection) -> None:
        """Add a detection to the votes and the history."""
        if isinstance(det, BikeWithRider):  # the person seen until now was riding this bike
            self.votes.pop("person", None)
        self.votes[det.class_label] += det.confidence
        x1, y1, x2, y2 = det.bbox
        self.history.append(((x1 + x2) / 2, (y1 + y2) / 2))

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
        self._remember(det)

    def miss(self) -> None:
        """YOLO didn't find it. It is probably hidden, so its size stays the same."""
        self.misses += 1
        self.motion.stop_resizing()

    def is_same_bike(self, det: Detection) -> bool:
        """True if one box is around a bike and its rider, and the other around only one of them."""
        labels = (self.label, det.class_label)
        if labels == ("person", "person"):
            return False
        return (
            all(label == "person" or label in BIKES for label in labels)
            and share_of_smaller(self.motion.bbox, det.bbox) >= RIDER_INSIDE
        )

    def update_from_part(self, det: Detection) -> None:
        """Update with a box around only the bike or only the rider.

        The box of a rider doesn't say where the bike is, so then the prediction is used.
        """
        if det.class_label == "person":
            self.motion.stop_resizing()
            det = Detection(self.motion.bbox, self.label, det.confidence)
        self.update(det)

    @property
    def label(self) -> str:
        """The class name with the highest total confidence so far."""
        return max(self.votes, key=self.votes.__getitem__)

    def as_track(self) -> Track:
        return Track(
            id=self.id,
            bbox=self.motion.bbox,
            class_label=self.label,
            confidence=self.confidence,
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
            velocity=self.motion.velocity,
            history=list(self.history),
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
            min_hits: Detections needed before a new track is shown.
            iou_threshold: IOU needed between a box and the prediction for a track.
            class_aware: Never match a box to a track of another kind, so that a
                person can't take over a car's number.
            track_high_thresh: Confidence a box needs to start a new track.
            track_low_thresh: Boxes between this and ``track_high_thresh`` can
                only continue a track.
            output_coast: Keep showing a track at its predicted position for this
                many missed detections in a row.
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
        frames = self._skipped + 1  # since YOLO last ran
        self._skipped = 0

        detections = self._drop_double_boxes(join_riders(detections, self._is_parked))
        high = [d for d in detections if d.confidence >= self.track_high_thresh]
        low = [
            d for d in detections if self.track_low_thresh <= d.confidence < self.track_high_thresh
        ]
        new, waiting = self._match(high, self.followed, frames)
        _, missed = self._match(low, waiting, frames)

        for det in new:
            bike = next((track for track in missed if track.is_same_bike(det)), None)
            if bike:
                bike.update_from_part(det)
                missed.remove(bike)
            elif not self._is_second_box(det):
                self.followed.append(_Followed(self._next_id, det))
                self._next_id += 1
        for track in missed:
            track.miss()

        self.followed = [t for t in self.followed if t.time_since_update <= self.max_age]
        return self._in_view()

    def predict_only(self) -> list[Track]:
        """Move on one frame without running YOLO on it. Returns the tracks to show."""
        self._predict()
        self._skipped += 1
        return self._in_view()

    def _predict(self) -> None:
        for track in self.followed:
            track.predict()

    def _in_view(self) -> list[Track]:
        return [
            t.as_track()
            for t in self.followed
            if t.hits >= self.min_hits and t.misses <= self.output_coast
        ]

    def _kind(self, label: str) -> str:
        """Classes that YOLO mixes up are one kind, and only boxes of one kind are matched."""
        if label in self.lookalikes:
            return "lookalike"
        if label == "person" or label in BIKES:
            return "person or bike"  # from far away, YOLO often finds only the person on a bike
        return label

    def _look_alike(self, a: str, b: str) -> bool:
        return any(a in group and b in group for group in (self.lookalikes, BIKES))

    def _is_double_box(self, a: Detection, b: Detection) -> bool:
        """True if two boxes are on one vehicle, for example one as a car and one as a truck."""
        return (
            self._look_alike(a.class_label, b.class_label) and iou(a.bbox, b.bbox) > DOUBLE_BOX_IOU
        )

    def _drop_double_boxes(self, detections: list[Detection]) -> list[Detection]:
        """Of two boxes on one vehicle, keep the more confident one."""
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda d: -d.confidence):
            if not any(self._is_double_box(det, other) for other in kept):
                kept.append(det)
        return kept

    def _is_second_box(self, det: Detection) -> bool:
        """True if a vehicle that already has a box in this frame seems to have this one, too.

        When the sun is low, YOLO can draw one box around a car and another one around the car
        and its shadow. They overlap less than other double boxes, but one is inside the other.
        """
        return any(
            track.time_since_update == 0
            and self._look_alike(track.label, det.class_label)
            and share_of_smaller(track.motion.bbox, det.bbox) >= SAME_VEHICLE
            and iou(track.motion.bbox, det.bbox) >= SECOND_BOX_IOU
            for track in self.followed
        )

    def _is_parked(self, bike: Detection) -> bool:
        """True if this bike has been standing here without a rider.

        A track follows the box around the bike and its rider, so the middle of its box is
        higher while there is a rider.
        """
        x1, y1, x2, y2 = bike.bbox
        near = PARKED_WITHIN * min(x2 - x1, y2 - y1)

        def is_here(center: tuple[float, float]) -> bool:
            return math.dist(center, ((x1 + x2) / 2, (y1 + y2) / 2)) < near

        return any(
            track.label in BIKES
            and len(track.history) >= PARKED_AFTER
            and is_here(track.history[-PARKED_AFTER])
            and is_here(track.history[-1])
            for track in self.followed
        )

    def _match(
        self, detections: list[Detection], tracks: list[_Followed], frames: int
    ) -> tuple[list[Detection], list[_Followed]]:
        """Give the tracks their new boxes, so that the total IOU is as high as possible.

        ``frames`` is how many have passed since YOLO last ran. Returns the detections and
        the tracks that are left over.
        """
        if not detections or not tracks:
            return list(detections), list(tracks)

        boxes = np.array([d.bbox for d in detections], dtype=float)
        predicted = np.array([t.motion.bbox for t in tracks])
        scores = iou_matrix(boxes, predicted)

        newborn = np.array([t.hits == 1 for t in tracks])
        if newborn.any():
            by = NEWBORN_GROW * frames
            scores[:, newborn] = iou_matrix(grow(boxes, by), grow(predicted[newborn], by))
        if self.class_aware:
            found = np.array([self._kind(d.class_label) for d in detections])
            known = np.array([self._kind(t.label) for t in tracks])
            scores[found[:, None] != known[None, :]] = 0.0

        rows, columns = linear_sum_assignment(scores, maximize=True)
        used_detections, used_tracks = set(), set()
        for d, t in zip(rows, columns, strict=True):
            if scores[d, t] >= self.iou_threshold:
                tracks[t].update(detections[d])
                used_detections.add(d)
                used_tracks.add(t)
        return (
            [det for d, det in enumerate(detections) if d not in used_detections],
            [track for t, track in enumerate(tracks) if t not in used_tracks],
        )
