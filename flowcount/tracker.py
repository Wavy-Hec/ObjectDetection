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
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .boxes import grow, iou, iou_matrix, share_of_smaller
from .detector import Detection
from .motion import BoxMotion
from .riders import BIKES, BikeWithRider, join_riders

# YOLO often mixes these up from one frame to the next.
LOOKALIKES = ("car", "truck", "bus")

# Two boxes of lookalikes that overlap more than this are one vehicle.
DOUBLE_BOX_IOU = 0.7

# How far to grow a box on every side while its track has no speed yet: this fraction of its
# size, for every frame since YOLO last ran. Without it, a fast car's second box doesn't
# overlap its first one, above all with --detect-every.
NEWBORN_GROW = 0.3

# If YOLO finds only the rider or only the bike, that box belongs to the track of both when
# this much of it lies inside.
RIDER_INSIDE = 0.7

# A bike is parked if nobody was on it this many detections ago, and it was in the same place,
# to within a tenth of its size.
PARKED_AFTER = 30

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
    class_id: int = -1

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
    """The tracker's own notes about one vehicle."""

    def __init__(self, track_id: int, det: Detection):
        self.id = track_id
        self.motion = BoxMotion(det.bbox)
        self.hits = 1
        self.age = 0
        self.time_since_update = 0  # frames since the last detection
        self.misses = 0  # how often YOLO has run since then
        self.confidence = det.confidence
        # (class name, class id) -> confidence of all its detections added up
        self.votes: defaultdict[tuple[str, int], float] = defaultdict(float)
        self.history: list[tuple[float, float]] = []
        self._note(det)

    def _note(self, det: Detection) -> None:
        if isinstance(det, BikeWithRider):  # so it never was only a person
            self.votes = defaultdict(
                float, {name: v for name, v in self.votes.items() if name[0] != "person"}
            )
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

    def miss(self) -> None:
        """YOLO didn't find it. It is probably occluded, so expect it to keep its size."""
        self.misses += 1
        self.motion.rate[2:] = 0

    def is_part_of(self, det: Detection) -> bool:
        """True if one is a bike with its rider, and the other only the bike or the rider."""
        names = {self.label[0], det.class_label}
        if names == {"person"} or not names <= {"person", *BIKES}:
            return False
        return share_of_smaller(self.motion.bbox, det.bbox) >= RIDER_INSIDE

    def update_from_part(self, det: Detection) -> None:
        """If YOLO found only the rider, take both to be where they were expected."""
        if det.class_label == "person":
            self.motion.rate[2:] = 0
            det = Detection(self.motion.bbox, self.label[0], det.confidence, self.label[1])
        self.update(det)

    @property
    def label(self) -> tuple[str, int]:
        """The (class name, class id) with the highest total confidence so far."""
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
            min_hits: Detections needed before a new track is shown.
            iou_threshold: IOU needed between a box and the prediction for a track.
            class_aware: Never match a box to a track of another kind, so that a
                person can't take over a car's number.
            track_high_thresh: Confidence a box needs to start a new track.
            track_low_thresh: Boxes between this and ``track_high_thresh`` can
                only continue a track.
            output_coast: Keep showing a track at its predicted position for this
                many missed detections, so that it doesn't blink.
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
            of = next((t for t in missed if t.time_since_update and t.is_part_of(det)), None)
            if of:
                of.update_from_part(det)
            else:
                self.followed.append(_Followed(self._next_id, det))
                self._next_id += 1
        for track in missed:
            if track.time_since_update:
                track.miss()

        # Forget vehicles that haven't been detected for too long.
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
        # From far away it often finds only the person on a bike.
        return "person or bike" if label == "person" or label in BIKES else label

    def _look_alike(self, a: Detection, b: Detection) -> bool:
        return any({a.class_label, b.class_label} <= set(g) for g in (self.lookalikes, BIKES))

    def _drop_double_boxes(self, detections: list[Detection]) -> list[Detection]:
        """If two boxes are on one vehicle, say as a car and a truck, keep the more confident."""
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda d: -d.confidence):
            if not any(
                self._look_alike(det, other) and iou(det.bbox, other.bbox) > DOUBLE_BOX_IOU
                for other in kept
            ):
                kept.append(det)
        return kept

    def _is_parked(self, bike: Detection) -> bool:
        """True if this bike has been standing here with nobody on it.

        A track follows the box around the bike and its rider, so the middle of its box is
        higher while somebody is on it.
        """
        x1, y1, x2, y2 = bike.bbox
        near = 0.1 * min(x2 - x1, y2 - y1)

        def is_here(center: tuple[float, float]) -> bool:
            return math.dist(center, ((x1 + x2) / 2, (y1 + y2) / 2)) < near

        return any(
            track.label[0] in BIKES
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
            known = np.array([self._kind(t.label[0]) for t in tracks])
            scores[found[:, None] != known[None, :]] = 0.0

        used_detections, used_tracks = set(), set()
        for d, t in zip(*linear_sum_assignment(-scores), strict=True):
            if scores[d, t] >= self.iou_threshold:
                tracks[t].update(detections[d])
                used_detections.add(d)
                used_tracks.add(t)
        return (
            [det for d, det in enumerate(detections) if d not in used_detections],
            [track for t, track in enumerate(tracks) if t not in used_tracks],
        )
