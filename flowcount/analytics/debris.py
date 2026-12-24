"""Things on the road that YOLO has no name for: a lost load, a box, a tire.

YOLO only finds the types it has learned. So this compares what the road looks like with what it
looked like before. Both pictures are the median of several frames, so nothing that only drives
past is in them. Where they differ clearly, something was put down or taken away.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..boxes import shared_area
from .base import Event, FrameContext, Point
from .visits import Moment

# The video is shrunk to this width.
LOOK_WIDTH = 640

# A picture of the road is the median of this many frames. They are spread over twice the time
# after which a thing is reported. So it is in the picture once it has been there for that time.
FRAMES = 15

# After this many new frames there is a new picture of the road.
NEW_FRAMES = 3

# How much a color has to change, from 0 to 255, before a place looks different.
CHANGED = 25

# How much most of a thing has to differ from the road. The shadow of a cloud stays below that. So
# does a gray thing on gray asphalt, which is then missed.
FAINTEST = 50

# A thing has to contain a square of this many pixels. In a video 1920 wide that is 15 pixels.
SMALLEST = 5

# When something is put down, the outline of its place gets clearer by this factor. When it is
# taken away, it gets less clear.
CLEARER = 1.25


@dataclass(eq=False)
class Thing:
    event: Event  # the one that reported it
    box: list[float]  # in pixels of the video
    since: float  # Moment.seconds


class RoadWatch:
    """The ``debris`` alerts of one zone."""

    def __init__(self, polygon: Sequence[Point]):
        self.things: list[Thing] = []
        self._polygon = np.array(polygon, dtype=float)
        self._found = 0
        self._next_look = 0.0  # Moment.seconds
        self._frames: deque[np.ndarray] = deque(maxlen=FRAMES)
        self._new_frames = 0
        # Pictures of the road, the oldest first. That one has no frames in common with a new one.
        self._roads: deque[np.ndarray] = deque(maxlen=FRAMES // NEW_FRAMES)

    def update(self, zone: str, seconds: float, ctx: FrameContext, now: Moment) -> list[Event]:
        """Report what has been lying in the zone for this many seconds, and what is gone."""
        if ctx.frame is None or now.seconds < self._next_look:
            return []
        self._next_look = now.seconds + 2 * seconds / FRAMES
        frame, scale, corner = self._cut_out(ctx)
        if self._frames and self._frames[-1].shape != frame.shape:  # the video has another size
            self._frames.clear()
            self._roads.clear()
        self._frames.append(frame)
        self._new_frames += 1
        if len(self._frames) < FRAMES or self._new_frames < NEW_FRAMES:
            return []

        self._new_frames = 0
        road = np.median(self._frames, axis=0).astype(np.uint8)
        inside = np.zeros(road.shape[:2], np.uint8)
        polygon = (self._polygon * scale - corner).round().astype(np.int32)
        cv2.fillPoly(inside, [polygon], 1)
        changes = find_changes(self._roads[0], road, inside > 0) if self._roads else []
        self._roads.append(road)

        events = []
        for (x, y, w, h), is_new in changes:
            left, top = corner
            box = [v / scale for v in (left + x, top + y, left + x + w, top + y + h)]
            known = [thing for thing in self.things if shared_area(thing.box, box) > 0]
            if is_new and not known:
                self._found += 1
                data = {"zone": zone, "dwell_s": seconds, "box": [round(v) for v in box]}
                event = Event("debris", self._found, "object", ctx.frame_index, ctx.timestamp, data)
                self.things.append(Thing(event, box, now.seconds - seconds))
                events.append(event)
            elif not is_new:
                # It has been gone for as long as it takes to notice something new.
                events += [self._end(thing, now, now.seconds - seconds) for thing in known]
        return events

    def end_all(self, now: Moment) -> list[Event]:
        """End the alerts that are on, because nobody watches for them any more."""
        return [self._end(thing, now, now.seconds) for thing in list(self.things)]

    def _end(self, thing: Thing, now: Moment, until: float) -> Event:
        self.things.remove(thing)
        lasted = max(0.0, round(until - thing.since, 2))
        data = {**thing.event.data, "dwell_s": lasted}
        number, label = thing.event.track_id, thing.event.class_label
        return Event("debris_clear", number, label, now.frame_index, now.timestamp, data)

    def _cut_out(self, ctx: FrameContext) -> tuple[np.ndarray, float, np.ndarray]:
        """The part of the frame around the zone, shrunk, and with the road under every vehicle.

        Also returns how much it was shrunk, and where its upper left corner is.
        """
        assert ctx.frame is not None
        height, width = ctx.frame.shape[:2]
        scale = min(1.0, LOOK_WIDTH / width)
        small = cv2.resize(ctx.frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ends = np.array([self._polygon.min(axis=0), self._polygon.max(axis=0)]) * scale
        ends += [[-SMALLEST], [SMALLEST]]  # a thing at the edge has an outline, too
        (left, top), (right, bottom) = ends.clip(0, small.shape[1::-1]).astype(int)
        part = small[top:bottom, left:right].copy()
        if self._roads and self._roads[-1].shape == part.shape:
            for track in ctx.tracks:
                x1, y1, x2, y2 = np.array(track.bbox) * scale - [left, top, left, top]
                hidden = np.s_[
                    max(0, int(y1)) : max(0, round(y2)), max(0, int(x1)) : max(0, round(x2))
                ]
                part[hidden] = self._roads[-1][hidden]
        return part, scale, np.array([left, top])


def find_changes(before: np.ndarray, after: np.ndarray, inside: np.ndarray) -> list[tuple]:
    """Where something was put down (True) or taken away (False), as [((x, y, w, h), True), ...].

    ``inside`` is True in the zone. A change has to be there with at least half of its pixels.
    """
    change = cv2.absdiff(after, before).max(axis=2)
    changed = np.where(change > CHANGED, 1, 0).astype(np.uint8)
    square = np.ones((SMALLEST, SMALLEST), np.uint8)
    changed = np.asarray(cv2.morphologyEx(changed, cv2.MORPH_CLOSE, square))  # fill small gaps
    changed = np.asarray(cv2.morphologyEx(changed, cv2.MORPH_OPEN, square))  # drop small spots
    _, places, sizes, _ = cv2.connectedComponentsWithStats(changed)

    found = []
    for number, (x, y, w, h, _) in enumerate(sizes[1:], start=1):  # 0 is where nothing changed
        near = np.s_[max(0, y - 2) : y + h + 2, max(0, x - 2) : x + w + 2]
        place = places[near] == number
        if inside[near][place].mean() < 0.5 or np.median(change[near][place]) < FAINTEST:
            continue
        clearer = outline(after[near], place) / max(1.0, outline(before[near], place))
        if clearer > CLEARER or clearer < 1 / CLEARER:
            found.append(((x, y, w, h), clearer > 1))
    return found


def outline(picture: np.ndarray, place: np.ndarray) -> float:
    """How sharply the color changes along the edge of a place."""
    across, down = (np.asarray(cv2.Sobel(picture, cv2.CV_32F, *way)) for way in ((1, 0), (0, 1)))
    sharpness = np.hypot(across, down).max(axis=2)
    around = np.ones((3, 3), np.uint8)
    mask = place.astype(np.uint8)
    edge = np.asarray(cv2.dilate(mask, around)) > np.asarray(cv2.erode(mask, around))
    return float(sharpness[edge].mean())
