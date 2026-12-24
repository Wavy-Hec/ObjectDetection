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

from ..boxes import SAME_PLACE, share_inside, share_of_smaller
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

# How much most of a thing has to differ from the road. A faint shadow stays below that. So does a
# gray thing on gray asphalt, which is then missed.
FAINTEST = 50

# A thing has to contain a square of this many pixels. In a video 1920 wide that is 15 pixels.
SMALLEST = 5

# A change that covers more than this share of the picture is the light, for example when the sun
# comes out.
LARGEST = 0.05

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
        self._size: tuple[int, ...] = ()  # height and width of the video

    def _start(self, height: int, width: int) -> None:
        """Set up everything that depends on the size of the video."""
        self._size = height, width
        self._scale = min(1.0, LOOK_WIDTH / width)
        self._largest = LARGEST * height * width * self._scale**2
        polygon = self._polygon * self._scale
        # Some space around the zone, because a thing at its edge has an outline, too.
        ends = np.array([polygon.min(axis=0) - SMALLEST, polygon.max(axis=0) + SMALLEST])
        ends = ends.clip(0, [width * self._scale, height * self._scale]).astype(int)
        (self._left, self._top), (right, bottom) = ends
        self._part = np.s_[self._top : bottom, self._left : right]
        inside = np.zeros((bottom - self._top, right - self._left), np.uint8)
        corners = (polygon - [self._left, self._top]).round().astype(np.int32)
        self._inside = np.asarray(cv2.fillPoly(inside, [corners], 1)) > 0

        self._frames: deque[np.ndarray] = deque(maxlen=FRAMES)
        self._new_frames = 0
        # Pictures of the road, the oldest first. That one has no frames in common with a new one.
        self._roads: deque[np.ndarray] = deque(maxlen=FRAMES // NEW_FRAMES)

    def update(self, zone: str, seconds: float, ctx: FrameContext, now: Moment) -> list[Event]:
        """Report what has been lying in the zone for this many seconds, and what is gone."""
        if ctx.frame is None or now.seconds < self._next_look:
            return []
        self._next_look = now.seconds + 2 * seconds / FRAMES
        if ctx.frame.shape[:2] != self._size:
            self._start(*ctx.frame.shape[:2])
        self._frames.append(self._look(ctx.frame, ctx.tracks))
        self._new_frames += 1
        if len(self._frames) < FRAMES or self._new_frames < NEW_FRAMES:
            return []

        self._new_frames = 0
        road = np.median(self._frames, axis=0).astype(np.uint8)
        events = []
        if self._roads:
            for place, is_new in find_changes(self._roads[0], road, self._inside, self._largest):
                box = self._in_the_video(place)
                if is_new:
                    events += self._put_down(zone, seconds, box, now)
                else:
                    events += self._take_away(seconds, box, now)
        self._roads.append(road)
        return events

    def _put_down(self, zone: str, seconds: float, box: list[float], now: Moment) -> list[Event]:
        """Report a new thing, unless the box is only a part of a known one."""
        if any(share_of_smaller(thing.box, box) >= SAME_PLACE for thing in self.things):
            return []
        self._found += 1
        data = {"zone": zone, "dwell_s": seconds, "box": [round(v) for v in box]}
        event = Event("debris", self._found, "object", now.frame_index, now.timestamp, data)
        self.things.append(Thing(event, box, now.seconds - seconds))
        return [event]

    def _take_away(self, seconds: float, box: list[float], now: Moment) -> list[Event]:
        """End the alerts about the things that were in this box."""
        gone = [thing for thing in self.things if share_inside(thing.box, box) >= SAME_PLACE]
        # The road looks empty again only some time after they were taken away.
        return [self._end(thing, now, now.seconds - seconds) for thing in gone]

    def end_all(self, now: Moment) -> list[Event]:
        """End all alerts, for when they are switched off or the zone is removed."""
        return [self._end(thing, now, now.seconds) for thing in list(self.things)]

    def _end(self, thing: Thing, now: Moment, until: float) -> Event:
        self.things.remove(thing)
        lasted = max(0.0, round(until - thing.since, 2))
        data = {**thing.event.data, "dwell_s": lasted}
        number, label = thing.event.track_id, thing.event.class_label
        return Event("debris_clear", number, label, now.frame_index, now.timestamp, data)

    def _look(self, frame: np.ndarray, tracks: Sequence) -> np.ndarray:
        """The part of the frame around the zone, shrunk, and with the road under every vehicle."""
        shrink = self._scale
        small = cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        part = small[self._part].copy()
        if self._roads:
            corner = [self._left, self._top] * 2
            for track in tracks:
                x1, y1, x2, y2 = (np.array(track.bbox) * shrink - corner).round().astype(int)
                hidden = np.s_[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
                part[hidden] = self._roads[-1][hidden]
        return part

    def _in_the_video(self, place: tuple[int, int, int, int]) -> list[float]:
        """The box of a place, in pixels of the video."""
        x, y, w, h = place
        left, top = self._left + x, self._top + y
        return [v / self._scale for v in (left, top, left + w, top + h)]


def find_changes(
    before: np.ndarray, after: np.ndarray, inside: np.ndarray, largest: float
) -> list[tuple[tuple[int, int, int, int], bool]]:
    """Where something was put down (True) or taken away (False): [((x, y, w, h), True), ...].

    Args:
        inside: True in the zone. At least half of a thing has to be there.
        largest: Leave out changes with more pixels than this.
    """
    change = cv2.absdiff(after, before).max(axis=2)
    changed = np.where(change > CHANGED, 1, 0).astype(np.uint8)
    square = np.ones((SMALLEST, SMALLEST), np.uint8)
    changed = np.asarray(cv2.morphologyEx(changed, cv2.MORPH_CLOSE, square))  # fill small gaps
    changed = np.asarray(cv2.morphologyEx(changed, cv2.MORPH_OPEN, square))  # drop small spots
    _, places, sizes, _ = cv2.connectedComponentsWithStats(changed)

    found = []
    for number, (x, y, w, h, area) in enumerate(sizes[1:], start=1):  # 0 is all the rest
        near = np.s_[max(0, y - 2) : y + h + 2, max(0, x - 2) : x + w + 2]
        place = places[near] == number
        if area > largest or place.all():  # it is the light
            continue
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
