"""Everything FlowCount draws on the video.

Each color has one meaning. White is a vehicle being followed, yellow a counting
line and a vehicle it has just counted, blue a zone, and red an alert: somebody
going the wrong way, or staying in a zone for too long.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector import Detection
from .tracker import Track

# BGR, like every OpenCV color.
WHITE = (240, 244, 245)
YELLOW = (0, 205, 255)
RED = (52, 48, 222)
BLUE = (255, 178, 96)
INK = (38, 33, 29)  # dark text, and the background of white text

# Overpass, the open version of the typeface on US road signs (see fonts/OFL.txt).
FONT_FILE = Path(__file__).resolve().parent / "fonts" / "Overpass.ttf"

Point = Sequence[float]
Box = tuple[int, int, int, int]  # x1, y1, x2, y2


class Canvas:
    """A frame to draw on.

    All sizes below are for a 1280x720 picture. They grow with the frame, so a 4K
    video is as readable as a webcam. A label never covers one that is already there,
    so write the most important ones first.
    """

    def __init__(self, frame: np.ndarray):
        self.frame = frame
        self.height, self.width = frame.shape[:2]
        self.scale = max(0.5, min(self.width / 1280, self.height / 720))
        self._labels: list[Box] = []  # where there is one already

    def _px(self, size: float) -> int:
        return max(1, round(size * self.scale))

    def label(
        self,
        parts: str | tuple,
        places: Iterable[Point],
        color: tuple = WHITE,
        background: tuple = INK,
        size: float = 14,
        required: bool = True,
    ) -> None:
        """Write a label in the first of ``places`` where it covers no other label.

        Args:
            parts: The text. A number in between texts is an arrow, as an angle:
                0 points up, 90 to the right.
            places: Top left corners. A place that is partly outside the picture
                is moved inside.
            required: If every place is taken, use the first one anyway.
        """
        text = (parts,) if isinstance(parts, str) else parts
        plate = _plate(text, max(11, self._px(size)), color, background)
        h, w = plate.shape[:2]
        if h > self.height or w > self.width:
            return
        boxes = []
        for x, y in places:
            left = int(np.clip(x, 0, self.width - w))
            top = int(np.clip(y, 0, self.height - h))
            boxes.append((left, top, left + w, top + h))
        free = [box for box in boxes if not any(_touch(box, other) for other in self._labels)]
        if not free and not required:
            return
        left, top, right, bottom = (free or boxes)[0]
        self.frame[top:bottom, left:right] = plate
        self._labels.append((left, top, right, bottom))

    def label_size(self, parts: str | tuple, size: float = 14) -> tuple[int, int]:
        """(width, height) a label will have."""
        text = (parts,) if isinstance(parts, str) else parts
        h, w = _plate(text, max(11, self._px(size)), WHITE, INK).shape[:2]
        return w, h

    def _tint(self, box: Box, color: tuple, strength: float) -> None:
        x1, y1, x2, y2 = (max(0, v) for v in box)  # a negative start would wrap around
        area = self.frame[y1:y2, x1:x2]
        if area.size:
            solid = np.full_like(area, color)
            area[:] = cv2.addWeighted(area, 1 - strength, solid, strength, 0)

    def boxes(
        self,
        tracks: Sequence[Track],
        marks: Mapping[int, str] | None = None,
        show_trails: bool = False,
    ) -> None:
        """A thin box around every vehicle.

        ``marks`` says what just happened to a vehicle: ``{track id: "counted"}``
        turns it yellow, and ``"wrong_way"`` red.
        """
        for track in tracks if show_trails else ():
            self._trail(track)
        for track in tracks:
            x1, y1, x2, y2 = (round(v) for v in track.bbox)
            mark = (marks or {}).get(track.id)
            color = {None: WHITE, "counted": YELLOW, "wrong_way": RED}[mark]
            if mark:
                self._tint((x1, y1, x2, y2), color, 0.25)
            cv2.rectangle(self.frame, (x1, y1), (x2, y2), color, self._px(2.5 if mark else 1.4))

    def names(
        self,
        tracks: Sequence[Track],
        marks: Mapping[int, str] | None = None,
        show_speed: bool = False,
    ) -> None:
        """The type and number of every vehicle, where there is room for a label."""
        marks = marks or {}
        # Vehicles that something happened to come first, then the nearest ones.
        for track in sorted(tracks, key=lambda t: (t.id not in marks, -t.bbox[3])):
            mark = marks.get(track.id)
            text = f"{track.class_label} {track.id}"
            if show_speed:
                text += f"  {track.get_speed():.1f} px/frame"
            if mark == "wrong_way":
                text += "  wrong way"
            left, top, right, _ = track.bbox
            width, height = self.label_size(text)
            if mark is None and not show_speed and width > 1.25 * (right - left):
                continue  # far away: a label would hide it, and its neighbors
            color, background = {"counted": (INK, YELLOW), "wrong_way": (WHITE, RED)}.get(
                mark or "", (WHITE, INK)
            )
            self.label(text, [(left, top - height)], color, background, required=False)

    def _trail(self, track: Track, opacity: float = 0.55) -> None:
        """The path a vehicle took. Not drawn for one that stands still."""
        points = np.array(track.history[-40:], dtype=float)
        x1, y1, x2, y2 = track.bbox
        if len(points) < 2 or np.ptp(points, axis=0).max() < 0.5 * min(x2 - x1, y2 - y1):
            return
        if len(points) > 5:  # average neighbors, because boxes shake a little
            points = np.column_stack(
                [np.convolve(axis, np.ones(5) / 5, "valid") for axis in points.T]
            )
        line = self._px(1.5)
        x, y, w, h = cv2.boundingRect(points.astype(np.int32))
        left, top = max(x - line, 0), max(y - line, 0)
        area = self.frame[top : max(y + h + line, 0), left : max(x + w + line, 0)]
        if area.size:
            drawn = area.copy()
            path = (points - (left, top)).round().astype(np.int32)
            cv2.polylines(drawn, [path], False, WHITE, line, cv2.LINE_AA)
            area[:] = cv2.addWeighted(drawn, opacity, area, 1 - opacity, 0)

    def count_line(
        self, p1: Point, p2: Point, name: str, ins: int, outs: int, alert: bool = False
    ) -> None:
        """A counting line. Its label has the counts, with an arrow for each way."""
        color = RED if alert else YELLOW
        ends = [(round(x), round(y)) for x, y in (p1, p2)]
        for stroke, width in ((INK, self._px(4.5)), (color, self._px(3))):  # a dark edge
            cv2.line(self.frame, ends[0], ends[1], stroke, width, cv2.LINE_AA)

        inward = inward_angle(p1, p2)
        text = (name, inward, f"{ins:,} in", inward + 180, f"{outs:,} out")
        w, h = self.label_size(text, size=17)
        gap = self._px(10)
        (x1, y1), (x2, y2) = sorted(ends)  # left end first
        places = [
            (x1 - gap - w, y1 - h // 2),
            (x2 + gap, y2 - h // 2),
            (x1 + gap, y1 - gap - h),
            (x1 + gap, y1 + gap),
            (x2 - w, y2 - gap - h),
            (x2 - w, y2 + gap),
        ]

        def beside_the_line(place: Point) -> bool:
            x = int(np.clip(place[0], 0, max(0, self.width - w)))
            y = int(np.clip(place[1], 0, max(0, self.height - h)))
            return not cv2.clipLine((x - 2, y - 2, w + 4, h + 4), *ends)[0]

        places = [p for p in places if beside_the_line(p)] or places
        self.label(text, places, WHITE if alert else INK, color, size=17)

    def zone(self, polygon: Sequence[Point], text: str, alert: bool = False) -> None:
        """An area, lightly tinted, with its label on top of it."""
        color = RED if alert else BLUE
        points = np.array(polygon, dtype=float).round().astype(np.int32)
        x, y, w, h = cv2.boundingRect(points)
        left, top = max(x, 0), max(y, 0)
        area = self.frame[top : max(y + h, 0), left : max(x + w, 0)]
        if area.size:
            tinted = area.copy()
            cv2.fillPoly(tinted, [points - (left, top)], color)
            area[:] = cv2.addWeighted(tinted, 0.2, area, 0.8, 0)
        cv2.polylines(self.frame, [points], True, color, self._px(2), cv2.LINE_AA)
        width, height = self.label_size(text, size=17)
        gap = self._px(4)
        places = [(x, y - gap - height), (x, y + h + gap), (x + w - width, y - gap - height)]
        self.label(text, places, WHITE if alert else INK, color, size=17)

    def shapes(self, detections: Sequence[Detection], strength: float = 0.35) -> None:
        """Tint the exact shape of every detection that has one (--segmentation)."""
        for found in detections:
            if found.mask is None:
                continue
            mask = found.mask
            if mask.shape != (self.height, self.width):
                mask = cv2.resize(mask, (self.width, self.height))
            inside = mask > 0.5
            tinted = self.frame[inside] * (1 - strength) + np.array(WHITE) * strength
            self.frame[inside] = tinted.astype(np.uint8)


def inward_angle(p1: Point, p2: Point) -> int:
    """Which way "in" is across a line: 0 is up in the picture, 90 to the right.

    "In" is to your right when you stand on p1 and look at p2.
    """
    (x1, y1), (x2, y2) = p1, p2
    return round(math.degrees(math.atan2(y1 - y2, x1 - x2)))


def _touch(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@lru_cache(maxsize=2048)
def _plate(parts: tuple, height: int, color: tuple, background: tuple) -> np.ndarray:
    """Text and arrows on a solid background. Drawn once, then reused."""
    big = 4  # draw it large and shrink it: smoother edges, even letter spacing
    size = height * big
    font = ImageFont.truetype(str(FONT_FILE), size)
    font.set_variation_by_axes([650])
    ascent, descent = font.getmetrics()
    pad, space, arrow = round(size * 0.4), round(size * 0.35), round(size * 0.75)

    widths = [int(font.getlength(p)) if isinstance(p, str) else arrow for p in parts]
    # After an arrow comes a small space, elsewhere a wide one.
    spaces = [space if not isinstance(p, str) else 2 * space for p in parts[:-1]]
    image = Image.new(
        "RGB", (sum(widths) + sum(spaces) + 2 * pad, ascent + descent + pad // 2), background
    )
    draw, x = ImageDraw.Draw(image), pad
    for part, width, after in zip(parts, widths, [*spaces, 0], strict=True):
        if isinstance(part, str):
            draw.text((x, pad // 2), part, font=font, fill=color)
        else:
            draw.polygon(_arrow(x + arrow / 2, pad // 2 + ascent * 0.62, arrow, part), fill=color)
        x += width + after
    shrunk = (max(1, image.width // big), max(1, image.height // big))
    return cv2.resize(np.asarray(image), shrunk, interpolation=cv2.INTER_AREA)


def _arrow(x: float, y: float, size: float, angle: float) -> list[tuple[float, float]]:
    """The corners of an arrow like those on road signs, centered on (x, y)."""
    up = [(0, -5), (5, 0.5), (2, 0.5), (2, 5), (-2, 5), (-2, 0.5), (-5, 0.5)]
    sin, cos = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    k = size / 10
    return [(x + (px * cos - py * sin) * k, y + (px * sin + py * cos) * k) for px, py in up]
