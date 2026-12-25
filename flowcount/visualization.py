"""Everything FlowCount draws on the video.

White is a vehicle being tracked, yellow a counting line or a vehicle it has just
counted, blue a zone, and red an alert, such as a vehicle going the wrong way or
staying in a zone for too long.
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

# What happened to a vehicle -> the color of its box, and (text, background) of its label.
BOX_COLORS = {None: WHITE, "counted": YELLOW, "wrong_way": RED}
LABEL_COLORS = {None: (WHITE, INK), "counted": (INK, YELLOW), "wrong_way": (WHITE, RED)}

# A label that is more than this many times wider than its vehicle is left out.
LABEL_TOO_WIDE = 1.25

# Positions that --trails draws.
TRAIL_LENGTH = 40

# Overpass, the open version of the typeface on US road signs (see fonts/OFL.txt).
FONT_FILE = Path(__file__).resolve().parent / "fonts" / "Overpass.ttf"

Point = Sequence[float]
Box = tuple[int, int, int, int]  # x1, y1, x2, y2


class Canvas:
    """A frame to draw on.

    All sizes below are for a 1280x720 frame, and are scaled for other sizes. A label
    is not placed on top of an earlier one, so write the most important ones first.
    """

    def __init__(self, frame: np.ndarray):
        self.frame = frame
        self.height, self.width = frame.shape[:2]
        self.scale = max(0.5, min(self.width / 1280, self.height / 720))
        self._labels: list[Box] = []  # where the labels are
        self._lines: list[tuple[tuple[int, int], tuple[int, int]]] = []  # the counting lines
        self._waiting: list[tuple] = []  # what write_labels has to write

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
            parts: A text, or several texts and arrows. An arrow is given as its
                angle: 0 points up, 90 to the right.
            places: Top left corners. A place that is partly outside the picture
                is moved inside.
            required: If every place is taken, use the first one anyway.
        """
        plate = self._plate(parts, size, color, background)
        h, w = plate.shape[:2]
        if h > self.height or w > self.width:
            return
        boxes = [self._move_inside(place, w, h) for place in places]
        free = [box for box in boxes if not any(_touch(box, other) for other in self._labels)]
        if not free and not required:
            return
        box = (free or boxes)[0]
        left, top, right, bottom = box
        self.frame[top:bottom, left:right] = plate
        self._labels.append(box)

    def label_size(self, parts: str | tuple, size: float = 14) -> tuple[int, int]:
        """The (width, height) of a label."""
        h, w = self._plate(parts, size, WHITE, INK).shape[:2]
        return w, h

    def _plate(
        self, parts: str | tuple, size: float, color: tuple, background: tuple
    ) -> np.ndarray:
        parts = (parts,) if isinstance(parts, str) else parts
        return _draw_plate(parts, max(11, self._px(size)), color, background)

    def _move_inside(self, place: Point, width: int, height: int) -> Box:
        """The box of a label at this place, moved into the picture if necessary."""
        left = int(np.clip(place[0], 0, max(0, self.width - width)))
        top = int(np.clip(place[1], 0, max(0, self.height - height)))
        return left, top, left + width, top + height

    def boxes(
        self,
        tracks: Sequence[Track],
        marks: Mapping[int, str] | None = None,
        show_trails: bool = False,
    ) -> None:
        """Draw a box around every vehicle.

        ``marks`` has the vehicles to color: {track id: "counted" or "wrong_way"}.
        """
        marks = marks or {}
        if show_trails:
            for track in tracks:
                self._trail(track)
        for track in tracks:
            x1, y1, x2, y2 = (round(v) for v in track.bbox)
            mark = marks.get(track.id)
            width = self._px(3 if mark else 1.4)
            cv2.rectangle(self.frame, (x1, y1), (x2, y2), BOX_COLORS[mark], width)

    def names(
        self,
        tracks: Sequence[Track],
        marks: Mapping[int, str] | None = None,
        show_speed: bool = False,
        speeds: Mapping[int, float] | None = None,
    ) -> None:
        """Write the type and number of every vehicle, where there is room for a label.

        ``speeds`` has the real speeds that were measured: {track id: km/h}.
        """
        marks, speeds = marks or {}, speeds or {}
        # First the marked vehicles, then the nearest ones, which are the lowest in the picture.
        for track in sorted(tracks, key=lambda t: (t.id not in marks, -t.bbox[3])):
            mark = marks.get(track.id)
            text = f"{track.class_label} {track.id}"
            if show_speed:
                text += f"  {track.get_speed():.1f} px/frame"
            if mark == "wrong_way":
                text += "  wrong way"
            speed = f"{speeds[track.id]:.0f} km/h" if track.id in speeds else None
            if speed:
                text += f"  {speed}"
            left, top, right, _ = track.bbox
            width, height = self.label_size(text)
            if mark is None and not show_speed and width > LABEL_TOO_WIDE * (right - left):
                if not speed:
                    continue  # it is far away, and a label would hide the vehicles around it
                text = speed
            color, background = LABEL_COLORS[mark]
            self.label(text, [(left, top - height)], color, background, required=False)

    def _trail(self, track: Track, opacity: float = 0.55) -> None:
        """Draw the path of a vehicle, unless it stands still."""
        points = np.array(track.history[-TRAIL_LENGTH:], dtype=float)
        x1, y1, x2, y2 = track.bbox
        if len(points) < 2 or np.ptp(points, axis=0).max() < 0.5 * min(x2 - x1, y2 - y1):
            return
        if len(points) > 5:  # average neighbors to smooth out jitter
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

    def paths(self, paths: Iterable[np.ndarray]) -> None:
        """Thin white lines where vehicles have driven."""
        lines = [path.round().astype(np.int32) for path in paths]
        cv2.polylines(self.frame, lines, False, WHITE, self._px(1), cv2.LINE_AA)

    def count_line(
        self, p1: Point, p2: Point, name: str, ins: int, outs: int, alert: bool = False
    ) -> None:
        """Draw a counting line. ``write_labels`` adds its counts, with an arrow for each way."""
        color = RED if alert else YELLOW
        ends = (round(p1[0]), round(p1[1])), (round(p2[0]), round(p2[1]))
        self._lines.append(ends)
        for stroke, width in ((INK, self._px(5)), (color, self._px(3))):  # a dark edge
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
        self._waiting.append((text, places, WHITE if alert else INK, color))

    def zone(self, polygon: Sequence[Point], text: str, alert: bool = False) -> None:
        """Tint a zone. ``write_labels`` adds its label."""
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
        places = [(x, y - gap - height), (x + w - width, y - gap - height), (x, y + h + gap)]
        self._waiting.append((text, places, WHITE if alert else INK, color))

    def write_labels(self) -> None:
        """Write the labels of the lines and zones. Call this when all of them are drawn.

        A label goes where the fewest lines run through it, which is usually none.
        """
        for text, places, color, background in self._waiting:
            w, h = self.label_size(text, size=17)
            places = sorted(places, key=lambda place: self._lines_at(place, w, h))
            self.label(text, places, color, background, size=17)
        self._waiting.clear()

    def _lines_at(self, place: Point, width: int, height: int) -> int:
        """How many counting lines run through a label at this place."""
        x, y, *_ = self._move_inside(place, width, height)
        around = (x - 2, y - 2, width + 4, height + 4)
        return sum(cv2.clipLine(around, *line)[0] for line in self._lines)

    def things(self, boxes: Iterable[Sequence[float]]) -> None:
        """Mark things that lie on the road, with some space around them so that they are seen."""
        space = self._px(5)
        for x1, y1, x2, y2 in boxes:
            corners = (round(x1) - space, round(y1) - space), (round(x2) + space, round(y2) + space)
            cv2.rectangle(self.frame, *corners, RED, self._px(2.5))

    def shapes(self, detections: Sequence[Detection], opacity: float = 0.35) -> None:
        """Tint the exact shape of every detection that has one (--segmentation)."""
        for det in detections:
            if det.mask is None:
                continue
            mask = det.mask
            if mask.shape != (self.height, self.width):
                mask = cv2.resize(mask, (self.width, self.height))
            inside = mask > 0.5
            tinted = self.frame[inside] * (1 - opacity) + np.array(WHITE) * opacity
            self.frame[inside] = tinted.astype(np.uint8)


def inward_angle(p1: Point, p2: Point) -> int:
    """The direction of "in" as an angle: 0 is up in the picture, 90 to the right.

    "In" is to the right, seen from p1 toward p2.
    """
    (x1, y1), (x2, y2) = p1, p2
    return round(math.degrees(math.atan2(y1 - y2, x1 - x2)))


def _touch(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@lru_cache(maxsize=2048)
def _draw_plate(parts: tuple, height: int, color: tuple, background: tuple) -> np.ndarray:
    """Draw text and arrows on a solid background."""
    big = 4  # draw it 4 times as large and shrink it, for smooth edges and even letter spacing
    size = height * big
    font = ImageFont.truetype(str(FONT_FILE), size)
    font.set_variation_by_axes([650])
    ascent, descent = font.getmetrics()
    pad, space, arrow = round(size * 0.4), round(size * 0.35), round(size * 0.75)

    widths = [int(font.getlength(p)) if isinstance(p, str) else arrow for p in parts]
    # After an arrow comes a narrow space, after a text a wide one.
    spaces = [2 * space if isinstance(p, str) else space for p in parts[:-1]]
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
