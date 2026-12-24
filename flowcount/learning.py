"""Proposes counting lines: one across each direction of traffic.

This remembers the path of every vehicle, and tries a line across the road at many places on
these paths. Each vehicle that crosses the line in the main direction counts +1, every other
crossing -1, and the line with the highest sum wins. The second line is found in the same way,
for traffic in the other direction.

So there is no rule for what a good place looks like. Where YOLO finds vehicles late or loses
them, fewer paths cross. Where a line reaches into the other side of the road, some vehicles
cross it the wrong way.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from .analytics.base import Analyzer, Event, FrameContext, box_size
from .files import save_picture
from .layout import Layout, LineSpec
from .visualization import Canvas, inward_angle

# A path gets a new point when the vehicle has moved by this much of its box's shorter side.
# The box of a parked vehicle jitters by less.
PATH_STEP = 0.5

# A line is tried at this many places, or up to twice as many.
PLACES_TRIED = 200

# A line ends where the next path is farther away than this many times the shorter side of a
# vehicle's box, and goes on for REACH_BEYOND times that side behind the last path.
WIDEST_GAP = 2.5
REACH_BEYOND = 1.0

# There is no line for fewer vehicles than this.
FEWEST_VEHICLES = 5

# After this many vehicles, no new ones are added.
MOST_VEHICLES = 2000


@dataclass
class _Steps:
    """The steps of all paths, one row for each. A step goes from one point to the next."""

    vehicle: np.ndarray  # number of the path
    start: np.ndarray  # x, y
    end: np.ndarray  # x, y
    size: np.ndarray  # shorter side of the vehicle's box
    depth: np.ndarray  # how many steps away the nearer end of the path is

    @classmethod
    def of(cls, paths: Iterable[Sequence[tuple[float, float, float]]]) -> _Steps:
        rows = [
            (vehicle, *a[:2], *b[:2], b[2], min(i, len(path) - 2 - i))
            for vehicle, path in enumerate(paths)
            for i, (a, b) in enumerate(pairwise(path))
        ]
        table = np.array(rows, dtype=float).reshape(-1, 7)
        return cls(table[:, 0], table[:, 1:3], table[:, 3:5], table[:, 5], table[:, 6])

    def __len__(self) -> int:
        return len(self.vehicle)

    def __getitem__(self, rows: np.ndarray | slice) -> _Steps:
        return _Steps(
            self.vehicle[rows], self.start[rows], self.end[rows], self.size[rows], self.depth[rows]
        )


@dataclass
class ProposedLine:
    p1: np.ndarray
    p2: np.ndarray
    travel: np.ndarray  # the direction in which most vehicles cross it
    vehicles: np.ndarray  # numbers of the paths that cross it in this direction
    others: int  # all other crossings
    depth: float  # mean depth of the steps that cross it

    @property
    def score(self) -> int:
        return len(self.vehicles) - self.others


class LayoutLearner(Analyzer):
    """Watches the traffic, and saves a layout with the proposed lines at the end."""

    def __init__(self) -> None:
        self.paths: dict[int, list[tuple[float, float, float]]] = {}  # track id -> x, y, size
        self._frame: np.ndarray | None = None

    def update(self, ctx: FrameContext) -> list[Event]:
        if ctx.frame is not None:
            self._frame = ctx.frame
        for track in ctx.tracks:
            if track.time_since_update or track.class_label == "person":
                continue
            (x, y), size = track.get_center(), box_size(track)
            if track.id not in self.paths:
                if len(self.paths) >= MOST_VEHICLES:
                    continue
                first_x, first_y = track.history[0] if track.history else (x, y)
                self.paths[track.id] = [(first_x, first_y, size)]
            path = self.paths[track.id]
            if np.hypot(x - path[-1][0], y - path[-1][1]) >= PATH_STEP * size:
                path.append((x, y, size))
        return []

    def propose(self) -> list[ProposedLine]:
        """The best line, and the best one for traffic in the other direction."""
        steps = _Steps.of(self.paths.values())
        lines: list[ProposedLine] = []
        for _ in range(2):
            tried = []
            for i in range(0, len(steps), max(1, len(steps) // PLACES_TRIED)):
                place, travel = steps.start[i], steps.end[i] - steps.start[i]
                line = _best_line(steps, place, travel, lines)
                if line:  # and again, at right angles to the mean direction of all that cross
                    line = _best_line(steps, (line.p1 + line.p2) / 2, line.travel, lines)
                if line and all(line.travel @ other.travel < 0 for other in lines):
                    tried.append(line)
            best = max(tried, key=lambda line: (line.score, line.depth), default=None)
            if best is None or best.score < FEWEST_VEHICLES:
                break
            lines.append(best)
        return lines

    def save(self, file: str | Path) -> list[Path]:
        """Write the layout and a picture of it. Returns both names, or nothing without a line."""
        lines = self.propose()
        if not lines or self._frame is None:
            return []
        canvas = Canvas(self._frame.copy())
        canvas.paths([np.array(path)[:, :2] for path in self.paths.values()])
        layout = Layout((canvas.width, canvas.height))
        for line in lines:
            ends = (line.p1.round().astype(int).tolist(), line.p2.round().astype(int).tolist())
            # Cut off what is outside the picture, so that both ends can be dragged.
            _, a, b = cv2.clipLine((0, 0, canvas.width, canvas.height), *ends)
            p1, p2 = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
            name = ("up", "right", "down", "left")[round(inward_angle(p1, p2) / 90) % 4]
            layout.lines.append(LineSpec(name, (p1, p2)))
            canvas.count_line(p1, p2, name, len(line.vehicles), line.others)
        layout.save(file)
        save_picture(picture_of(file), canvas.frame)
        return [Path(file), picture_of(file)]


def picture_of(layout_file: str | Path) -> Path:
    """road.yaml -> road.jpg"""
    return Path(layout_file).with_suffix(".jpg")


def _best_line(
    steps: _Steps, place: np.ndarray, travel: np.ndarray, lines: list[ProposedLine]
) -> ProposedLine | None:
    """The best part of the line through a place, at right angles to a direction of travel.

    Vehicles that cross one of the ``lines`` already count as others.
    """
    travel = travel / np.hypot(*travel)
    along = np.array([travel[1], -travel[0]])  # so that crossing it in this direction is "in"

    # Which steps cross the endless line through this place, and where on it?
    before, after = (steps.start - place) @ travel, (steps.end - place) @ travel
    crossing = (before > 0) != (after > 0)
    steps, before, after = steps[crossing], before[crossing], after[crossing]
    moved = steps.end - steps.start
    points = steps.start + moved * (before / (before - after))[:, None]
    where = (points - place) @ along

    order = np.argsort(where)
    steps, where, moved, after = steps[order], where[order], moved[order], after[order]
    has_line = np.isin(steps.vehicle, [v for line in lines for v in line.vehicles])
    counts = (after > 0) & ~has_line

    part = _best_part(where, steps.size, np.where(counts, 1, -1))
    if part is None:
        return None
    first, last = part
    mine = np.arange(first, last + 1)[counts[first : last + 1]]

    # Go on a little behind both ends, but at most to the middle between there and the next path.
    beyond = REACH_BEYOND * float(np.median(steps.size[mine]))
    left, right = where[first] - beyond, where[last] + beyond
    if first > 0:
        left = max(left, (where[first - 1] + where[first]) / 2)
    if last + 1 < len(where):
        right = min(right, (where[last] + where[last + 1]) / 2)
    return ProposedLine(
        p1=place + left * along,
        p2=place + right * along,
        travel=moved[mine].sum(axis=0),
        vehicles=steps.vehicle[mine],
        others=last + 1 - first - len(mine),
        depth=float(steps.depth[mine].mean()),
    )


def _best_part(where: np.ndarray, sizes: np.ndarray, worth: np.ndarray) -> tuple[int, int] | None:
    """The first and the last crossing of the part with the highest sum of ``worth``.

    This is the maximum subarray problem, except that a part also ends at a wide gap.
    """
    best, part = 0, None
    total, start = 0, 0
    for i in range(len(where)):
        gap = where[i] - where[i - 1] if i else 0.0
        if total <= 0 or gap > WIDEST_GAP * max(sizes[i - 1], sizes[i]):
            total, start = 0, i
        total += worth[i]
        if total > best:
            best, part = total, (start, i)
    return part
