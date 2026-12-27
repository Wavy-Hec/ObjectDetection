"""Where the counting lines and zones are, kept in a small YAML file.

Draw them in the dashboard, or write the file by hand::

    frame: [1280, 720]        # size of the video the points were placed on
    lines:
      - name: northbound
        points: [[640, 0], [640, 720]]
        expect: in            # optional: alert on anything going the other way
    zones:
      - name: bus stop
        points: [[100, 100], [300, 100], [300, 300], [100, 300]]
        dwell: 60             # optional: alert on anything that stays this many seconds
        stalled: 10           # optional: on a vehicle that stands still this many seconds
        intrusion: 1.5        # optional: on a person who is inside this many seconds
        debris: 30            # optional: on a thing that lies there this many seconds
        length: 20            # optional: its real length in meters, to measure speeds

Points are in pixels from the top-left corner. If the video has another size than
``frame``, they are scaled to fit.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from .analytics.base import Analyzer, Point
from .analytics.line_counter import LineCrossingCounter
from .analytics.speed import is_four_sided
from .analytics.zones import Zone

# What a zone can report, each after a number of seconds.
ZONE_ALERTS = ("dwell", "stalled", "intrusion", "debris")
ZONE_SETTINGS = (*ZONE_ALERTS, "length")

# Characters in the name of a line or zone.
MAX_NAME_LENGTH = 100

# Coordinates, seconds and meters have to be smaller than this, because OpenCV can't draw points
# that are too far away.
LARGEST_NUMBER = 1_000_000


@dataclass(frozen=True)
class LineSpec:
    name: str
    points: tuple[Point, Point]
    expect: str | None = None  # "in", "out" or None


@dataclass(frozen=True)
class ZoneSpec:
    name: str
    points: tuple[Point, ...]
    dwell: float | None = None  # seconds, like the next three
    stalled: float | None = None
    intrusion: float | None = None
    debris: float | None = None
    length: float | None = None  # meters


@dataclass
class Layout:
    frame: tuple[int, int]  # width, height
    lines: list[LineSpec] = field(default_factory=list)
    zones: list[ZoneSpec] = field(default_factory=list)

    @classmethod
    def across_the_middle(cls, width: int, height: int) -> Layout:
        """The default: one level line across the middle of the frame."""
        return cls((width, height), [LineSpec("middle", ((0, height // 2), (width, height // 2)))])

    @classmethod
    def from_dict(cls, data: Any) -> Layout:
        """Read a layout. If something is wrong with it, a ValueError says what."""
        if not isinstance(data, dict):
            raise ValueError("a layout needs a frame size, and lines or zones")
        frame = data.get("frame")
        if frame is None or not _is_point(frame) or min(frame) < 1:
            raise ValueError("frame should be the video's size, like [1280, 720]")
        size = (int(frame[0]), int(frame[1]))
        lines = [_read_line(*item) for item in _items(data, "line")]
        zones = [_read_zone(*item) for item in _items(data, "zone")]
        specs: list[LineSpec | ZoneSpec] = [*lines, *zones]
        for spec in specs:
            _check_inside(spec, size)
        return cls(size, lines, zones)

    def to_dict(self) -> dict[str, Any]:
        """Plain lists and numbers, ready for YAML or JSON."""

        def plain(spec: LineSpec | ZoneSpec, *extras: str) -> dict[str, Any]:
            item: dict[str, Any] = {"name": spec.name, "points": [list(p) for p in spec.points]}
            for extra in extras:
                if getattr(spec, extra) is not None:
                    item[extra] = getattr(spec, extra)
            return item

        return {
            "frame": list(self.frame),
            "lines": [plain(line, "expect") for line in self.lines],
            "zones": [plain(zone, *ZONE_SETTINGS) for zone in self.zones],
        }

    @classmethod
    def load(cls, path: str | Path) -> Layout:
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict) and (unknown := data.keys() - {"frame", "lines", "zones"}):
                name = min(unknown, key=str)
                raise ValueError(f"no setting {name!r}; there are frame, lines and zones")
            return cls.from_dict(data)
        except FileNotFoundError:
            raise ValueError(f"no such layout file: {path}") from None
        except (ValueError, yaml.YAMLError) as problem:
            raise ValueError(f"{path}: {problem}") from problem

    def save(self, path: str | Path) -> None:
        text = yaml.safe_dump(
            self.to_dict(), sort_keys=False, default_flow_style=None, allow_unicode=True
        )
        header = "# Counting lines and zones, in pixels of a video with this frame size.\n"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Write a new file and then swap it in, so that a crash can't leave half a layout.
        draft = Path(f"{path}.tmp")
        draft.write_text(header + text, encoding="utf-8")
        draft.replace(path)

    def scaled_to(self, width: int, height: int) -> Layout:
        """The same layout for a video of another size."""
        scale_x, scale_y = width / self.frame[0], height / self.frame[1]

        def scale(points):
            return tuple((x * scale_x, y * scale_y) for x, y in points)

        return Layout(
            (width, height),
            [replace(line, points=scale(line.points)) for line in self.lines],
            [replace(zone, points=scale(zone.points)) for zone in self.zones],
        )

    def analyzers(
        self, grace_frames: int = 30, previous: Sequence[Analyzer] = ()
    ) -> list[Analyzer]:
        """A Zone for each zone and a LineCrossingCounter for each line.

        If a layout is changed while it is running, pass the ``previous`` analyzers. Lines
        and zones that haven't moved keep their counts, unless a zone has a new length.
        """
        old_zones = {(a.polygon, a.length): a for a in previous if isinstance(a, Zone)}
        old_lines = {(a.p1, a.p2): a for a in previous if isinstance(a, LineCrossingCounter)}
        analyzers: list[Analyzer] = []
        for zone_spec in self.zones:
            corners, length = zone_spec.points, zone_spec.length
            zone = old_zones.pop((corners, length), None) or Zone(corners, length=length)
            zone.name = zone_spec.name
            zone.grace_frames = grace_frames
            zone.dwell_alert_s = zone_spec.dwell
            zone.stalled_alert_s = zone_spec.stalled
            zone.intrusion_alert_s = zone_spec.intrusion
            zone.debris_alert_s = zone_spec.debris
            analyzers.append(zone)
        for spec in self.lines:
            line = old_lines.pop(spec.points, None) or LineCrossingCounter(*spec.points)
            line.name = spec.name
            line.expected_direction = spec.expect
            line.forget_after = max(line.FORGET_AFTER_FRAMES, grace_frames + 1)
            analyzers.append(line)
        return analyzers


def _items(data: dict, kind: str):
    """Yield (name, item, points) for every line or zone, after the checks both need."""
    items = data.get(f"{kind}s") or []
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{kind}s should be a list of {kind}s, each with points")
    settings = ("expect",) if kind == "line" else ZONE_SETTINGS
    given = [" ".join(str(item.get("name") or "").split()) for item in items]  # on one line
    free = (f"{kind}{i}" for i in itertools.count(1) if f"{kind}{i}" not in given)
    names: set[str] = set()
    for item, name in zip(items, given, strict=True):
        name = name or next(free)
        if len(name) > MAX_NAME_LENGTH:
            raise ValueError(
                f"{name[:20]}...: a name can have at most {MAX_NAME_LENGTH} characters"
            )
        if unknown := item.keys() - {"name", "points", *settings}:
            raise ValueError(f"{name}: a {kind} has no setting {min(unknown, key=str)!r}")
        if name in names:
            raise ValueError(f"two {kind}s are called {name!r}")
        names.add(name)
        points = item.get("points")
        if not isinstance(points, list | tuple) or not all(map(_is_point, points)):
            raise ValueError(f"{name}: a point is two numbers, like [640, 360]")
        yield name, item, tuple((x, y) for x, y in points)


def _read_line(name: str, item: dict, points: tuple) -> LineSpec:
    if len(points) != 2:
        raise ValueError(f"{name} needs exactly 2 points, got {len(points)}")
    if points[0] == points[1]:
        raise ValueError(f"{name} needs two different points")
    expect = item.get("expect")
    if expect not in (None, "in", "out"):
        raise ValueError(f"{name}: expect should be 'in' or 'out', got {expect!r}")
    return LineSpec(name, points, expect)


def _read_zone(name: str, item: dict, points: tuple) -> ZoneSpec:
    if len(points) < 3:
        raise ValueError(f"{name} needs at least 3 points, got {len(points)}")
    settings = {setting: item.get(setting) for setting in ZONE_SETTINGS}
    for setting, value in settings.items():
        if value is not None and not (_is_number(value) and value > 0):
            unit = "meters" if setting == "length" else "seconds"
            raise ValueError(
                f"{name}: {setting} should be a number of {unit}, more than 0 and less than "
                f"{LARGEST_NUMBER:,}, got {value!r}"
            )
    if settings["length"] and not is_four_sided(points):
        raise ValueError(
            f"{name} needs four corners, one after the other and without a dent, to measure speeds"
        )
    return ZoneSpec(name, points, **settings)


def _check_inside(spec: LineSpec | ZoneSpec, size: tuple[int, int]) -> None:
    """Raise ValueError if a line or zone lies completely outside the frame."""
    width, height = size
    xs, ys = zip(*spec.points, strict=True)
    if max(xs) < 0 or min(xs) > width or max(ys) < 0 or min(ys) > height:
        raise ValueError(f"{spec.name} is outside the {width}x{height} frame")


def _is_point(value: Any) -> bool:
    return isinstance(value, list | tuple) and len(value) == 2 and all(map(_is_number, value))


def _is_number(value: Any) -> bool:
    """True for a real number below LARGEST_NUMBER, so not for nan and inf."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    return is_number and -LARGEST_NUMBER < value < LARGEST_NUMBER
