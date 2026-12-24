"""Where the counting lines and zones are, kept in a small YAML file.

Draw them in the dashboard, or write the file by hand::

    frame: [1280, 720]        # size of the picture the points were placed on
    lines:
      - name: northbound
        points: [[640, 0], [640, 720]]
        expect: in            # optional: alert on anything going the other way
    zones:
      - name: bus stop
        points: [[100, 100], [300, 100], [300, 300], [100, 300]]
        dwell: 60             # optional: alert on whatever stays this many seconds
        stalled: 10           # optional: on a vehicle that stands still this many seconds
        intrusion: 1.5        # optional: on a person who is inside this many seconds

Points are pixels, counted from the top-left corner. If the video has another
size than ``frame``, they are scaled to fit.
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
from .analytics.zones import Zone

# What a zone can report, each after a number of seconds.
ZONE_ALERTS = ("dwell", "stalled", "intrusion")


@dataclass(frozen=True)
class LineSpec:
    name: str
    points: tuple[Point, Point]
    expect: str | None = None  # "in", "out" or None


@dataclass(frozen=True)
class ZoneSpec:
    name: str
    points: tuple[Point, ...]
    dwell: float | None = None  # seconds, as for the next two
    stalled: float | None = None
    intrusion: float | None = None


@dataclass
class Layout:
    frame: tuple[int, int]  # width, height
    lines: list[LineSpec] = field(default_factory=list)
    zones: list[ZoneSpec] = field(default_factory=list)

    @classmethod
    def across_the_middle(cls, width: int, height: int) -> Layout:
        """What is used when nobody drew anything: one line, right across the picture."""
        return cls((width, height), [LineSpec("middle", ((0, height // 2), (width, height // 2)))])

    @classmethod
    def from_dict(cls, data: Any) -> Layout:
        """Check and read a layout. Raises ValueError saying exactly what is wrong."""
        if not isinstance(data, dict):
            raise ValueError("a layout needs a frame size, and lines or zones")
        frame = data.get("frame")
        if frame is None or not _is_point(frame) or min(frame) < 1:
            raise ValueError("frame should be the picture's size, like [1280, 720]")
        layout = cls((int(frame[0]), int(frame[1])))

        for name, item, points in _items(data, "line"):
            if len(points) != 2:
                raise ValueError(f"{name} needs exactly 2 points, got {len(points)}")
            if points[0] == points[1]:
                raise ValueError(f"{name} needs two different points")
            expect = item.get("expect")
            if expect not in (None, "in", "out"):
                raise ValueError(f"{name}: expect should be 'in' or 'out', got {expect!r}")
            layout.lines.append(LineSpec(name, points, expect))

        for name, item, points in _items(data, "zone"):
            if len(points) < 3:
                raise ValueError(f"{name} needs at least 3 points, got {len(points)}")
            alerts = {alert: item.get(alert) for alert in ZONE_ALERTS}
            for alert, seconds in alerts.items():
                if seconds is not None and not (_is_number(seconds) and seconds > 0):
                    raise ValueError(
                        f"{name}: {alert} should be a number of seconds, got {seconds!r}"
                    )
            layout.zones.append(ZoneSpec(name, points, **alerts))

        width, height = layout.frame
        specs: list[LineSpec | ZoneSpec] = [*layout.lines, *layout.zones]
        for spec in specs:
            xs, ys = zip(*spec.points, strict=True)
            if max(xs) < 0 or min(xs) > width or max(ys) < 0 or min(ys) > height:
                raise ValueError(f"{spec.name} is outside the {width}x{height} frame")
        return layout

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
            "zones": [plain(zone, *ZONE_ALERTS) for zone in self.zones],
        }

    @classmethod
    def load(cls, path: str | Path) -> Layout:
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict) and (unknown := data.keys() - {"frame", "lines", "zones"}):
                raise ValueError(f"no setting {unknown.pop()!r}; there are frame, lines and zones")
            return cls.from_dict(data)
        except FileNotFoundError:
            raise ValueError(f"no such layout file: {path}") from None
        except (ValueError, yaml.YAMLError) as problem:
            raise ValueError(f"{path}: {problem}") from problem

    def save(self, path: str | Path) -> None:
        text = yaml.safe_dump(
            self.to_dict(), sort_keys=False, default_flow_style=None, allow_unicode=True
        )
        header = "# Counting lines and zones, in pixels of a picture this size.\n"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Write a new file and swap it in, so a crash can't leave half a layout.
        draft = Path(f"{path}.tmp")
        draft.write_text(header + text, encoding="utf-8")
        draft.replace(path)

    def scaled_to(self, width: int, height: int) -> Layout:
        """The same layout for a picture of another size."""
        fx, fy = width / self.frame[0], height / self.frame[1]

        def move(points):
            return tuple((x * fx, y * fy) for x, y in points)

        return Layout(
            (width, height),
            [replace(line, points=move(line.points)) for line in self.lines],
            [replace(zone, points=move(zone.points)) for zone in self.zones],
        )

    def analyzers(
        self, grace_frames: int = 30, previous: Sequence[Analyzer] = ()
    ) -> list[Analyzer]:
        """The counters that do the work, one for each zone and each line.

        Pass the ``previous`` ones when editing a running layout. Whatever hasn't
        moved carries on counting.
        """
        old_zones = {a.polygon: a for a in previous if isinstance(a, Zone)}
        old_lines = {(a.p1, a.p2): a for a in previous if isinstance(a, LineCrossingCounter)}
        analyzers: list[Analyzer] = []
        for area in self.zones:
            zone = old_zones.pop(area.points, None) or Zone(area.points)
            zone.name, zone.grace_frames = area.name, grace_frames
            zone.dwell_alert_s = area.dwell
            zone.stalled_alert_s, zone.intrusion_alert_s = area.stalled, area.intrusion
            analyzers.append(zone)
        for spec in self.lines:
            line = old_lines.pop(spec.points, None) or LineCrossingCounter(*spec.points)
            line.name, line.expected_direction = spec.name, spec.expect
            line.forget_after = max(line.FORGET_AFTER_FRAMES, grace_frames + 1)
            analyzers.append(line)
        return analyzers


def _is_number(value: Any) -> bool:
    # The limits also keep out nan, inf and points too far away to draw.
    return isinstance(value, int | float) and not isinstance(value, bool) and -1e6 < value < 1e6


def _is_point(value: Any) -> bool:
    return isinstance(value, list | tuple) and len(value) == 2 and all(map(_is_number, value))


def _items(data: dict, kind: str):
    """Yield (name, item, points) for every line or zone, checking the common parts."""
    items = data.get(f"{kind}s") or []
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{kind}s should be a list of {kind}s, each with points")
    given = {str(item.get("name")) for item in items}
    free = (f"{kind}{i}" for i in itertools.count(1) if f"{kind}{i}" not in given)
    names: set[str] = set()
    for item in items:
        name = " ".join(str(item.get("name") or next(free)).split())  # on one line
        if len(name) > 100:
            raise ValueError(f"{name[:20]}...: a name can have at most 100 characters")
        extras = ("expect",) if kind == "line" else ZONE_ALERTS
        if unknown := item.keys() - {"name", "points", *extras}:
            raise ValueError(f"{name}: a {kind} has no setting {sorted(map(str, unknown))[0]!r}")
        if name in names:
            raise ValueError(f"two {kind}s are called {name!r}")
        names.add(name)
        points = item.get("points")
        if not isinstance(points, list | tuple) or not all(map(_is_point, points)):
            raise ValueError(f"{name}: a point is two numbers, like [640, 360]")
        yield name, item, tuple((p[0], p[1]) for p in points)
