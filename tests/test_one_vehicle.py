"""docs/one-vehicle.md follows two cars through the code. This checks its numbers and links."""

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from flowcount import Pipeline, Tracker, Zone, sample
from flowcount.analytics import AnalyticsManager
from flowcount.analytics.speed import Speedometer
from flowcount.boxes import iou
from flowcount.layout import Layout
from flowcount.tracker import _Followed

PAGE = Path(__file__).resolve().parent.parent / "docs" / "one-vehicle.md"
TEXT = PAGE.read_text(encoding="utf-8")
CAR, LAST_FRAME = 30, 146


def table(monkeypatch):
    """What the table on the page should say: one row for each frame."""
    seen = {}
    update = _Followed.update

    def watched(self, det):
        if self.id == CAR:
            overlap = iou(self.motion.bbox, det.bbox)
            seen["row"] = f"{det.class_label} {det.confidence:.2f} | {overlap:.2f}"
        update(self, det)

    monkeypatch.setattr(_Followed, "update", watched)
    analyzers = Layout.load(sample.LAYOUT).analyzers()
    line = next(a for a in analyzers if getattr(a, "name", "") == "westbound")
    tracker, rows, black = Tracker(), {}, np.zeros((720, 1280, 3), np.uint8)
    pipeline = Pipeline(
        sample.RecordedBoxes(), tracker, analytics_manager=AnalyticsManager(analyzers)
    )
    for frame in range(1, LAST_FRAME + 1):
        seen["row"] = "nothing | "
        result = pipeline.process_frame(black, annotate=False, timestamp=0)
        car = next((t for t in tracker.followed if t.id == CAR), None)
        if car is None:
            continue
        if car.age == 0:
            seen["row"] = f"{car.label} {car.confidence:.2f} | "
        past = line.signed_distance(car.as_track().get_center())
        rows[frame] = f"| {frame} | {seen['row']} | {past:.1f} |"
    assert [event.summary() for event in result.events] == ["car 30 crossed westbound (in)"]
    return rows


def test_the_table(monkeypatch):
    rows = table(monkeypatch)
    on_the_page = re.findall(r"^(\| (\d+) \|[^|]*\|[^|]*\|[^|]*\|)", TEXT, flags=re.M)
    assert on_the_page
    assert [text for text, _ in on_the_page] == [rows[int(frame)] for _, frame in on_the_page]


def speed_of(places):
    """The median over all pairs of places, for a zone of 58.5 m."""
    pairs = [
        3.6 * 58.5 * (a - b) / (later - now)
        for i, (now, a) in enumerate(places)
        for later, b in places[i + 1 :]
    ]
    return np.median(pairs), pairs


def test_its_speed(monkeypatch):
    """Car 8 in the zone from the README."""
    boxes, moved = [], []
    shows_the_place, speed = Zone._shows_the_place, Speedometer.speed

    def noted(self, track, visit, ctx):
        is_shown = shows_the_place(self, track, visit, ctx)
        if track.id == 8 and is_shown:
            boxes.append((ctx.timestamp, track.bbox))
        return is_shown

    def measured(self, places):
        moved.append(None)
        result = speed(self, places)
        moved[-1] = (*self._moved, result)
        return result

    monkeypatch.setattr(Zone, "_shows_the_place", noted)
    monkeypatch.setattr(Speedometer, "speed", measured)
    zone = Zone([(401, 474), (735, 465), (837, 324), (585, 333)], "zone1", length=58.5)
    pipeline = Pipeline(
        sample.RecordedBoxes(), Tracker(), analytics_manager=AnalyticsManager([zone])
    )
    left, black = [], np.zeros((720, 1280, 3), np.uint8)
    while not left or left[-1].track_id != 8:
        time = pipeline.frame_index / sample_fps()
        events = pipeline.process_frame(black, annotate=False, timestamp=time).events
        left += [event for event in events if event.kind == "zone_exit"]

    def place(x, y):
        first, second, scale = zone._speedometer._to_square @ (x, y, 1)
        return second / scale

    times = [time for time, _ in boxes]
    points = [((x1 + x2) / 2, y2) for _, (x1, _, x2, y2) in boxes]
    along = [place(*point) for point in points]
    median, pairs = speed_of(list(zip(times, along, strict=True)))
    _, (x1, y1, x2, y2) = boxes[-1]
    hidden = 3.6 * 58.5 * (along[0] - place((x1 + x2) / 2, (y1 + y2) / 2)) / (times[-1] - times[0])
    middle, _ = speed_of(
        [(t, place((x1 + x2) / 2, (y1 + y2) / 2)) for t, (x1, y1, x2, y2) in boxes]
    )
    first = zone._speedometer._to_square @ (*points[0], 1)
    far, near = (
        np.hypot(*np.diff(points[:2], axis=0)[0]),
        np.hypot(*np.diff(points[-2:], axis=0)[0]),
    )
    across, length, kmh = moved[-1]

    text = " ".join(TEXT.split())
    for number in zone._speedometer._to_square.flat:
        assert f" {number:.5f} " in text
    for i in (0, 1, 14, 15, 27, 28):
        x, y = points[i]
        row = f"| {times[i]:.3f} s | {x:.1f}, {y:.1f} | {abs(along[i]):.3f} |"
        assert f"{row} {abs(58.5 * along[i]):.1f} |" in text
    for expected in (
        f"result would be {middle:.0f} km/h",
        "that gives {:.2f}, {:.2f} and {:.2f}".format(*first),
        f"{first[0] / first[2]:.3f} across the zone and {along[0]:.3f} along it",
        f"the car moves {far:.1f} pixels between two frames, and close to the camera {near:.1f}",
        f"both are {along[0] - along[1]:.3f} of the zone",
        f"of the zone, or {58.5 * (along[27] - along[28]):.1f} m",
        f"gets {len(boxes)} such places",
        "Cars {}, {}, {} and {} have left".format(*(event.track_id for event in left)),
        f"moved {length:.2f} times its length and {across:.2f} times its width",
        f"Car 8 was seen on {100 * (along[0] - along[-1]):.0f}%",
        f"in {times[-1] - times[0]:.2f} seconds, or {pairs[len(boxes) - 2]:.1f} km/h",
        f"it would be {hidden:.0f} km/h",
        f"all {len(pairs)} pairs of the {len(boxes)} places",
        f"That is {kmh:.1f} km/h",
        f"between {min(pairs):.0f} and {max(pairs):.0f} km/h",
        "between {:.1f} and {:.1f}.".format(*np.percentile(pairs, (25, 75))),
        f"`{left[-1].summary()}`",
    ):
        assert expected in text
    assert kmh == pytest.approx(median)


def sample_fps():
    video = cv2.VideoCapture(str(sample.VIDEO))
    return video.get(cv2.CAP_PROP_FPS)


def test_line_numbers():
    links = re.findall(r"\[`(\w+)`\]\(\.\./([\w/]+\.py)#L(\d+)\)", TEXT)
    assert links
    for name, file, number in links:
        code = (PAGE.parent.parent / file).read_text(encoding="utf-8").splitlines()
        starts = re.compile(rf"\s*(def|class) {name}\b")
        places = [n for n, line in enumerate(code, 1) if starts.match(line)]
        assert int(number) in places, f"{name} is in {file}, line {places}"
