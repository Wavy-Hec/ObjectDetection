"""docs/one-vehicle.md follows one car through the code. This checks its table and line numbers."""

import re
from pathlib import Path

import numpy as np

from flowcount import Pipeline, Tracker, sample
from flowcount.analytics import AnalyticsManager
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


def test_line_numbers():
    links = re.findall(r"\[`(\w+)`\]\(\.\./([\w/]+\.py)#L(\d+)\)", TEXT)
    assert links
    for name, file, number in links:
        code = (PAGE.parent.parent / file).read_text(encoding="utf-8").splitlines()
        starts = re.compile(rf"\s*(def|class) {name}\b")
        places = [n for n, line in enumerate(code, 1) if starts.match(line)]
        assert int(number) in places, f"{name} is in {file}, line {places}"
