"""All steps for one frame, with a fake detector."""

import numpy as np
import pytest

from flowcount.analytics import AnalyticsManager, Analyzer, Event
from flowcount.detector import Detection
from flowcount.pipeline import Pipeline
from flowcount.tracker import Tracker
from flowcount.visualization import RED, YELLOW, Canvas

FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


class Events(Analyzer):
    """Returns events of the given kinds for vehicle 1, in every frame or only in the first."""

    def __init__(self, kinds, only_first=False):
        self.kinds = kinds
        self.only_first = only_first

    def update(self, ctx):
        if self.only_first and ctx.frame_index > 1:
            return []
        return [Event(kind, 1, "car", ctx.frame_index, ctx.timestamp) for kind in self.kinds]


class OneCar:
    """Finds the same car on every call, except the calls listed in ``miss``."""

    def __init__(self, miss=()):
        self.miss = miss
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [] if self.calls in self.miss else [Detection([10, 10, 50, 50], "car", 0.9)]


@pytest.fixture
def pipeline():
    return Pipeline(OneCar(), Tracker(min_hits=1))


def test_result(pipeline):
    pipeline.process_frame(FRAME)
    result = pipeline.process_frame(FRAME)
    assert result.frame_index == 2
    assert [t.class_label for t in result.tracks] == ["car"]
    assert [d.confidence for d in result.detections] == [0.9]
    assert result.fps > 0


def test_drawing_uses_a_copy(pipeline):
    result = pipeline.process_frame(FRAME)
    assert result.frame.any() and not FRAME.any()


def test_without_drawing(pipeline):
    assert pipeline.process_frame(FRAME, annotate=False).frame is FRAME


def test_detect_every():
    detector = OneCar()
    pipeline = Pipeline(detector, Tracker(min_hits=1), detect_every=3)
    results = [pipeline.process_frame(FRAME) for _ in range(6)]
    assert [r.detection_ran for r in results] == [True, False, False] * 2
    assert detector.calls == 2
    assert all(r.tracks for r in results)


def test_missed_detection_with_detect_every():
    """The vehicle is then not detected for five frames in a row."""
    pipeline = Pipeline(OneCar(miss=[3]), Tracker(min_hits=1), detect_every=3)
    assert [len(pipeline.process_frame(FRAME).tracks) for _ in range(10)] == [1] * 10


def test_analyzer_gets_the_original_frame_and_draws_on_the_copy(pipeline):
    class Dot(Events):
        def update(self, ctx):
            assert ctx.frame is FRAME
            return super().update(ctx)

        def draw(self, canvas):
            canvas.frame[90, 90] = (1, 2, 3)

    pipeline.analytics_manager = AnalyticsManager([Dot(["line_cross"])])
    result = pipeline.process_frame(FRAME, timestamp=7.5)
    assert [(e.kind, e.timestamp) for e in result.events] == [("line_cross", 7.5)]
    assert result.frame[90, 90].tolist() == [1, 2, 3]


def test_fps(monkeypatch, pipeline):
    clock = iter([100.0, 100.05, 100.10, 100.15])
    monkeypatch.setattr("flowcount.pipeline.time.perf_counter", lambda: next(clock))
    assert [round(pipeline.process_frame(FRAME).fps) for _ in range(4)] == [0, 20, 20, 20]


@pytest.mark.parametrize(
    ("kinds", "color"), [(["line_cross"], YELLOW), (["line_cross", "wrong_way"], RED)]
)
def test_colors_of_counted_vehicles(pipeline, kinds, color):
    pipeline.analytics_manager = AnalyticsManager([Events(kinds)])
    picture = pipeline.process_frame(np.zeros((360, 640, 3), dtype=np.uint8)).frame.astype(int)
    assert (np.abs(picture - color).max(axis=2) < 12).any()


@pytest.mark.parametrize(
    ("kinds", "at_first", "later"),
    [(["line_cross"], "counted", None), (["line_cross", "wrong_way"], "wrong_way", "wrong_way")],
)
def test_how_long_a_vehicle_is_colored(pipeline, kinds, at_first, later):
    pipeline.analytics_manager = AnalyticsManager([Events(kinds, only_first=True)])
    tracks = pipeline.process_frame(FRAME).tracks
    assert pipeline._marks(tracks).get(1) == at_first
    for _ in range(Pipeline.COUNTED_FLASH_FRAMES):
        tracks = pipeline.process_frame(FRAME).tracks
    assert pipeline._marks(tracks).get(1) == later


def test_drawing_order(pipeline, monkeypatch):
    """The counts are drawn after the boxes, so that a box can't hide them."""
    drawn = []
    for step in ("shapes", "boxes", "names"):
        monkeypatch.setattr(Canvas, step, lambda *_, step=step: drawn.append(step))
    monkeypatch.setattr(AnalyticsManager, "draw", lambda *_: drawn.append("counts"))
    pipeline.process_frame(FRAME)
    assert drawn == ["shapes", "boxes", "counts", "names"]
