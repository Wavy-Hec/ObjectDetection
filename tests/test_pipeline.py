"""One frame through every step, with a stand-in for YOLO."""

import numpy as np
import pytest

from flowcount.analytics import AnalyticsManager, Analyzer, Event
from flowcount.detector import Detection
from flowcount.pipeline import Pipeline
from flowcount.tracker import Tracker
from flowcount.visualization import RED, YELLOW, Canvas

FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


class OneCar:
    """Always sees the same car, except in the frames it is told to miss."""

    def __init__(self, miss=()):
        self.miss = miss
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [] if self.calls in self.miss else [Detection([10, 10, 50, 50], "car", 0.9)]


@pytest.fixture
def pipeline():
    return Pipeline(OneCar(), Tracker(min_hits=1))


def test_a_result_has_everything_about_the_frame(pipeline):
    pipeline.process_frame(FRAME)
    result = pipeline.process_frame(FRAME)
    assert result.frame_index == 2
    assert [t.class_label for t in result.tracks] == ["car"]
    assert [d.confidence for d in result.detections] == [0.9]
    assert result.fps > 0


def test_drawing_leaves_the_input_alone(pipeline):
    result = pipeline.process_frame(FRAME)
    assert result.frame.any() and not FRAME.any()


def test_without_drawing_the_frame_is_passed_on(pipeline):
    assert pipeline.process_frame(FRAME, annotate=False).frame is FRAME


def test_frames_can_be_skipped():
    detector = OneCar()
    pipeline = Pipeline(detector, Tracker(min_hits=1), detect_every=3)
    results = [pipeline.process_frame(FRAME) for _ in range(6)]
    assert [r.detection_ran for r in results] == [True, False, False] * 2
    assert detector.calls == 2
    assert all(r.tracks for r in results)  # it stays in view in between


def test_one_missed_detection_does_not_make_a_vehicle_blink():
    """With detect_every=3, one miss leaves it unseen for five frames."""
    pipeline = Pipeline(OneCar(miss=[3]), Tracker(min_hits=1), detect_every=3)
    assert [len(pipeline.process_frame(FRAME).tracks) for _ in range(10)] == [1] * 10


def test_counters_see_the_plain_frame_and_draw_on_the_copy():
    class Counter(Analyzer):
        def update(self, ctx):
            assert ctx.frame is FRAME
            return [Event("line_cross", ctx.tracks[0].id, "car", ctx.frame_index, ctx.timestamp)]

        def draw(self, canvas):
            canvas.frame[90, 90] = (1, 2, 3)

    pipeline = Pipeline(
        OneCar(), Tracker(min_hits=1), analytics_manager=AnalyticsManager([Counter()])
    )
    result = pipeline.process_frame(FRAME, timestamp=7.5)
    assert [(e.kind, e.timestamp) for e in result.events] == [("line_cross", 7.5)]
    assert result.frame[90, 90].tolist() == [1, 2, 3]


def test_fps_are_frames_per_second(monkeypatch, pipeline):
    clock = iter([100.0, 100.05, 100.10, 100.15])
    monkeypatch.setattr("flowcount.pipeline.time.perf_counter", lambda: next(clock))
    assert [round(pipeline.process_frame(FRAME).fps) for _ in range(4)] == [0, 20, 20, 20]


@pytest.mark.parametrize(
    ("kinds", "color"), [(["line_cross"], YELLOW), (["line_cross", "wrong_way"], RED)]
)
def test_counted_vehicles_turn_yellow_and_wrong_way_drivers_red(kinds, color):
    class Counter(Analyzer):
        def update(self, ctx):
            return [Event(kind, 1, "car", 1, 0.0) for kind in kinds]

    pipeline = Pipeline(
        OneCar(), Tracker(min_hits=1), analytics_manager=AnalyticsManager([Counter()])
    )
    picture = pipeline.process_frame(np.zeros((360, 640, 3), dtype=np.uint8)).frame.astype(int)
    assert (np.abs(picture - color).max(axis=2) < 12).any()


@pytest.mark.parametrize(
    ("kinds", "at_once", "later"),
    [(["line_cross"], "counted", None), (["line_cross", "wrong_way"], "wrong_way", "wrong_way")],
)
def test_yellow_lasts_a_moment_and_red_stays(pipeline, kinds, at_once, later):
    class Counter(Analyzer):
        def update(self, ctx):
            return [Event(kind, 1, "car", 1, 0.0) for kind in kinds if ctx.frame_index == 1]

    pipeline.analytics_manager.analyzers = [Counter()]
    tracks = pipeline.process_frame(FRAME).tracks
    assert pipeline._marks(tracks).get(1) == at_once
    for _ in range(Pipeline.COUNTED_FLASH_FRAMES):
        tracks = pipeline.process_frame(FRAME).tracks
    assert pipeline._marks(tracks).get(1) == later


def test_shapes_boxes_and_names_are_drawn(pipeline, monkeypatch):
    drawn = []
    for step in ("shapes", "boxes", "names"):
        monkeypatch.setattr(Canvas, step, lambda *_, step=step: drawn.append(step))
    pipeline.process_frame(FRAME)
    assert drawn == ["shapes", "boxes", "names"]


def test_the_counts_are_never_hidden_by_a_box(pipeline):
    class Sign(Analyzer):
        def update(self, ctx):
            return []

        def draw(self, canvas):
            canvas.frame[:] = (1, 2, 3)

    pipeline.analytics_manager.analyzers = [Sign()]
    for _ in range(5):
        picture = pipeline.process_frame(FRAME).frame
    x1, y1, *_ = (round(v) for v in OneCar().detect(None)[0].bbox)
    assert tuple(picture[y1 + 30, x1]) == (1, 2, 3)  # the left edge of the car's box
