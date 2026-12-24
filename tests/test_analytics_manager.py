"""The manager gives every frame to the analyzers, the exporters and the clip recorder."""

import numpy as np
import pytest
from helpers import disk_is_full, kinds, track, watch

from flowcount.analytics import AnalyticsManager, FrameContext, LineCrossingCounter, Zone
from flowcount.visualization import Canvas

SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]
INSIDE, BELOW = track(7, [40, 40, 60, 60]), track(7, [40, 140, 60, 160])


class Listener:
    """Stands in for an exporter and for the recorder, and notes every call."""

    files = ("listener.csv",)

    def __init__(self):
        self.calls = []

    def write_tracks(self, ctx):
        self.calls.append(("tracks", len(ctx.tracks)))

    def write_events(self, events):
        self.calls.append(("events", kinds(events)))

    def process(self, frame, events, timestamp):
        self.calls.append(("frame", kinds(events)))

    def close(self):
        self.calls.append("closed")


@pytest.fixture
def listener():
    return Listener()


def test_lines_and_zones_have_labels():
    canvas = Canvas(np.zeros((720, 1280, 3), dtype=np.uint8))
    AnalyticsManager([LineCrossingCounter((0, 100), (200, 100)), Zone(SQUARE)]).draw(canvas)
    assert len(canvas._labels) == 2


def test_events_are_exported_and_returned(listener):
    manager = AnalyticsManager([LineCrossingCounter((0, 100), (200, 100))], [listener])
    assert kinds(watch(manager, [[INSIDE], [BELOW]])) == ["line_cross"]
    assert listener.calls == [("tracks", 1), ("tracks", 1), ("events", ["line_cross"])]


def test_last_events_are_written_before_closing(listener):
    manager = AnalyticsManager([Zone(SQUARE)], [listener])
    watch(manager, [[INSIDE]])
    manager.finish()
    assert listener.calls[-2:] == [("events", ["zone_exit"]), "closed"]


def test_full_disk_for_one_of_two_exporters(listener):
    full = Listener()
    full.write_events = disk_is_full
    manager = AnalyticsManager([Zone(SQUARE)], [listener])
    watch(manager, [[INSIDE]])
    manager.exporters = [full, listener]
    manager.finish()
    assert listener.calls[-2:] == [("events", ["zone_exit"]), "closed"]
    assert full.calls == ["closed"]
    assert manager.exporters == [listener]  # the complete ones
    assert [str(problem) for problem in manager.problems] == ["No space left on device"]


def test_recorder_gets_the_frame(listener):
    AnalyticsManager(recorder=listener).record(np.zeros((2, 2, 3)), [], 0.0)
    assert listener.calls == [("frame", [])]


def test_report_has_every_line_and_zone():
    lines = [LineCrossingCounter((0, 1), (1, 1), name=name) for name in ("north", "south")]
    text = AnalyticsManager([Zone(SQUARE, "bus stop"), *lines]).report()
    assert all(name in text for name in ("bus stop", "north", "south"))


def test_log_of_a_visit_with_an_alert(caplog):
    zone = Zone(SQUARE, "bay", dwell_alert_s=1, grace_frames=0)
    manager = AnalyticsManager([zone])
    with caplog.at_level("INFO"):
        watch(manager, [[INSIDE]] * 20)
        events = manager.update(FrameContext([], 40, 4.0))
    assert kinds(events) == ["dwell_clear", "zone_exit"]
    assert [record.getMessage() for record in caplog.records] == [
        "car 7 entered bay",
        "car 7 has been in bay for 1 s",
        "car 7 left bay after 2 s",
    ]
