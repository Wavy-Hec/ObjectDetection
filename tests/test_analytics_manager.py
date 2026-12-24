"""The manager: everything gets every frame, in the right order."""

import numpy as np
import pytest

from flowcount.analytics import AnalyticsManager, LineCrossingCounter, Zone


class Listener:
    """Plays both the exporter and the recorder, and remembers what it was told."""

    files = ("listener.csv",)

    def __init__(self):
        self.told = []

    def write_tracks(self, ctx):
        self.told.append(("tracks", len(ctx.tracks)))

    def write_events(self, events):
        self.told.append(("events", [e.kind for e in events]))

    def process(self, frame, events, timestamp):
        self.told.append(("frame", [e.kind for e in events]))

    def close(self):
        self.told.append("closed")


@pytest.fixture
def listener():
    return Listener()


def test_counts_are_exported_and_returned(make_track, make_ctx, listener):
    manager = AnalyticsManager([LineCrossingCounter((0, 100), (200, 100))], [listener])
    manager.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    events = manager.update(make_ctx([make_track(1, [40, 140, 60, 160])], frame_index=2))
    assert [e.kind for e in events] == ["line_cross"]
    assert listener.told == [("tracks", 1), ("tracks", 1), ("events", ["line_cross"])]


def test_finish_writes_the_last_events_before_closing(make_track, make_ctx, listener):
    zone = Zone([(0, 0), (100, 0), (100, 100), (0, 100)])
    manager = AnalyticsManager([zone], [listener])
    manager.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    manager.finish()
    assert listener.told[-2:] == [("events", ["zone_exit"]), "closed"]


def test_a_full_disk_does_not_take_the_other_files_along(make_track, make_ctx, listener):
    class FullDisk(Listener):
        def write_events(self, events):
            raise OSError("No space left on device")

    zone, full = Zone([(0, 0), (100, 0), (100, 100), (0, 100)]), FullDisk()
    manager = AnalyticsManager([zone], [listener])
    manager.update(make_ctx([make_track(1, [40, 40, 60, 60])], frame_index=1))
    manager.exporters = [full, listener]
    manager.finish()
    assert listener.told[-2:] == [("events", ["zone_exit"]), "closed"]
    assert full.told == ["closed"]
    assert manager.exporters == [listener]  # so nobody is told that the other one was saved
    assert [str(problem) for problem in manager.problems] == ["No space left on device"]


def test_recorder_gets_the_finished_picture(listener):
    AnalyticsManager(recorder=listener).record(np.zeros((2, 2, 3)), [], 0.0)
    assert listener.told == [("frame", [])]


def test_report_covers_every_line_and_zone():
    zone = Zone([(0, 0), (9, 0), (9, 9)], "bus stop")
    lines = [LineCrossingCounter((0, 1), (1, 1), name=n) for n in ("north", "south")]
    text = AnalyticsManager([zone, *lines]).report()
    assert all(name in text for name in ("bus stop", "north", "south"))
