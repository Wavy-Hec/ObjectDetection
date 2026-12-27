"""The numbers of the dashboard, without a video."""

import pytest

from flowcount.analytics import Event, Zone
from flowcount.pipeline import ProcessResult
from flowcount.web.stats import EVENTS_KEPT, PageStats, column_length


def crossing(direction="in"):
    return Event("line_cross", 1, "car", 1, 0.0, {"line": "exit", "direction": direction})


@pytest.mark.parametrize(
    ("minutes", "seconds"),
    [(0, 60), (0.75, 5), (5, 30), (13.5, 60), (60, 300), (600, 1800), (6000, 3600)],
)
def test_column_length(minutes, seconds):
    assert column_length(minutes * 60) == seconds  # 0 minutes: a camera


def test_chart_columns():
    page = PageStats(duration=45)  # 5 seconds per column
    page.add([crossing("in"), crossing("in"), crossing("out")], 1)
    page.add([crossing("in")], 4.9)
    page.add([], 5)
    page.add([crossing("out")], 11)
    assert list(page.history) == [[0, 3, 1], [5, 0, 0], [10, 0, 1]]


def test_clock_set_back_a_little():
    page = PageStats(duration=0)
    page.add([crossing()], 7200)
    page.add([crossing()], 7199)
    assert list(page.history) == [[7200, 2, 0]]


def test_event_list():
    page = PageStats(duration=45)
    page.add([crossing()] * EVENTS_KEPT, 1)
    page.add(
        [
            Event("dwell", 7, "bus", 1, 0.0, {"zone": "bay", "dwell_s": 20}),
            Event("dwell_clear", 7, "bus", 1, 0.0, {"zone": "bay"}),  # not listed
        ],
        2,
    )
    assert len(page.events) == EVENTS_KEPT
    assert page.events[-1] == {
        "time": 2,
        "kind": "dwell",
        "text": "bus 7 has been in bay for 20 s",
        "where": "bay",
        "alert": True,
    }
    assert (page.events[0]["where"], page.events[0]["alert"]) == ("exit", False)


@pytest.mark.parametrize("kmh", [52, 0, None])
def test_average_speed_of_a_zone(monkeypatch, kmh):
    monkeypatch.setattr(Zone, "average_speed", kmh)
    zone = Zone([(0, 0), (9, 0), (9, 9), (0, 9)], "road", length=20)
    result = ProcessResult(frame=None, frame_index=1, tracks=[], detections=[], events=[], fps=0.0)
    (numbers,) = PageStats(duration=45).numbers(result, [zone])["zones"]
    assert (numbers["name"], numbers["average_kmh"]) == ("road", kmh)
