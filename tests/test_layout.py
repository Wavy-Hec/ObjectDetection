"""The layout file: where the counting lines and zones are."""

from pathlib import Path

import pytest

from flowcount.layout import Layout, LineSpec, ZoneSpec

GOOD = {
    "frame": [1280, 720],
    "lines": [{"name": "north", "points": [[640, 0], [640, 720]], "expect": "in"}],
    "zones": [{"name": "stop", "points": [[0, 0], [100, 0], [100, 100]], "dwell": 10}],
}
ALL_ALERTS = {"dwell": 60, "stalled": 10, "intrusion": 1.5, "debris": 30}
SQUARE = [[0, 0], [90, 0], [90, 90], [0, 90]]


def test_reads_lines_and_zones():
    layout = Layout.from_dict(GOOD)
    assert layout.frame == (1280, 720)
    assert layout.lines == [LineSpec("north", ((640, 0), (640, 720)), "in")]
    assert layout.zones == [ZoneSpec("stop", ((0, 0), (100, 0), (100, 100)), 10)]


def test_save_and_load(tmp_path):
    layout = Layout.from_dict({**GOOD, "zones": [{**GOOD["zones"][0], "name": "Łódź wschód"}]})
    path = tmp_path / "new folder" / "junction.yaml"
    layout.save(path)
    assert Layout.load(path) == layout
    assert "Łódź wschód" in path.read_text(encoding="utf-8")  # readable, for editing by hand


def test_optional_parts():
    layout = Layout.from_dict({"frame": [640, 360], "lines": [{"points": [[0, 1], [2, 3]]}]})
    assert layout.lines == [LineSpec("line1", ((0, 1), (2, 3)), None)]
    assert layout.zones == []


def test_lines_without_a_name():
    points = [[0, 1], [2, 3]]
    names = [{}, {"name": " line1"}, {"name": None}, {"name": "  "}]
    lines = [{**name, "points": points} for name in names]
    layout = Layout.from_dict({"frame": [640, 360], "lines": lines})
    assert [line.name for line in layout.lines] == ["line2", "line1", "line3", "line4"]


def test_crash_while_saving(tmp_path, monkeypatch):
    path = tmp_path / "junction.yaml"
    Layout.from_dict(GOOD).save(path)

    def crash_halfway(self, text, **_):
        self.write_bytes(text[:40].encode())
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", crash_halfway)
    with pytest.raises(OSError, match="disk full"):
        Layout((1280, 720)).save(path)
    assert Layout.load(path) == Layout.from_dict(GOOD)


@pytest.mark.parametrize(
    ("size", "line"),
    [
        ((3840, 2160), ((1920, 0), (1920, 2160))),
        ((640, 480), ((320, 0), (320, 480))),  # from 16:9 to 4:3
    ],
)
def test_scaling(size, line):
    layout = Layout.from_dict(GOOD).scaled_to(*size)
    assert layout.frame == size
    assert layout.lines == [LineSpec("north", line, "in")]
    assert layout.zones[0].dwell == 10


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"frame": None}, "frame"),
        ({"frame": [0, 720]}, "frame"),
        ({"lines": [{"points": [[1, 2]]}]}, "line1 needs exactly 2 points, got 1"),
        ({"lines": [{"points": [[1, 2], [1, 2]]}]}, "two different points"),
        ({"lines": [{"points": [[1, 2], [3, "x"]]}]}, "line1: a point is two numbers"),
        ({"lines": [{"points": [[1, 2], [3, float("nan")]]}]}, "a point is two numbers"),
        ({"lines": [{"points": [[1, 2], [3, 4]], "expect": "left"}]}, "'in' or 'out'"),
        ({"lines": [{"points": [[2000, 0], [2000, 720]]}]}, "line1 is outside the 1280x720 frame"),
        ({"lines": [{"points": [[-20, 0], [-20, 720]]}]}, "line1 is outside the 1280x720 frame"),
        ({"lines": [{"points": [[0, -20], [1280, -20]]}]}, "line1 is outside the 1280x720 frame"),
        ({"lines": [{"points": [[0, 800], [1280, 800]]}]}, "line1 is outside the 1280x720 frame"),
        ({"zones": [{"points": [[1, 2], [3, 4]]}]}, "zone1 needs at least 3 points, got 2"),
        ({"zones": [{"points": [[0, 0], [9, 0], [9, 9]], "dwell": 0}]}, "more than 0"),
        ({"zones": [{"points": [[0, 0], [9, 0], [9, 9]], "dwell": 1e9}]}, "less than 1,000,000"),
        ({"zones": [{"points": SQUARE, "stalled": True}]}, "zone1: stalled .* seconds"),
        ({"zones": [{"points": [[0, 0], [9, 0], [9, 9]], "people": 5}]}, "no setting 'people'"),
        (
            {"zones": [{"points": SQUARE, "length": 0}]},
            "zone1: length .* meters.* got 0",
        ),
        ({"zones": [{"points": SQUARE, "length": "20 m"}]}, "zone1: length .* got '20 m'"),
        ({"zones": [{"points": SQUARE[:3], "length": 20}]}, "zone1 needs four corners"),
        ({"zones": [{"points": [*SQUARE[:2], *SQUARE[:1:-1]], "length": 20}]}, "without a dent"),
        ({"lines": "north"}, "lines should be a list"),
        ({"lines": [{"name": "a", "points": [[0, 0], [9, 9]]}] * 2}, "two lines are called 'a'"),
        (
            {"lines": [{"points": [[0, 0], [9, 9]], "expects": "in"}]},
            "line1: a line has no .*pects",
        ),
        ({"zones": [{"points": [[0, 0], [1e9, 0], [9, 9]]}]}, "a point is two numbers"),
        ({"lines": [{"name": "a" * 101, "points": [[0, 0], [9, 9]]}]}, "at most 100 characters"),
    ],
)
def test_error_messages(change, message):
    with pytest.raises(ValueError, match=message):
        Layout.from_dict({**GOOD, **change})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("frame: [1280, 720\n", "bad.yaml"),
        ("frame: [1280, 720]\nline: []\n", "bad.yaml: no setting 'line'; there are frame, lines"),
    ],
)
def test_error_in_a_file(tmp_path, text, message):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        Layout.load(path)


def test_analyzers():
    zone, line = Layout.from_dict(GOOD).analyzers(grace_frames=45)
    assert (line.name, line.p1, line.expected_direction) == ("north", (640, 0), "in")
    assert (zone.name, zone.dwell_alert_s, zone.grace_frames) == ("stop", 10, 45)


def test_unmoved_lines_and_zones_keep_their_counts():
    zone, line = Layout.from_dict(GOOD).analyzers()
    line.counts["in"]["car"], zone.visits = 7, 3
    edited = {
        **GOOD,
        "lines": [
            {"name": "renamed", "points": GOOD["lines"][0]["points"]},
            {"name": "new", "points": [[0, 300], [1280, 300]]},
        ],
        "zones": [
            {"name": "new", "points": [[5, 5], [50, 5], [50, 50]]},
            {"name": "longer", "points": GOOD["zones"][0]["points"], "dwell": 60},
        ],
    }
    analyzers = Layout.from_dict(edited).analyzers(previous=[zone, line])
    new_zone, kept_zone, kept_line, new_line = analyzers
    assert (kept_line.name, kept_line.total_in, kept_line.expected_direction) == (
        "renamed",
        7,
        None,
    )
    assert (kept_zone.name, kept_zone.visits, kept_zone.dwell_alert_s) == ("longer", 3, 60)
    assert (new_line.total_in, new_zone.visits) == (0, 0)


def test_zone_with_a_length(tmp_path):
    def zones(length):
        zone = {"name": "road", "points": SQUARE, "length": length}
        return Layout.from_dict({"frame": [1280, 720], "zones": [zone]})

    zones(58.5).save(tmp_path / "road.yaml")
    layout = Layout.load(tmp_path / "road.yaml").scaled_to(3840, 2160)
    (zone,) = layout.analyzers()
    assert zone.length == 58.5
    zone.visits = 3
    assert layout.analyzers(previous=[zone]) == [zone]
    # With another length, the speeds so far would be wrong, so the zone starts again.
    (corrected,) = zones(60).scaled_to(3840, 2160).analyzers(previous=[zone])
    assert (corrected.length, corrected.visits) == (60, 0)


def test_zone_with_every_alert(tmp_path):
    zone = {**GOOD["zones"][0], **ALL_ALERTS}
    Layout.from_dict({**GOOD, "zones": [zone]}).save(tmp_path / "stop.yaml")
    bigger = Layout.load(tmp_path / "stop.yaml").scaled_to(3840, 2160)
    assert {name: getattr(bigger.zones[0], name) for name in ALL_ALERTS} == ALL_ALERTS
    counter = bigger.analyzers()[0]
    assert {name: getattr(counter, f"{name}_alert_s") for name in ALL_ALERTS} == ALL_ALERTS
