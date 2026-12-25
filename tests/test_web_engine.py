"""Counting for the dashboard.

Most tests step the engine by hand with ``tick()`` instead of starting its
thread, so they don't depend on timing.
"""

import sqlite3
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from helpers import disk_is_full

from flowcount.analytics import CSVExporter, SQLiteExporter
from flowcount.detector import Detection
from flowcount.layout import Layout, LineSpec, ZoneSpec
from flowcount.video_source import VideoSource, VideoSourceError, create_video_source
from flowcount.web import engine as engine_module
from flowcount.web import server
from flowcount.web.engine import DashboardEngine, sample_engine, to_jpeg

CORNERS = ((0, 0), (320, 0), (320, 240), (0, 240))
EXIT = Layout((320, 240), [LineSpec("exit", ((0, 80), (320, 80)))])


class Camera(VideoSource):
    """A camera that shows a gray road, or nothing while ``off``."""

    name, width, height, fps, is_live = "front door", 320, 240, 25, True
    off = False
    closed_by = None

    def read(self):
        self.timestamp += 1 / 25
        return (False, None) if self.off else (True, np.full((240, 320, 3), 90, dtype=np.uint8))

    def release(self):
        self.closed_by = threading.current_thread().name


@pytest.fixture
def camera(blob_detector):
    engine = DashboardEngine(Camera(), blob_detector, Layout.across_the_middle(320, 240))
    yield engine
    engine.stop()


@pytest.fixture
def dashboard(monkeypatch, tmp_path, road_video, blob_detector):
    """The engine of ``flowcount-web --input road.mp4`` with the given options."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "build_detector", lambda *_: blob_detector)
    engines = []

    def open_dashboard(options=""):
        args = server.parse_arguments(["--input", "road.mp4", *options.split()])
        engines.append(server.engine_for(args))
        return engines[-1]

    yield open_dashboard
    for engine in engines:
        engine.stop()


def tick(engine, times=1):
    for _ in range(times):
        engine.tick()


def play(engine):
    """Until the video has ended."""
    engine.tick()
    while not engine._finished:
        engine.tick()


def wait_for(engine, status, seconds=10.0):
    deadline = time.monotonic() + seconds
    while engine.stats()["status"] != status:
        assert time.monotonic() < deadline, f"never became {status!r}: {engine.stats()}"
        time.sleep(0.02)


def broken(*_):
    raise RuntimeError("out of memory")


# The sample clip


def test_all_numbers_agree():
    engine = sample_engine()
    tick(engine, 140)
    stats = engine.stats()
    counted = stats["counts"]["in"]
    assert counted > 0
    assert sum(n["in"] for n in stats["counts"]["by_class"].values()) == counted
    assert sum(line["in"] for line in stats["lines"]) == counted
    assert sum(column[1] for column in stats["history"]) == counted
    assert [column[0] for column in stats["history"]] == [0, 5]
    assert [zone["name"] for zone in stats["zones"]] == ["shoulder"]


def test_sample_starts_again(road_video, blob_detector, monkeypatch):
    rewound = []
    blob_detector.rewind = lambda: rewound.append(True)  # recorded boxes have to start over, too
    clip, line = create_video_source(str(road_video)), Layout.across_the_middle(320, 240)
    engine = DashboardEngine(clip, blob_detector, line, is_sample=True)
    play(engine)
    assert engine.stats()["counts"]["in"] == 1
    monkeypatch.setattr(engine_module, "SAMPLE_PAUSE_S", 60)
    tick(engine)
    assert engine.status() == "finished"  # for a moment
    monkeypatch.setattr(engine_module, "SAMPLE_PAUSE_S", 0)
    tick(engine)
    stats = engine.stats()
    assert (stats["status"], stats["frame"], stats["counts"]["in"]) == ("ok", 1, 0)
    assert rewound


# A video


def test_video_is_counted_once(dashboard, tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "SAMPLE_PAUSE_S", 0)
    engine = dashboard("--export-csv out/web.csv")
    play(engine)
    tick(engine, 3)
    stats = engine.stats()
    assert (stats["mode"], stats["source"], stats["status"]) == ("video", "road.mp4", "finished")
    assert (stats["frame"], stats["counts"]["in"], stats["counts"]["out"]) == (50, 1, 1)
    assert stats["lines"][0]["name"] == "middle"
    assert all(0 < event["time"] < 2 for event in stats["events"])  # video time, not clock time
    events = (tmp_path / "out" / "web_events.csv").read_text().splitlines()
    assert len(events) == 3  # header and two crossings


def test_last_frame_and_open_visits_are_saved(dashboard, tmp_path):
    Layout((320, 240), zones=[ZoneSpec("bay", CORNERS)]).save("road.layout.yaml")
    engine = dashboard("--export-csv web.csv")
    play(engine)
    stats = engine.stats()
    assert stats["zones"][0]["inside"] == 2  # as the last picture shows
    shown = [event["kind"] for event in stats["events"]]
    assert shown == ["zone_enter", "zone_enter", "zone_exit", "zone_exit"]
    assert (tmp_path / "web_events.csv").read_text().count("zone_exit") == 2
    assert (tmp_path / "web.csv").read_text().count("\n50,") == 2  # both cars, in the last frame


def test_average_speed_at_the_end(dashboard, tmp_path):
    """Vehicles that are still in the zone when the video ends get a speed, too."""
    zone = ZoneSpec("road", CORNERS, length=50)
    Layout((320, 240), zones=[zone]).save(tmp_path / "road.layout.yaml")
    engine = dashboard()
    play(engine)
    (sign,), (zone, *_) = engine.stats()["zones"], engine.analytics.analyzers
    assert zone.average_speed is not None and sign["average_kmh"] == zone.average_speed


def test_average_speeds_of_several_zones(dashboard):
    zones = [
        ZoneSpec("a", CORNERS, length=50),
        ZoneSpec("b", CORNERS, length=100),
        ZoneSpec("c", CORNERS),
    ]
    Layout((320, 240), zones=zones).save("road.layout.yaml")
    engine = dashboard()
    play(engine)
    a, b, c = (zone["average_kmh"] for zone in engine.stats()["zones"])
    assert b == pytest.approx(2 * a, abs=1) and c is None


def test_new_layout_and_then_no_numbers(dashboard, blob_detector, monkeypatch):
    """YOLO fails on every frame of the second run."""
    Layout((320, 240), zones=[ZoneSpec("old", CORNERS)]).save("road.layout.yaml")
    engine = dashboard()
    play(engine)
    engine.change_layout(Layout((320, 240), zones=[ZoneSpec("new", CORNERS)]))
    monkeypatch.setattr(blob_detector, "detect", broken)
    for _ in range(50):
        with pytest.raises(RuntimeError):
            engine.tick()
    engine.tick()  # the end of the video
    assert "out of memory" in engine.stats()["error"]


def test_no_numbers_at_all(dashboard, blob_detector, monkeypatch):
    engine = dashboard()
    monkeypatch.setattr(blob_detector, "detect", broken)
    for _ in range(50):
        with pytest.raises(RuntimeError):
            engine.tick()
    engine.tick()  # the end of the video
    assert engine.status() == "error"


def test_video_plays_at_its_own_speed(dashboard):
    engine, ticks = dashboard(), []
    engine.tick = lambda: ticks.append(1)  # takes no time
    engine.start()
    time.sleep(0.5)
    engine.stop()
    assert 3 <= len(ticks) <= 0.5 * engine.source.fps + 3


def test_config_file_and_options(dashboard, tmp_path):
    (tmp_path / "config.yaml").write_text(
        "tracker: {min_hits: 9}\nvisualization: {show_trails: true}"
    )
    engine = dashboard("--max-age 77 --detect-every 3")
    engine.tick()
    assert (engine.pipeline.tracker.min_hits, engine.pipeline.tracker.max_age) == (9, 77)
    assert engine.pipeline.show_trails
    assert engine.pipeline.detect_every == engine.stats()["detect_every"] == 3


def test_input_video_is_not_overwritten(dashboard, road_video):
    before = road_video.read_bytes()
    with pytest.raises(ValueError, match="is the input video itself"):
        dashboard("--export-csv road.mp4")
    assert road_video.read_bytes() == before
    with pytest.raises(ValueError, match="have the same name"):
        dashboard("--export-csv a.db --export-db a.db")


# Changing the lines and zones


@pytest.mark.parametrize("frames_seen", [10, 1000])  # still playing, and already ended
def test_new_layout_counts_a_video_again(dashboard, tmp_path, frames_seen):
    engine = dashboard("--export-csv web.csv --export-db web.db")
    tick(engine, frames_seen)
    engine.change_layout(EXIT)
    tick(engine)
    assert engine.stats()["frame"] == 1
    play(engine)
    stats = engine.stats()
    assert stats["lines"] == [{"name": "exit", "in": 1, "out": 1}]  # not added to the old count
    assert stats["history"] == [[0, 1, 1]]
    assert [event["where"] for event in stats["events"]] == ["exit", "exit"]
    events = (tmp_path / "web_events.csv").read_text().splitlines()
    assert len(events) == 3 and "exit" in events[1]

    per_run = "SELECT count(kind) FROM runs LEFT JOIN events USING (run_id) GROUP BY run_id"
    with closing(sqlite3.connect(tmp_path / "web.db")) as db:
        runs = db.execute(per_run).fetchall()
    assert runs == ([(2,)] if frames_seen == 10 else [(2,), (2,)])  # no half-finished runs


def test_layout_changed_before_the_first_frame(dashboard):
    engine = dashboard()
    engine.change_layout(EXIT)
    tick(engine, 3)
    assert (engine.stats()["frame"], engine.stats()["lines"][0]["name"]) == (3, "exit")


def test_video_moved_while_editing(dashboard, road_video):
    engine = dashboard()
    tick(engine, 10)
    moved = road_video.rename("moved.mp4")
    engine.change_layout(EXIT)
    with pytest.raises(VideoSourceError):
        engine.tick()
    moved.rename(road_video)
    tick(engine)
    assert (engine.stats()["frame"], engine.stats()["lines"][0]["name"]) == (1, "exit")


def test_unmoved_lines_keep_their_count(camera):
    tick(camera)
    line = camera.analytics.analyzers[0]
    line.counts["in"]["car"] = 7
    kept, new = LineSpec("renamed", (line.p1, line.p2)), LineSpec("new", ((0, 60), (320, 60)))
    camera.change_layout(Layout((320, 240), [kept, new]))
    tick(camera)
    assert camera.stats()["lines"] == [
        {"name": "renamed", "in": 7, "out": 0},
        {"name": "new", "in": 0, "out": 0},
    ]


def test_moved_zone_ends_its_visits(camera, tmp_path):
    camera.open_exporters = lambda: [SQLiteExporter(tmp_path / "web.db")]
    camera.layout = Layout((320, 240), zones=[ZoneSpec("bay", CORNERS)])
    parked = Detection([100, 100, 160, 140], "truck", 0.9)
    camera.detector = SimpleNamespace(detect=lambda frame: [parked])
    tick(camera, 50)
    camera.change_layout(Layout((320, 240), zones=[ZoneSpec("bay", (*CORNERS[:3], (5, 240)))]))
    tick(camera)
    shown = [event["kind"] for event in camera.stats()["events"]]
    assert shown == ["zone_enter", "zone_exit", "zone_enter"]
    camera.analytics.finish()
    with closing(sqlite3.connect(tmp_path / "web.db")) as db:
        kinds = [kind for (kind,) in db.execute("SELECT kind FROM events")]
    assert kinds == ["zone_enter", "zone_exit", "zone_enter", "zone_exit"]


def test_layout_is_saved_for_each_video(dashboard, tmp_path):
    dashboard().change_layout(EXIT)
    assert (tmp_path / "road.layout.yaml").exists()
    assert [line.name for line in dashboard().layout.lines] == ["exit"]
    other = dashboard("--layout other.yaml")
    assert other.layout_file.name == "other.yaml"
    assert [line.name for line in other.layout.lines] == ["exit"]  # there is no other.yaml yet


def test_layout_of_another_size(dashboard):
    Layout((640, 480), [LineSpec("a", ((0, 240), (640, 240)))]).save("road.layout.yaml")
    assert dashboard().layout.lines[0].points == ((0, 120), (320, 120))


# A camera


def test_dwell_alert(camera):
    camera.layout = Layout((320, 240), zones=[ZoneSpec("bay", CORNERS, dwell=2)])
    in_view = [Detection([100, 100, 160, 140], "truck", 0.9)]
    camera.detector = SimpleNamespace(detect=lambda frame: list(in_view))
    tick(camera, 60)  # 2.4 seconds
    stats = camera.stats()
    (zone,) = stats["zones"]
    assert (zone["name"], zone["inside"], zone["alert"]) == ("bay", 1, "dwell")
    assert 2 < zone["longest_s"] < 2.5
    newest = stats["events"][-1]
    assert (newest["text"], newest["alert"]) == ("truck 1 has been in bay for 2 s", True)

    in_view.clear()
    tick(camera, 100)
    (zone,) = camera.stats()["zones"]
    assert (zone["inside"], zone["alert"]) == (0, None)
    newest = camera.stats()["events"][-1]
    assert (newest["text"], newest["alert"]) == ("truck 1 left bay after 2 s", False)


def test_live_measures_the_speed_of_yolo(dashboard, camera, monkeypatch):
    assert dashboard("--live").detect_every == 1  # a video has time
    monkeypatch.setattr(engine_module, "measure_detect_every", lambda *_: 3)
    camera.detect_every = None
    tick(camera)
    assert camera.pipeline.detect_every == camera.stats()["detect_every"] == 3


def test_silent_camera(camera):
    camera.source.off = True  # from the very start
    tick(camera)
    assert camera.stats()["status"] == "no signal"
    camera.source.off = False
    tick(camera)
    assert camera.stats()["status"] == "ok"
    camera._last_frame_at -= 10
    assert camera.stats()["status"] == "no signal"


def test_camera_is_read_without_pauses(camera):
    ticks = []
    camera.tick = lambda: ticks.append(1)
    camera.start()
    time.sleep(0.4)
    camera.stop()
    assert len(ticks) > 0.4 * camera.source.fps * 3  # so there is time to catch up


def test_stopping_closes_camera_and_files(camera, tmp_path):
    camera.open_exporters = lambda: [SQLiteExporter(tmp_path / "web.db")]
    camera.start()
    wait_for(camera, "ok")
    camera.stop()
    assert camera.source.closed_by == "counting"  # the thread that reads it
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        camera.analytics.exporters[0].conn.execute("SELECT 1")


def test_stopping_while_the_files_are_closed(camera, monkeypatch):
    """Alerts for a slow server can take longer than stop() waits for a frame."""
    closed_by = []

    class SlowExporter:
        def write_tracks(self, ctx):
            pass

        def close(self):
            time.sleep(0.3)
            closed_by.append(threading.current_thread().name)

    monkeypatch.setattr(engine_module, "STOP_TIMEOUT_S", 0.05)
    camera.open_exporters = lambda: [SlowExporter()]
    camera.start()
    wait_for(camera, "ok")
    camera.stop()
    assert closed_by == ["counting"]  # once, and stop() has waited for it


# Errors


def test_model_that_cannot_be_loaded(dashboard, tmp_path, blob_detector):
    (tmp_path / "web.csv").write_text("yesterday's counts")
    blob_detector.load = broken
    engine = dashboard("--export-csv web.csv")
    engine.start()
    wait_for(engine, "error")
    assert engine.stats()["error"] == "out of memory"
    assert engine.source.timestamp == 0  # no frame was used up
    engine.stop()
    assert (tmp_path / "web.csv").read_text() == "yesterday's counts"


def test_stopping_while_the_model_loads(dashboard, tmp_path, blob_detector):
    (tmp_path / "web.csv").write_text("yesterday's counts")
    loading = threading.Event()

    def load():
        loading.set()
        time.sleep(0.3)

    blob_detector.load = load
    engine = dashboard("--export-csv web.csv")
    engine.start()
    assert loading.wait(5)
    engine.stop()
    assert (tmp_path / "web.csv").read_text() == "yesterday's counts"


def test_frames_yolo_fails_on_are_skipped(dashboard, blob_detector, monkeypatch):
    engine = dashboard()
    tick(engine)
    with monkeypatch.context() as patch:
        patch.setattr(blob_detector, "detect", broken)
        for _ in range(3):
            with pytest.raises(RuntimeError):
                engine.tick()
    play(engine)
    stats = engine.stats()
    assert (stats["frame"], stats["counts"]["in"], stats["counts"]["out"]) == (47, 1, 1)
    assert stats["status"] == "error"
    assert stats["error"] == (
        "The counts are incomplete, because a frame was skipped: out of memory"
    )

    engine.change_layout(EXIT)
    play(engine)
    assert (engine.status(), engine.stats()["frame"]) == ("finished", 50)


def test_disk_full_at_the_end(dashboard):
    engine = dashboard("--export-csv web.csv")
    engine.tick()
    engine.analytics.exporters[0].close = disk_is_full
    play(engine)
    assert engine.status() == "error"
    assert engine.stats()["error"] == "Not everything was saved: No space left on device"


def test_disk_full_for_a_moment(dashboard, monkeypatch):
    engine = dashboard("--export-csv web.csv")
    tick(engine, 10)
    with monkeypatch.context() as patch:
        patch.setattr(CSVExporter, "write_tracks", disk_is_full)
        with pytest.raises(OSError):
            engine.tick()
    play(engine)
    assert engine.stats()["counts"]["in"] == 1
    assert engine.stats()["error"].endswith("a frame was skipped: No space left on device")


def test_damaged_video(dashboard):
    engine = dashboard()
    engine.source.total_frames = 250  # what its header says, but there are only 50
    play(engine)
    assert engine.stats()["error"] == (
        "The counts are incomplete: road.mp4 ended after 2 s of 10 s; it may be damaged"
    )


def test_pictures_are_shrunk_for_the_page():
    jpeg = to_jpeg(np.zeros((2160, 3840, 3), dtype=np.uint8))
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (720, 1280, 3)
