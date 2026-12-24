"""The dashboard, mostly on the sample clip.

Most tests step the engine by hand with ``tick()`` instead of starting its
thread, so nothing depends on timing.
"""

import asyncio
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from flowcount.analytics import CSVExporter, SQLiteExporter
from flowcount.detector import Detection
from flowcount.layout import Layout, LineSpec, ZoneSpec
from flowcount.video_source import VideoSource, VideoSourceError, create_video_source
from flowcount.web import server
from flowcount.web.server import DashboardEngine, build_app, engine_for, sample_engine


@pytest.fixture
def engine():
    return sample_engine()


@pytest.fixture
def client(engine):
    return TestClient(build_app(engine))  # not in a "with": the thread never starts


def tick(engine, times=1):
    for _ in range(times):
        engine.tick()


def play(engine):
    """Until the video has ended."""
    engine.tick()
    while not engine._finished:
        engine.tick()


def wait_for_status(client, wanted, seconds=10.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if client.get("/api/stats").json()["status"] == wanted:
            return
        time.sleep(0.02)
    raise AssertionError(f"never became {wanted!r}: {client.get('/api/stats').json()}")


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
    layout = Layout.across_the_middle(320, 240)
    return DashboardEngine(Camera(), blob_detector, layout)


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/", "text/html"),
        ("/static/dashboard.css", "text/css"),
        ("/static/dashboard.js", "javascript"),
        ("/font.ttf", "font"),
        ("/api/layout", "application/json"),
    ],
)
def test_everything_the_page_needs_is_there(client, path, kind):
    answer = client.get(path)
    assert answer.status_code == 200 and kind in answer.headers["content-type"]


def test_before_the_first_picture(client):
    assert client.get("/api/stats").json()["status"] == "warming"
    assert client.get("/frame.jpg").status_code == 503
    assert client.get("/heatmap.jpg").status_code == 503
    assert client.get("/healthz").status_code == 200


def test_pictures(engine, client):
    tick(engine)
    drawn, clean = client.get("/frame.jpg"), client.get("/frame.jpg?clean=true")
    assert drawn.headers["content-type"] == clean.headers["content-type"] == "image/jpeg"
    assert drawn.content[:2] == clean.content[:2] == b"\xff\xd8"
    assert drawn.content != clean.content
    assert client.get("/heatmap.jpg").status_code == 200


def test_the_page_is_told_what_it_shows(engine, camera):
    """The credit for the sample clip, for example, is only there for "sample"."""
    assert (engine.stats()["mode"], camera.stats()["mode"]) == ("sample", "camera")


def test_the_thread_runs_and_stops():
    app = build_app()
    with TestClient(app) as client:
        wait_for_status(client, "ok")
        assert client.get("/healthz").json() == {"status": "ok"}
    assert not app.state.engine._thread.is_alive()


def test_all_numbers_agree(engine, client):
    play(engine)
    stats = client.get("/api/stats").json()
    counts = stats["counts"]
    assert (counts["in"], counts["out"]) == (69, 0)  # what a person counts, too
    assert sum(n["in"] for n in counts["by_class"].values()) == 69
    assert stats["lines"] == [
        {"name": "eastbound", "in": 35, "out": 0},
        {"name": "westbound", "in": 34, "out": 0},
    ]
    assert sum(column[1] for column in stats["history"]) == 69
    assert [column[0] for column in stats["history"]] == list(range(0, 45, 5))  # every 5 seconds
    (shoulder,) = stats["zones"]
    assert (shoulder["inside"], shoulder["alert"]) == (1, "stalled")  # as the last picture says


def test_a_vehicle_that_stays_too_long_is_reported(camera):
    bay = ZoneSpec("bay", ((0, 0), (320, 0), (320, 240), (0, 240)), dwell=2)
    camera.layout = Layout((320, 240), zones=[bay])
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
    newest = camera.stats()["events"][-1]
    assert (newest["text"], newest["alert"]) == ("truck 1 left bay after 2 s", False)


def test_the_sample_starts_over_from_zero(road_video, blob_detector, monkeypatch):
    rewound = []
    blob_detector.rewind = lambda: rewound.append(True)  # recorded boxes have to start over, too
    clip, line = create_video_source(str(road_video)), Layout.across_the_middle(320, 240)
    engine = DashboardEngine(clip, blob_detector, line, is_sample=True)
    play(engine)
    assert engine.stats()["counts"]["in"] == 1
    monkeypatch.setattr(server, "SAMPLE_PAUSE_S", 60)
    tick(engine)
    assert engine.status() == "finished"  # for a moment
    monkeypatch.setattr(server, "SAMPLE_PAUSE_S", 0)
    tick(engine)
    stats = engine.stats()
    assert (stats["status"], stats["frame"], stats["counts"]["in"]) == ("ok", 1, 0)
    assert rewound


def test_websocket_sends_the_same_numbers(engine, client):
    tick(engine, 3)
    with client.websocket_connect("/ws/stats") as socket:
        assert socket.receive_json() == client.get("/api/stats").json()


def test_the_stream_announces_the_next_picture_at_once(engine):
    """Chrome shows a picture only then, and after the end of a video there is no next one."""
    tick(engine)
    route = next(r for r in build_app(engine).routes if getattr(r, "path", "") == "/video")
    answer = route.endpoint()
    assert answer.media_type == "multipart/x-mixed-replace; boundary=frame"
    chunks = answer.body_iterator

    async def first_two():
        return [await anext(chunks), await anext(chunks)]

    announcement, picture = asyncio.run(first_two())
    assert picture.startswith(b"\xff\xd8") and picture.endswith(announcement)


def test_what_has_not_moved_keeps_counting_on_a_camera(camera):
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


def test_open_pages_notice_a_new_layout(engine, client):
    before = client.get("/api/stats").json()["layout_version"]
    client.put("/api/layout", json={"frame": [1280, 720], "zones": []})
    assert client.get("/api/stats").json()["layout_version"] == before + 1


def test_layout_is_fitted_to_the_video_and_saved(engine, client, tmp_path):
    engine.layout_file = tmp_path / "layouts" / "junction.yaml"
    small = {"frame": [640, 360], "lines": [{"name": "a", "points": [[320, 0], [320, 360]]}]}
    answer = client.put("/api/layout", json=small).json()
    assert answer["frame"] == [1280, 720]
    assert answer["lines"][0]["points"] == [[640, 0], [640, 720]]
    assert Layout.load(engine.layout_file).lines == [LineSpec("a", ((640, 0), (640, 720)))]


def test_a_mistake_is_explained_and_changes_nothing(engine, client):
    before = client.get("/api/layout").json()
    bad = {"frame": [1280, 720], "lines": [{"name": "a", "points": [[5, 5]]}]}
    answer = client.put("/api/layout", json=bad)
    assert answer.status_code == 422
    assert answer.json()["detail"] == "a needs exactly 2 points, got 1"
    assert client.get("/api/layout").json() == before


def test_lines_that_cannot_be_saved_are_not_used(engine, client, tmp_path):
    (tmp_path / "notes").write_text("a file, not a folder")
    engine.layout_file = tmp_path / "notes" / "junction.yaml"
    before = client.get("/api/layout").json()
    answer = client.put("/api/layout", json={"frame": [1280, 720], "zones": []})
    assert answer.status_code == 500 and "could not save the layout" in answer.json()["detail"]
    assert client.get("/api/layout").json() == before


def test_read_only_refuses_changes(engine):
    client = TestClient(build_app(engine, read_only=True))
    layout = client.get("/api/layout").json()
    assert layout["read_only"] is True
    assert client.put("/api/layout", json=layout).status_code == 403


def test_other_websites_cannot_look_in(engine):
    tick(engine)
    app = build_app(engine, allowed_hosts=["127.0.0.1", "localhost"])
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert client.get("/api/stats").status_code == 200
    assert TestClient(app, base_url="http://evil.example").get("/api/stats").status_code == 400

    address = "ws://127.0.0.1:8000/ws/stats"
    with client.websocket_connect(address, headers={"origin": "http://127.0.0.1:8000"}) as socket:
        assert socket.receive_json()["status"] == "ok"
    with client.websocket_connect(address) as socket:  # a program, not a website
        assert socket.receive_json()["status"] == "ok"
    for website in ("https://evil.example", "null"):
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(address, headers={"origin": website}),
        ):
            pass


def test_a_failing_detector_is_shown_to_the_viewer(engine):
    def broken(frame):
        raise RuntimeError("no YOLO here")

    engine.detector.detect = broken
    with TestClient(build_app(engine)) as client:
        wait_for_status(client, "error")
        assert client.get("/api/stats").json()["error"] == "no YOLO here"
        assert client.get("/healthz").status_code == 503


def test_a_silent_camera_is_reported(camera):
    client = TestClient(build_app(camera))
    camera.source.off = True  # from the very start
    tick(camera)
    assert client.get("/api/stats").json()["status"] == "no signal"
    camera.source.off = False
    tick(camera)
    assert client.get("/api/stats").json()["status"] == "ok"
    camera._last_frame_at -= 10
    assert client.get("/api/stats").json()["status"] == "no signal"
    assert client.get("/healthz").status_code == 503


def test_the_camera_is_closed_by_the_thread_that_reads_it(camera):
    with TestClient(build_app(camera)) as client:
        wait_for_status(client, "ok")
    assert camera.source.closed_by == "counting"


@pytest.fixture
def options(monkeypatch, tmp_path, road_video, blob_detector):
    """Parsed flowcount-web options for the small road video."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "build_detector", lambda *_: blob_detector)

    def parse(flags=""):
        return server.parse_arguments(["--input", str(road_video), *flags.split()])

    return parse


def test_video_file_counts_like_the_command_line(options, tmp_path):
    engine = engine_for(options("--export-csv out/web.csv"))
    play(engine)
    stats = engine.stats()
    assert (stats["mode"], stats["source"], stats["status"]) == ("video", "road.mp4", "finished")
    assert (stats["counts"]["in"], stats["counts"]["out"]) == (1, 1)
    assert stats["lines"][0]["name"] == "middle"
    assert all(0 < event["time"] < 2 for event in stats["events"])  # video time, not clock time
    events = (tmp_path / "out" / "web_events.csv").read_text().splitlines()
    assert len(events) == 3  # header and two crossings


@pytest.mark.parametrize("frames_seen", [10, 1000])
def test_changing_the_lines_counts_a_video_again_from_the_start(options, tmp_path, frames_seen):
    """Whether it is still playing or has already ended, nobody should have to restart it."""
    engine = engine_for(options("--export-csv web.csv --export-db web.db"))
    tick(engine, frames_seen)
    engine.change_layout(Layout((320, 240), [LineSpec("exit", ((0, 80), (320, 80)))]))
    tick(engine)
    assert engine.stats()["frame"] == 1
    play(engine)
    stats = engine.stats()
    assert stats["lines"] == [{"name": "exit", "in": 1, "out": 1}]  # not added to the old count
    assert [e["where"] for e in stats["events"]] == ["exit", "exit"]
    events = (tmp_path / "web_events.csv").read_text().splitlines()
    assert len(events) == 3 and "exit" in events[1]

    db = sqlite3.connect(tmp_path / "web.db")
    per_run = "SELECT count(kind) FROM runs LEFT JOIN events USING (run_id) GROUP BY run_id"
    runs = db.execute(per_run).fetchall()
    assert runs == ([(2,)] if frames_seen == 10 else [(2,), (2,)])  # no half-finished runs
    db.close()


def test_a_wrong_model_name_costs_nothing(options, tmp_path, blob_detector):
    """Neither the results of an earlier run, nor the start of the video."""
    (tmp_path / "web.csv").write_text("yesterday's counts")

    def load():
        raise RuntimeError("no such model")

    blob_detector.load = load
    engine = engine_for(options("--export-csv web.csv"))
    for _ in range(60):  # more than the video has frames
        with pytest.raises(RuntimeError):
            engine.tick()
    assert (tmp_path / "web.csv").read_text() == "yesterday's counts"
    blob_detector.load = lambda: None
    play(engine)
    assert engine.stats()["frame"] == 50


def test_a_video_plays_once(options, monkeypatch):
    """Only the sample clip starts again."""
    monkeypatch.setattr(server, "SAMPLE_PAUSE_S", 0)
    engine = engine_for(options())
    play(engine)
    tick(engine, 3)
    assert (engine.status(), engine.stats()["frame"]) == ("finished", 50)


def test_the_end_of_a_video_finishes_its_files(options, tmp_path):
    corners = "[[0, 0], [320, 0], [320, 240], [0, 240]]"
    (tmp_path / "road.layout.yaml").write_text(
        f"frame: [320, 240]\nzones: [{{name: bay, points: {corners}}}]"
    )
    engine = engine_for(options("--export-csv web.csv"))
    play(engine)
    shown = [event["kind"] for event in engine.stats()["events"]]
    assert shown == ["zone_enter", "zone_enter", "zone_exit", "zone_exit"]
    assert (tmp_path / "web_events.csv").read_text().count("zone_exit") == 2
    assert (tmp_path / "web.csv").read_text().count("\n50,") == 2  # both cars, in the last frame


def test_new_lines_are_kept_until_the_video_can_be_read_again(options, road_video):
    engine = engine_for(options())
    tick(engine, 10)
    moved = road_video.rename("moved.mp4")
    engine.change_layout(Layout((320, 240), [LineSpec("exit", ((0, 80), (320, 80)))]))
    with pytest.raises(VideoSourceError):
        engine.tick()
    moved.rename(road_video)
    tick(engine)
    stats = engine.stats()
    assert (stats["frame"], stats["lines"][0]["name"]) == (1, "exit")


def test_live_mode_runs_yolo_as_often_as_it_measured(options, camera, monkeypatch):
    assert engine_for(options("--live")).detect_every == 1  # a video has time
    monkeypatch.setattr(server, "pick_detect_every", lambda *_: 3)
    camera.detect_every = None
    tick(camera)
    assert camera.pipeline.detect_every == camera.stats()["detect_every"] == 3


def test_every_video_has_its_own_layout_file(options, tmp_path):
    first = engine_for(options())
    zone = ZoneSpec("bay", ((0, 0), (90, 0), (90, 90)))
    first.change_layout(Layout((320, 240), [LineSpec("exit", ((0, 60), (320, 60)))], [zone]))
    assert (tmp_path / "road.layout.yaml").exists()
    assert [line.name for line in engine_for(options()).layout.lines] == ["exit"]
    elsewhere = engine_for(options("--layout other.yaml"))
    assert elsewhere.layout_file.name == "other.yaml"


def test_dashboard_takes_its_settings_from_the_config_file(options, tmp_path):
    (tmp_path / "config.yaml").write_text(
        "tracker: {min_hits: 9}\nvisualization: {show_trails: true}"
    )
    engine = engine_for(options("--max-age 77"))
    engine.tick()
    assert engine.pipeline.tracker.min_hits == 9
    assert engine.pipeline.tracker.max_age == 77
    assert engine.pipeline.show_trails


@pytest.mark.parametrize(
    ("minutes", "column_s"), [(0.75, 5), (5, 30), (13.5, 60), (60, 300), (600, 1800)]
)
def test_the_chart_has_a_sensible_number_of_columns(camera, minutes, column_s):
    camera.source.total_frames = round(minutes * 60 * camera.source.fps)
    engine = DashboardEngine(camera.source, None, camera.layout)
    assert engine.column_s == column_s


def test_pictures_are_shrunk_for_the_page():
    jpeg = server.to_jpeg(np.zeros((2160, 3840, 3), dtype=np.uint8))
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (720, 1280, 3)


def test_viewers_get_every_picture_once(engine):
    route = next(r for r in build_app(engine).routes if getattr(r, "path", "") == "/video")
    pictures = route.endpoint().body_iterator

    async def watch():
        await anext(pictures), await anext(pictures)
        with pytest.raises(asyncio.TimeoutError):  # nothing new, so nothing is sent
            await asyncio.wait_for(anext(pictures), 0.1)

    tick(engine)
    asyncio.run(watch())


def test_the_dashboard_keeps_the_pace_of_the_video(engine):
    ticks = []
    engine.tick = lambda: ticks.append(1)  # takes no time
    engine.start()
    time.sleep(0.5)
    engine.stop()
    assert 3 <= len(ticks) <= 0.5 * engine.source.fps + 3


@pytest.fixture
def started(monkeypatch):
    """Run the flowcount-web command, up to where it would start serving; returns the app."""

    def start(flags=""):
        served = []
        monkeypatch.setattr(sys, "argv", ["flowcount-web", *flags.split()])
        monkeypatch.setattr("uvicorn.Server.run", lambda self, **_: served.append(self.config.app))
        monkeypatch.setattr(server.socket, "create_server", lambda *_, **__: None)
        monkeypatch.setattr(server.signal, "signal", lambda *_: None)
        server.main()
        return served[0]

    return start


def test_the_command_only_lets_this_computer_in(started):
    app = started()
    assert TestClient(app, base_url="http://127.0.0.1:8000").get("/").status_code == 200
    assert TestClient(app, base_url="http://evil.example").get("/").status_code == 400
    client = TestClient(started("--host 0.0.0.0"), base_url="http://192.168.1.50:8000")
    assert client.get("/").status_code == 200
    origin = {"origin": "http://192.168.1.50:8000"}
    with client.websocket_connect("ws://192.168.1.50:8000/ws/stats", headers=origin) as socket:
        assert socket.receive_json()["mode"] == "sample"


def test_a_wrong_input_gets_one_clear_line(started):
    with pytest.raises(SystemExit, match="flowcount-web: no such video: nope.mp4"):
        started("--input nope.mp4")


def test_the_read_only_flag_works(started):
    client = TestClient(started("--read-only"), base_url="http://localhost")
    assert client.put("/api/layout", json={"frame": [1280, 720]}).status_code == 403


def test_stopping_the_dashboard_finishes_the_exports(camera, tmp_path):
    camera.open_exporters = lambda: [SQLiteExporter(tmp_path / "web.db")]
    with TestClient(build_app(camera)) as client:
        wait_for_status(client, "ok")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        camera.analytics.exporters[0].conn.execute("SELECT 1")


def test_detect_every_reaches_the_dashboard(options):
    assert engine_for(options("--detect-every 3")).detect_every == 3


def test_a_saved_layout_is_fitted_to_the_video(options, tmp_path):
    line = LineSpec("a", ((0, 240), (640, 240)))
    Layout((640, 480), [line]).save(tmp_path / "road.layout.yaml")
    assert engine_for(options()).layout.lines[0].points == ((0, 120), (320, 120))


def test_counting_again_starts_the_chart_again(options):
    engine = engine_for(options())
    play(engine)
    engine.change_layout(Layout((320, 240), [LineSpec("exit", ((0, 80), (320, 80)))]))
    play(engine)
    assert engine.stats()["history"] == [[0, 1, 1]]


def test_the_chart_survives_a_corrected_clock(camera):
    tick(camera)
    for now, columns in ((7200, 1), (7260, 2), (3600, 1), (3660, 2)):
        camera._time = now
        camera._remember([])
        assert [start for start, _, _ in camera._history][-1] == now
        assert len([start for start, _, _ in camera._history if start >= 3600]) == columns


@pytest.mark.parametrize("option", ["--export-csv t.csv", "--live", "--model yolo11s.pt"])
def test_options_that_need_a_video_say_so(option, capsys):
    with pytest.raises(SystemExit):
        server.parse_arguments(option.split())
    assert f"{option.split()[0]} needs --input" in capsys.readouterr().err


def test_a_taken_port_is_noticed_before_anything_starts(monkeypatch):
    """Or a second dashboard would empty the files that the first one is writing."""
    parts = []
    monkeypatch.setattr(server, "sample_engine", lambda: parts.append("engine"))

    def taken(*_, **__):
        raise OSError("Address already in use")

    monkeypatch.setattr(sys, "argv", ["flowcount-web"])
    monkeypatch.setattr(server.socket, "create_server", taken)
    with pytest.raises(SystemExit, match="can't use port 8000"):
        server.main()
    assert not parts


def test_stopping_while_the_model_loads_leaves_earlier_results_alone(
    options, tmp_path, blob_detector
):
    (tmp_path / "web.csv").write_text("yesterday's counts")
    loading = threading.Event()

    def load():
        loading.set()
        time.sleep(0.3)

    blob_detector.load = load
    with TestClient(build_app(engine_for(options("--export-csv web.csv")))):
        assert loading.wait(5)
    assert (tmp_path / "web.csv").read_text() == "yesterday's counts"


def test_an_open_page_does_not_hold_up_the_end(engine):
    tick(engine)
    route = next(r for r in build_app(engine).routes if getattr(r, "path", "") == "/video")

    async def pictures():
        seen = []
        async for part in route.endpoint().body_iterator:
            seen.append(part)
            engine.closing = len(seen) == 2
        return seen

    assert len(asyncio.run(asyncio.wait_for(pictures(), 5))) == 2


def test_the_page_says_so_if_something_could_not_be_saved(options):
    engine = engine_for(options("--export-csv web.csv"))
    engine.tick()

    def disk_is_full():
        raise OSError("No space left on device")

    engine.analytics.exporters[0].close = disk_is_full
    play(engine)
    assert (engine.status(), engine.stats()["error"]) == ("error", "No space left on device")


def test_rows_that_could_not_be_saved_are_not_forgotten_at_the_end(options, monkeypatch):
    engine = engine_for(options("--export-csv web.csv"))
    tick(engine, 10)

    def disk_is_full(*_):
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(CSVExporter, "write_tracks", disk_is_full)
        with pytest.raises(OSError):
            engine.tick()
    play(engine)  # there is room again
    assert engine.stats()["counts"]["in"] == 1
    assert "No space left" in engine.stats()["error"]


def test_a_video_does_not_run_out_while_every_frame_fails(options, blob_detector):
    engine, detect = engine_for(options()), blob_detector.detect

    def broken(frame):
        raise RuntimeError("out of memory")

    tick(engine, 10)
    blob_detector.detect = broken
    for _ in range(100):  # twice as many as the video has frames
        with pytest.raises(RuntimeError):
            engine.tick()
    blob_detector.detect = detect
    engine.tick()
    assert engine.stats()["frame"] == 11  # it goes on where it was
    play(engine)
    counts = engine.stats()["counts"]
    assert (engine.stats()["frame"], counts["in"], counts["out"]) == (50, 1, 1)


def test_a_camera_sets_the_pace_itself(camera):
    ticks = []
    camera.tick = lambda: ticks.append(1)
    camera.start()
    time.sleep(0.4)
    camera.stop()
    assert len(ticks) > 0.4 * camera.source.fps * 3  # so there is time to catch up


def test_the_dashboard_never_overwrites_the_input_video(options, road_video):
    before = road_video.read_bytes()
    with pytest.raises(ValueError, match="is the input video itself"):
        engine_for(options("--export-csv road.mp4"))
    assert road_video.read_bytes() == before


def test_a_stay_is_not_lost_when_its_zone_is_moved(camera, tmp_path):
    camera.open_exporters = lambda: [SQLiteExporter(tmp_path / "web.db")]
    corners = ((0, 0), (320, 0), (320, 240), (0, 240))
    camera.layout = Layout((320, 240), zones=[ZoneSpec("bay", corners)])
    parked = Detection([100, 100, 160, 140], "truck", 0.9)
    camera.detector = SimpleNamespace(detect=lambda frame: [parked])
    tick(camera, 50)
    camera.change_layout(Layout((320, 240), zones=[ZoneSpec("bay", (*corners[:3], (5, 240)))]))
    tick(camera)
    kinds = sqlite3.connect(tmp_path / "web.db").execute("SELECT kind FROM events").fetchall()
    assert kinds.count(("zone_exit",)) == 1


def test_half_a_video_does_not_pass_for_a_whole_one(options):
    engine = engine_for(options())
    engine.duration = 10.0  # its header says 10 seconds, but there are only 2
    play(engine)
    assert engine.stats()["error"] == "road.mp4 ended after 2 s of 10 s; it may be damaged"
