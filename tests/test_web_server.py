"""The pages of the dashboard and the flowcount-web command, on the sample clip."""

import asyncio
import signal
import sys
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from flowcount.layout import Layout, LineSpec
from flowcount.web import server
from flowcount.web.engine import sample_engine
from flowcount.web.server import build_app, video_stream


@pytest.fixture
def engine():
    return sample_engine()


@pytest.fixture
def client(engine):
    return TestClient(build_app(engine))  # not in a "with": the thread never starts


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
def test_files_of_the_page(client, path, kind):
    answer = client.get(path)
    assert answer.status_code == 200 and kind in answer.headers["content-type"]


def test_before_the_first_picture(client):
    assert client.get("/api/stats").json()["status"] == "warming"
    assert client.get("/frame.jpg").status_code == 503
    assert client.get("/heatmap.jpg").status_code == 503


def test_pictures(engine, client):
    engine.tick()
    drawn, clean = client.get("/frame.jpg"), client.get("/frame.jpg?clean=true")
    assert drawn.headers["content-type"] == clean.headers["content-type"] == "image/jpeg"
    assert drawn.content[:2] == clean.content[:2] == b"\xff\xd8"
    assert drawn.content != clean.content
    assert client.get("/heatmap.jpg").status_code == 200


def test_counting_runs_while_the_server_does():
    app = build_app()
    with TestClient(app) as client:
        deadline = time.monotonic() + 10
        while client.get("/healthz").json() != {"status": "ok"}:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert client.get("/api/stats").json()["mode"] == "sample"
    assert not app.state.engine._thread.is_alive()


@pytest.mark.parametrize(
    ("status", "code"),
    [("warming", 200), ("ok", 200), ("finished", 200), ("no signal", 503), ("error", 503)],
)
def test_healthz(engine, client, status, code):
    engine.status = lambda: status
    answer = client.get("/healthz")
    assert (answer.status_code, answer.json()) == (code, {"status": status})


def test_websocket_sends_the_same_numbers(engine, client):
    engine.tick()
    with client.websocket_connect("/ws/stats") as socket:
        assert socket.receive_json() == client.get("/api/stats").json()


# The video stream. Read directly, because the test client would wait for its end.


def test_video_stream(engine):
    engine.tick()

    async def read():
        parts = video_stream(engine)
        header, picture = await anext(parts), await anext(parts)
        with pytest.raises(asyncio.TimeoutError):  # nothing new, so nothing is sent
            await asyncio.wait_for(anext(parts), 0.1)
        return header, picture

    header, picture = asyncio.run(read())
    assert header.startswith(b"--frame\r\n")
    assert picture.startswith(b"\xff\xd8")
    assert picture.endswith(header)  # Chrome shows a picture only when the next one is announced


def test_video_stream_ends_on_shutdown(engine):
    engine.tick()

    async def read():
        parts = []
        async for part in video_stream(engine):
            parts.append(part)
            engine.closing = len(parts) == 2
        return parts

    assert len(asyncio.run(asyncio.wait_for(read(), 5))) == 2


def test_content_type_of_the_stream(engine, client):
    engine.closing = True  # so that the stream ends at once
    answer = client.get("/video")
    assert answer.headers["content-type"] == "multipart/x-mixed-replace; boundary=frame"


# Editing the layout


def test_layout_is_scaled_and_saved(engine, client, tmp_path):
    engine.layout_file = tmp_path / "layouts" / "junction.yaml"
    before = client.get("/api/stats").json()["layout_version"]
    small = {"frame": [640, 360], "lines": [{"name": "a", "points": [[320, 0], [320, 360]]}]}
    answer = client.put("/api/layout", json=small).json()
    assert answer["frame"] == [1280, 720]
    assert answer["lines"][0]["points"] == [[640, 0], [640, 720]]
    assert answer["saved_in"] == str(engine.layout_file)
    assert Layout.load(engine.layout_file).lines == [LineSpec("a", ((640, 0), (640, 720)))]
    assert client.get("/api/stats").json()["layout_version"] == before + 1  # for open pages


def test_wrong_layout(client):
    before = client.get("/api/layout").json()
    bad = {"frame": [1280, 720], "lines": [{"name": "a", "points": [[5, 5]]}]}
    answer = client.put("/api/layout", json=bad)
    assert answer.status_code == 422
    assert answer.json()["detail"] == "a needs exactly 2 points, got 1"
    assert client.get("/api/layout").json() == before


def test_layout_that_cannot_be_saved(engine, client, tmp_path):
    (tmp_path / "notes").write_text("a file, not a folder")
    engine.layout_file = tmp_path / "notes" / "junction.yaml"
    before = client.get("/api/layout").json()
    answer = client.put("/api/layout", json={"frame": [1280, 720], "zones": []})
    assert answer.status_code == 500 and "could not save the layout" in answer.json()["detail"]
    assert client.get("/api/layout").json() == before


# Who may look


def test_other_websites_are_refused(engine):
    app = build_app(engine, allowed_hosts=["127.0.0.1", "localhost"])
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert client.get("/api/stats").status_code == 200
    assert TestClient(app, base_url="http://evil.example").get("/api/stats").status_code == 400

    address = "ws://127.0.0.1:8000/ws/stats"
    with client.websocket_connect(address, headers={"origin": "http://127.0.0.1:8000"}) as socket:
        assert socket.receive_json()["status"] == "warming"
    with client.websocket_connect(address) as socket:  # a program, not a website
        assert socket.receive_json()["status"] == "warming"
    for website in ("https://evil.example", "null"):
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(address, headers={"origin": website}),
        ):
            pass


# The command


@pytest.fixture
def started(monkeypatch):
    """Run the flowcount-web command, up to where it would start serving; returns the app."""

    def start(options=""):
        served = []
        monkeypatch.setattr(sys, "argv", ["flowcount-web", *options.split()])
        monkeypatch.setattr("uvicorn.Server.run", lambda self, **_: served.append(self))
        monkeypatch.setattr(server.socket, "create_server", lambda *_, **__: None)
        monkeypatch.setattr(server.signal, "signal", lambda *_: None)
        server.main()
        return served[0].config.app

    return start


def test_default_host_is_private(started):
    app = started()
    assert TestClient(app, base_url="http://127.0.0.1:8000").get("/").status_code == 200
    assert TestClient(app, base_url="http://evil.example").get("/").status_code == 400


def test_host_for_the_network(started):
    client = TestClient(started("--host 0.0.0.0"), base_url="http://192.168.1.50:8000")
    assert client.get("/").status_code == 200
    origin = {"origin": "http://192.168.1.50:8000"}
    with client.websocket_connect("ws://192.168.1.50:8000/ws/stats", headers=origin) as socket:
        assert socket.receive_json()["mode"] == "sample"


def test_read_only(started):
    client = TestClient(started("--read-only"), base_url="http://localhost")
    layout = client.get("/api/layout").json()
    assert layout["read_only"] is True
    assert client.put("/api/layout", json=layout).status_code == 403


def test_ctrl_c_ends_the_streams(engine):
    program = server.Server(uvicorn.Config(None), engine)
    program.handle_exit(signal.SIGINT, None)
    assert engine.closing and program.should_exit


def test_missing_video(started):
    with pytest.raises(SystemExit, match="flowcount-web: no such video: nope.mp4"):
        started("--input nope.mp4")


@pytest.mark.parametrize("option", ["--export-csv t.csv", "--live", "--model yolo11s.pt"])
def test_options_that_need_a_video(option, capsys):
    with pytest.raises(SystemExit):
        server.parse_arguments(option.split())
    assert f"{option.split()[0]} needs --input" in capsys.readouterr().err


def test_port_in_use(monkeypatch):
    """No engine is made then, because two dashboards would write to the same files."""
    engines = []
    monkeypatch.setattr(server, "sample_engine", lambda: engines.append("engine"))

    def taken(*_, **__):
        raise OSError("Address already in use")

    monkeypatch.setattr(sys, "argv", ["flowcount-web"])
    monkeypatch.setattr(server.socket, "create_server", taken)
    with pytest.raises(SystemExit, match="can't use port 8000"):
        server.main()
    assert not engines
