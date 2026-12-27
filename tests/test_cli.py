"""The whole command, from options to saved files, on a small drawn video."""

import csv
import io
import json
import signal
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from helpers import disk_is_full

from flowcount import __version__, cli, options
from flowcount.analytics import AlertWebhook, CSVExporter, LineStrip
from flowcount.cli import main, parse_points
from flowcount.config import AppConfig
from flowcount.layout import Layout
from flowcount.video_source import VideoFileSource, VideoSource, create_video_source

ZONE = "--zone 40,50,120,50,120,190,40,190"  # around the car on the left


@pytest.fixture(autouse=True)
def workplace(tmp_path, monkeypatch, blob_detector):
    """Run in an empty folder, with no screen, and with the blob detector for YOLO."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(cli, "build_detector", lambda *_: blob_detector)
    monkeypatch.setattr(cli, "end_by", lambda signum: None)  # it would end pytest
    names = [name for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)]
    before = {name: signal.getsignal(getattr(signal, name)) for name in names}
    yield
    for name, handler in before.items():
        signal.signal(getattr(signal, name), handler)


@pytest.fixture
def seen_by_yolo(blob_detector):
    """The frames that the detector was given."""
    detect, frames = blob_detector.detect, []

    def detect_and_remember(frame):
        frames.append(frame)
        return detect(frame)

    blob_detector.detect = detect_and_remember
    return frames


def flowcount(command):
    return main(command.split())


def table(text):
    """The printed lines, split into words."""
    return [line.split() for line in text.splitlines()]


def use_source(monkeypatch, source):
    """Open this source for any --input."""
    monkeypatch.setattr(options, "create_video_source", lambda *_, **__: source)


def test_totals(road_video, capsys):
    """Without any options it counts across the middle: one car each way."""
    assert flowcount("--input road.mp4") == 0
    printed = table(capsys.readouterr().out)
    assert ["middle", "in", "out"] in printed
    assert ["car", "1", "1"] in printed
    assert ["total", "1", "1"] in printed


def test_wrong_way_and_zone_in_summary(road_video, capsys):
    line = "--count-line 0,120,320,120 --expect-direction in"
    flowcount(f"--input road.mp4 {line} {ZONE} --dwell 0.5")
    printed = table(capsys.readouterr().out)
    assert ["wrong", "way", "1"] in printed
    assert ["zone1", "1", "visit,", "longest", "1", "s"] in printed


def test_detect_every(road_video, seen_by_yolo):
    flowcount("--input road.mp4 --detect-every 2")
    assert len(seen_by_yolo) == 25  # of 50 frames


def test_alerts_reach_csv_log_and_webhook(road_video, monkeypatch, caplog):
    sent = []
    monkeypatch.setattr(AlertWebhook, "_post", lambda self, request: sent.append(request.data))
    outputs = "--export-csv t.csv --alert-webhook https://example.com/hook"
    assert flowcount(f"--input road.mp4 {ZONE} --dwell 0.5 {outputs}") == 0
    with open("t_events.csv", newline="") as file:
        assert [r["where"] for r in csv.DictReader(file) if r["kind"] == "dwell"] == ["zone1"]
    assert "car 1 has been in zone1 for" in caplog.text
    messages = [json.loads(data) for data in sent]
    assert [m["kind"] for m in messages] == ["dwell", "dwell_clear"]
    assert {m["source"] for m in messages} == {"road.mp4"}


@pytest.mark.parametrize(
    ("text", "points"),
    [
        ("0,60,320,60", [[0, 60], [320, 60]]),
        ("0,25%,100%,25%", [[0, 60], [320, 60]]),
        (" 50% , 0 , 160 , 100% ", [[160, 0], [160, 240]]),
    ],
)
def test_points_in_pixels_or_percent(text, points):
    assert parse_points(text, 320, 240) == points


def test_layout_file_is_scaled(road_video, tmp_path, capsys):
    (tmp_path / "junction.yaml").write_text(
        "frame: [640, 480]\nlines: [{name: left lane, points: [[0, 240], [300, 240]]}]\n"
    )
    flowcount("--input road.mp4 --layout junction.yaml")
    printed = table(capsys.readouterr().out)
    assert ["left", "lane", "in", "out"] in printed and ["total", "1", "0"] in printed


@pytest.mark.parametrize(
    ("file", "flags", "names"),
    [
        ("junction.yaml", "--layout junction.yaml --count-line 0,180,320,180", {"north", "line1"}),
        ("road.layout.yaml", "", {"north"}),  # drawn for this video in the dashboard
        ("road.layout.yaml", "--count-line 0,180,320,180", {"line1"}),
    ],
)
def test_which_lines_are_used(road_video, tmp_path, capsys, file, flags, names):
    (tmp_path / file).write_text(
        "frame: [320, 240]\nlines: [{name: north, points: [[0, 60], [320, 60]]}]\n"
    )
    flowcount(f"--input road.mp4 {flags}")
    printed = table(capsys.readouterr().out)
    assert {row[0] for row in printed if row[1:] == ["in", "out"]} == names


def test_layout_drawn_for_a_larger_video(road_video, tmp_path, capsys):
    """A camera can have another resolution now than when its lines were drawn."""
    (tmp_path / "road.layout.yaml").write_text(
        "frame: [640, 480]\nlines: [{name: north, points: [[0, 240], [640, 240]]}]\n"
    )
    flowcount("--input road.mp4")
    assert ["total", "1", "1"] in table(capsys.readouterr().out)


def test_sample_has_its_own_lines():
    args = cli.parse_arguments(["--input", "sample"])
    with options.open_source(args, AppConfig()) as clip:
        layout = cli.choose_layout(args, clip)
    assert [line.name for line in layout.lines] == ["eastbound", "westbound"]


@pytest.mark.parametrize(
    ("flags", "seconds"),
    [
        ("", (None, None, None)),
        ("--stalled", (None, cli.STALLED_AFTER_S, None)),
        ("--intrusion --dwell 60", (60, None, cli.INTRUSION_AFTER_S)),
        ("--stalled 30 --intrusion 3", (None, 30, 3)),
    ],
)
def test_alerts_apply_to_every_zone(flags, seconds):
    zones = "--zone 0,0,9,0,9,9,0,9 --zone 50%,0,100%,0,100%,50%,50%,50% --length 58.5"
    args = cli.parse_arguments(f"--input road.mp4 {zones} {flags}".split())
    layout = cli.choose_layout(args, SimpleNamespace(width=320, height=240))
    assert [(z.dwell, z.stalled, z.intrusion) for z in layout.zones] == [seconds, seconds]
    assert [z.length for z in layout.zones] == [58.5, 58.5]


def test_a_length_for_each_zone():
    zones = "--zone 0,0,9,0,9,9,0,9 --length 72 --zone 50%,0,100%,0,100%,50%,50%,50% --length 36"
    args = cli.parse_arguments(f"--input road.mp4 {zones}".split())
    layout = cli.choose_layout(args, SimpleNamespace(width=320, height=240))
    assert [zone.length for zone in layout.zones] == [72, 36]


def test_zones_remember_as_long_as_the_tracker():
    zone = {"points": [[0, 0], [9, 0], [9, 9]]}
    layout = Layout.from_dict({"frame": [320, 240], "zones": [zone]})
    config = AppConfig.from_dict({"tracker": {"max_age": 99}})
    analytics = cli.build_analytics(
        cli.parse_arguments(["--input", "road.mp4"]), config, None, layout
    )
    assert analytics.analyzers[0].grace_frames == 99


def test_saves_everything_it_says_it_saved(road_video, tmp_path, capsys):
    flowcount(
        "--input road.mp4 --output out/seen.mp4 --export-csv out/t.csv --export-db out/t.db "
        "--heatmap out/heat.png --strip out/strip.jpg --record-events out/clips"
    )
    saved = [
        line.removeprefix("Saved ")
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Saved")
    ]
    for name in ("seen.mp4", "t.csv", "t_events.csv", "t.db", "heat.png", "strip.jpg"):
        assert f"out/{name}" in saved
    assert any(name.startswith("out/clips/") for name in saved)
    assert all((tmp_path / name).stat().st_size > 0 for name in saved)
    assert cv2.VideoCapture("out/seen.mp4").get(cv2.CAP_PROP_FRAME_COUNT) == 50
    assert cv2.imread("out/heat.png").shape == (240, 320, 3)
    with open("out/t_events.csv", newline="") as file:
        ways = sorted(r["direction"] for r in csv.DictReader(file) if r["kind"] == "line_cross")
    assert ways == ["in", "out"]
    db = sqlite3.connect("out/t.db")
    assert db.execute("SELECT count(*) FROM events WHERE kind = 'line_cross'").fetchone() == (2,)
    assert db.execute("SELECT source FROM runs").fetchall() == [("road.mp4",)]
    db.close()


def test_output_from_the_config_file(road_video, tmp_path):
    (tmp_path / "config.yaml").write_text("video: {output_path: seen.mp4}")
    flowcount("--input road.mp4")
    assert (tmp_path / "seen.mp4").exists()


def test_no_heatmap_without_vehicles(road_video, blob_detector, capsys):
    blob_detector.detect = lambda frame: []
    assert flowcount("--input road.mp4 --heatmap heat.jpg") == 0
    printed = capsys.readouterr().out
    assert "No heatmap saved, because no vehicle was seen" in printed
    assert "Saved heat.jpg" not in printed


def test_lines_share_one_strip(road_video, monkeypatch, capsys):
    monkeypatch.setattr(LineStrip, "WIDTH", 40)  # ten frames in a row
    monkeypatch.setattr(cli, "MAX_STRIP_ROWS", 4)
    lines = "--count-line 0,60,320,60 --count-line 0,180,320,180"
    flowcount(f"--input road.mp4 {lines} --strip strip.png")
    assert cv2.imread("strip.png").shape[0] == 4 * (LineStrip.MARGIN + LineStrip.HEIGHT)
    assert "Saved strip.png (it shows the first 1 s)" in capsys.readouterr().out


def test_learn_layout(road_video, monkeypatch, capsys):
    monkeypatch.setattr("flowcount.learning.FEWEST_VEHICLES", 1)
    assert flowcount("--input road.mp4 --learn-layout new/road.yaml") == 0
    printed, log = capsys.readouterr()
    assert "Saved new/road.yaml\nSaved new/road.jpg\n" in printed
    assert "total" not in printed and "crossed" not in log  # it only watches

    assert flowcount("--input road.mp4 --layout new/road.yaml") == 0
    printed = table(capsys.readouterr().out)
    assert ["down", "in", "out"] in printed and ["up", "in", "out"] in printed
    assert printed.count(["total", "1", "0"]) == 2


def test_count_while_learning(road_video, capsys):
    line = "--count-line 0,120,320,120"
    assert flowcount(f"--input road.mp4 {line} --learn-layout road.yaml") == 0
    assert ["total", "1", "1"] in table(capsys.readouterr().out)


def test_learn_layout_with_too_few_vehicles(road_video, tmp_path, capsys):
    assert flowcount("--input road.mp4 --learn-layout road.yaml") == 0
    assert "No line proposed" in capsys.readouterr().out
    assert not (tmp_path / "road.yaml").exists()


@pytest.mark.parametrize("name", ["mine.yaml", "mine.jpg"])
def test_learn_layout_replaces_nothing(road_video, tmp_path, capsys, name):
    (tmp_path / name).write_text("drawn by hand")
    assert flowcount("--input road.mp4 --learn-layout mine.yaml") == 1
    assert f"{name} exists already" in capsys.readouterr().err
    assert (tmp_path / name).read_text() == "drawn by hand"


def test_record_alerts(road_video, tmp_path):
    line = "--count-line 0,120,320,120 --expect-direction in"
    flowcount(f"--input road.mp4 {line} --record-alerts clips")
    (clip,) = (tmp_path / "clips").iterdir()
    assert "wrong_way" in clip.name


def test_length_and_drawing_of_a_clip(road_video, tmp_path):
    (tmp_path / "config.yaml").write_text(
        "video: {clip_seconds_before: 0.2, clip_seconds_after: 0.4}"
    )
    flowcount("--input road.mp4 --record-events clips")
    (path,) = (tmp_path / "clips").iterdir()
    clip = cv2.VideoCapture(str(path))
    assert 15 <= clip.get(cv2.CAP_PROP_FRAME_COUNT) <= 17  # 25 fps: 5 before, 1, 10 after
    picture = clip.read()[1].astype(int)
    assert np.ptp(picture, axis=2).max() > 100  # the video is gray, the counting line yellow


@pytest.mark.parametrize("flag", ["--trails", "--show-speed"])
def test_flags_that_change_the_picture(road_video, flag):
    pictures = []
    for name, flags in (("plain", ""), ("marked", flag)):
        flowcount(f"--input road.mp4 --output {name}.mp4 {flags}")
        video = cv2.VideoCapture(f"{name}.mp4")
        for _ in range(30):
            picture = video.read()[1].astype(int)
        pictures.append(picture)
    assert np.abs(pictures[0] - pictures[1]).max() > 100


@pytest.mark.parametrize("when", ["write_tracks", "close"])
def test_full_disk_during_the_export(road_video, monkeypatch, capsys, when):
    monkeypatch.setattr(CSVExporter, when, disk_is_full)
    line = "--count-line 0,120,320,120"
    assert flowcount(f"--input road.mp4 {line} --export-csv t.csv --strip strip.png") == 1
    printed = capsys.readouterr()
    assert "total" in printed.out and "Saved strip.png" in printed.out
    assert printed.err.strip().endswith("flowcount: No space left on device")
    if when == "close":
        assert "Saved t.csv" not in printed.out


def test_full_disk_at_the_strip(road_video, monkeypatch, capsys):
    monkeypatch.setattr(cli, "save_picture", disk_is_full)
    assert flowcount("--input road.mp4 --strip strip.jpg") == 1
    printed = capsys.readouterr()
    assert ["total", "1", "1"] in table(printed.out)
    assert printed.err == "flowcount: No space left on device\n"


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("--input nope.mp4", "no such video: nope.mp4"),
        ("--input road.mp4 --count-line 1,2,x,4", "'x' in '1,2,x,4' is not a number"),
        ("--input road.mp4 --count-line 1,2,3", "should be pairs of x,y"),
        ("--input road.mp4 --count-line 900,0,900,240", "line1 is outside the 320x240 frame"),
        ("--input road.mp4 --zone 1,2,3,4", "zone1 needs at least 3 points, got 2"),
        ("--input road.mp4 --zone 0,0,9,0,9,9 --length 20", "zone1 needs four corners"),
        ("--input road.mp4 --layout nope.yaml", "no such layout file: nope.yaml"),
        (
            "--input road.mp4 --layout empty.yaml",
            "nothing to count: the layout has no lines and no zones",
        ),
        ("--input road.mp4 --config nope.yaml", "no such config file: nope.yaml"),
        ("--input road.mp4 --output video", "cannot write video to video"),
        ("--input road.mp4 --heatmap heat", "cannot write a picture to heat"),
        ("--input road.mp4 --strip strip.gif", "cannot write a picture to strip.gif"),
        ("--input road.mp4 --export-db notes.txt", "file is not a database"),
        ("--input road.mp4 --export-db a.db --export-csv ./a.db", "have the same name"),
        ("--input road.mp4 --heatmap a.jpg --learn-layout a.yaml", "have the same name"),
        ("--input road.mp4 --zone 0,0,9,0,9,9 --strip s.jpg", "--strip needs a counting line"),
        ("--input road.mp4 --record-alerts clips", "--record-alerts needs something to alert on"),
        ("--input road.mp4 --alert-webhook https://a.example", "--alert-webhook needs something"),
    ],
)
def test_mistakes_get_one_clear_line(road_video, tmp_path, capsys, command, message):
    (tmp_path / "empty.yaml").write_text("frame: [320, 240]")
    (tmp_path / "notes.txt").write_text("some text")
    assert flowcount(command) == 1
    out, err = capsys.readouterr()
    assert message in err and err.count("\n") == 1 and "Traceback" not in err
    assert out == ""  # it stopped before counting


@pytest.mark.parametrize(
    "flags",
    [
        "--dwell 5",
        "--stalled",
        "--intrusion",
        "--debris",
        "--length 20",
        "--zone 0,0,9,0,9,9,0,9 --length 20 --length 30",
        "--expect-direction in",
        "--detect-every 0",
        "--stop-after 0",
    ],
)
def test_flags_that_would_do_nothing(flags, capsys):
    with pytest.raises(SystemExit) as stop:
        flowcount(f"--input road.mp4 {flags}")
    assert stop.value.code == 2
    assert len(capsys.readouterr().err.splitlines()) == 2  # the usage and the error


def test_wrong_webhook_address(road_video, tmp_path, capsys):
    (tmp_path / "t.csv").write_text("earlier results")
    outputs = "--export-csv t.csv --alert-webhook https://me:s3cret/hook"
    with pytest.raises(SystemExit):
        flowcount(f"--input road.mp4 {ZONE} --stalled {outputs}")
    error = capsys.readouterr().err
    assert "alerts need an address like" in error and "s3cret" not in error
    assert (tmp_path / "t.csv").read_text() == "earlier results"


@pytest.mark.parametrize("flag", ["--output", "--export-csv", "--export-db", "--heatmap"])
def test_never_overwrites_the_input(road_video, capsys, flag):
    before = road_video.read_bytes()
    assert flowcount(f"--input road.mp4 {flag} ./road.mp4") == 1
    assert "is the input video itself" in capsys.readouterr().err
    assert road_video.read_bytes() == before


@pytest.mark.parametrize(
    "mistake",
    [
        "--count-line 0,50%,100%",
        "--layout nope.yaml",
        "--export-db notes.txt",
        "--output notes.txt/seen.mp4",
        "--record-events notes.txt",
    ],
)
def test_mistake_keeps_earlier_results(road_video, tmp_path, mistake):
    earlier = [tmp_path / name for name in ("seen.mp4", "t.csv", "notes.txt")]
    for path in earlier:
        path.write_text("yesterday's counts")
    assert flowcount(f"--input road.mp4 --output seen.mp4 --export-csv t.csv {mistake}") == 1
    assert [path.read_text() for path in earlier] == ["yesterday's counts"] * 3


def test_mistake_leaves_no_empty_video(road_video, tmp_path):
    (tmp_path / "notes.txt").write_text("some text")
    assert flowcount("--input road.mp4 --output new.mp4 --export-db notes.txt") == 1
    assert not (tmp_path / "new.mp4").exists()


def test_model_that_does_not_load(road_video, tmp_path, blob_detector, capsys):
    def load():
        raise RuntimeError("no such model")

    blob_detector.load = load
    (tmp_path / "earlier.csv").write_text("yesterday's counts")
    assert flowcount("--input road.mp4 --export-csv earlier.csv") == 1
    assert capsys.readouterr().err == "flowcount: no such model\n"
    assert (tmp_path / "earlier.csv").read_text() == "yesterday's counts"


def test_damaged_video(road_video, monkeypatch, caplog):
    video = create_video_source("road.mp4")
    video.total_frames = 500
    use_source(monkeypatch, video)
    flowcount("--input road.mp4")
    assert "road.mp4 ended after 2 s of 20 s; it may be damaged" in caplog.text


def test_video_without_a_frame(road_video, monkeypatch, capsys):
    monkeypatch.setattr(VideoFileSource, "read", lambda self: (False, None))
    assert flowcount("--input road.mp4") == 1
    assert "no picture in road.mp4 can be read" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_stopped_by_a_signal(road_video, blob_detector, capsys, name):
    """Ctrl+C sends SIGINT, `kill` sends SIGTERM, and closing the terminal sends SIGHUP."""
    if not hasattr(signal, name):
        pytest.skip("Windows has no SIGHUP")
    detect, seen = blob_detector.detect, []

    def detect_until_killed(frame):
        seen.append(frame)
        if len(seen) == 40:
            signal.raise_signal(getattr(signal, name))
        return detect(frame)

    blob_detector.detect = detect_until_killed
    assert flowcount("--input road.mp4 --output part.mp4 --export-csv part.csv") == 0
    printed = capsys.readouterr()
    assert ["total", "1", "1"] in table(printed.out) and "39 frames in" in printed.out
    assert "damaged" not in printed.err  # the video is fine, it was only stopped
    assert cv2.VideoCapture("part.mp4").get(cv2.CAP_PROP_FRAME_COUNT) == 39


@pytest.mark.parametrize(("presses", "is_saved"), [(2, True), (3, False)])
def test_ctrl_c_again_while_saving(road_video, monkeypatch, capsys, presses, is_saved):
    report = cli.AnalyticsManager.report

    def press_ctrl_c(frame):
        signal.raise_signal(signal.SIGINT)

    def press_again(self):
        for _ in range(presses - 1):
            signal.raise_signal(signal.SIGINT)
        return report(self)

    detector = SimpleNamespace(load=lambda: None, detect=press_ctrl_c)
    monkeypatch.setattr(cli, "build_detector", lambda *_: detector)
    monkeypatch.setattr(cli.AnalyticsManager, "report", press_again)
    flowcount("--input road.mp4")
    assert (["total", "0", "0"] in table(capsys.readouterr().out)) == is_saved


def test_ctrl_c_ends_a_shell_loop(road_video, tmp_path):
    """A shell only leaves its loop if the program inside it was ended by the signal."""
    script = tmp_path / "stopped_halfway.py"
    script.write_text(
        "import signal, sys\n"
        "from flowcount import cli\n"
        "class Detector:\n"
        "    seen = 0\n"
        "    def load(self): pass\n"
        "    def detect(self, frame):\n"
        "        self.seen += 1\n"
        "        if self.seen == 10: signal.raise_signal(signal.SIGINT)\n"
        "        return []\n"
        "cli.build_detector = lambda *_: Detector()\n"
        "sys.exit(cli.main(['--input', 'road.mp4']))\n"
    )
    ended = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=60)
    assert ended.returncode == -signal.SIGINT
    assert ["total", "0", "0"] in table(ended.stdout)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="Windows has no SIGHUP")
def test_nohup(road_video):
    """It starts the program with SIGHUP ignored, so that it survives a closed terminal."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    flowcount("--input road.mp4")
    assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN


def test_closed_terminal(road_video, tmp_path, monkeypatch):
    class ClosedTerminal(io.StringIO):
        def write(self, text):
            raise OSError("Input/output error")

    monkeypatch.setattr(sys, "stdout", ClosedTerminal())
    assert flowcount("--input road.mp4 --heatmap heat.png --strip strip.png") == 0
    assert (tmp_path / "heat.png").exists() and (tmp_path / "strip.png").exists()


def test_stop_after(road_video, seen_by_yolo):
    """The video has 25 frames a second."""
    flowcount("--input road.mp4 --stop-after 0.6")
    assert len(seen_by_yolo) == 15


class FrontDoor(VideoSource):
    """A camera that has pictures at these times only."""

    name, width, height, fps, is_live = "front door", 320, 240, 25, True

    def __init__(self, *times):
        self.times = list(times)

    def read(self):
        if not self.times or time.monotonic() < self.times[0]:
            return False, None
        self.timestamp = float(self.times.pop(0))
        return True, np.zeros((240, 320, 3), dtype=np.uint8)

    def release(self):
        pass


def test_silent_camera(monkeypatch, caplog):
    """A pause of 3 seconds is normal. A minute is an outage, and the camera is asked less often."""
    clock, pauses = SimpleNamespace(now=0.0), []

    def sleep(seconds):
        pauses.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(cli.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(cli.time, "sleep", sleep)
    use_source(monkeypatch, FrontDoor(0, 3, 6, 66, 69, 129))
    assert flowcount("--input 0 --stop-after 150") == 0
    assert clock.now == pytest.approx(150, abs=1)
    assert caplog.text.count("No picture from front door") == 3
    assert pauses.count(cli.LOST_CAMERA_WAIT_S) == pytest.approx(55 + 55 + 16, abs=3)


def test_camera_outage(monkeypatch, capsys):
    class Camera(FrontDoor):
        reads = 0

        def read(self):
            self.reads += 1
            self.timestamp += 0.04
            if self.reads in (20, 21):
                return False, None
            if self.reads > 45:
                raise KeyboardInterrupt  # somebody presses Ctrl+C
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(frame, (100, 5 * self.reads), (140, 5 * self.reads + 28), (255,) * 3, -1)
            return True, frame

    use_source(monkeypatch, Camera())
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    assert flowcount("--input 0") == 0
    assert ["total", "1", "0"] in table(capsys.readouterr().out)


@pytest.mark.parametrize(("flag", "yolo_runs"), [("", 17), ("--detect-every 2", 25)])
def test_live(road_video, seen_by_yolo, monkeypatch, flag, yolo_runs):
    """It takes the newest frame. Without --detect-every it measures how often YOLO can run."""
    camera, wrapped = create_video_source("road.mp4"), []
    camera.is_live = True

    def grab(source):
        wrapped.append(source)
        return source

    def press_ctrl_c(seconds):  # when the "camera" has no more frames
        raise KeyboardInterrupt

    use_source(monkeypatch, camera)
    monkeypatch.setattr(options, "LatestFrameGrabber", grab)
    monkeypatch.setattr(cli, "measure_detect_every", lambda *_: 3)
    monkeypatch.setattr(cli.time, "sleep", press_ctrl_c)
    assert flowcount(f"--input 0 --live {flag}") == 0
    assert (wrapped, len(seen_by_yolo)) == ([camera], yolo_runs)


@pytest.fixture
def press(monkeypatch):
    """Play a window in which somebody presses these keys, one for each time it asks."""

    def _press(*keys):
        monkeypatch.setenv("DISPLAY", ":0")
        for name in ("namedWindow", "imshow", "destroyAllWindows"):
            monkeypatch.setattr(cv2, name, lambda *_: None)
        pressed = iter([ord(key) if key else 255 for key in keys])  # 255: no key
        monkeypatch.setattr(cv2, "waitKey", lambda _: next(pressed))
        return pressed

    return _press


def test_q_quits(road_video, press, capsys):
    press(*[""] * 9, "q")
    assert flowcount("--input road.mp4") == 0
    out = capsys.readouterr().out
    assert "total" in out and "10 frames in" in out


def test_q_quits_without_a_picture(monkeypatch, press):
    use_source(monkeypatch, FrontDoor())
    not_asked_for = press("", "", "q", "")
    assert flowcount("--input 0") == 0
    assert len(list(not_asked_for)) == 1


def test_p_pauses_and_s_saves(road_video, press, tmp_path, capsys):
    not_asked_for = press("p", "", "", "p", "s", *[""] * 48)
    assert flowcount("--input road.mp4") == 0
    assert "50 frames in" in capsys.readouterr().out
    assert list(not_asked_for) == []  # during the pause it asked three times more
    (picture,) = tmp_path.glob("flowcount_*.jpg")
    assert cv2.imread(str(picture)).shape == (240, 320, 3)


def test_no_display(road_video, press):
    not_asked_for = press(*[""] * 50)
    flowcount("--input road.mp4 --no-display")
    assert len(list(not_asked_for)) == 50


def test_no_screen(road_video, monkeypatch, caplog):
    assert flowcount("--input road.mp4") == 0
    assert "No screen found" in caplog.text
    monkeypatch.setenv("DISPLAY", ":0")
    assert cli.Window.is_possible()


def test_fps_limit(road_video, tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("video: {fps_limit: 10}")
    pauses = []
    monkeypatch.setattr(cli.time, "sleep", pauses.append)
    flowcount("--input road.mp4")
    assert len(pauses) == 50 and max(pauses) <= 0.1  # as if every frame took no time


def test_python_m_flowcount():
    command = [sys.executable, "-m", "flowcount", "--version"]
    printed = subprocess.run(command, capture_output=True, text=True, timeout=60).stdout
    assert printed == f"FlowCount {__version__}\n"
