"""The whole command, from options to saved files, on a small drawn video."""

import csv
import io
import json
import os
import signal
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from flowcount import cli, sample
from flowcount import options as shared
from flowcount.analytics import AlertWebhook, CSVExporter, LineStrip
from flowcount.cli import main, parse_points
from flowcount.config import AppConfig
from flowcount.layout import Layout, LineSpec, ZoneSpec
from flowcount.video_source import VideoFileSource, VideoSource, create_video_source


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


def flowcount(command):
    return main(command.split())


def test_totals_are_printed(road_video, capsys):
    """Without any options it counts across the middle: one car each way."""
    assert flowcount("--input road.mp4") == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["middle", "in", "out"] in lines
    assert ["car", "1", "1"] in lines
    assert ["total", "1", "1"] in lines


def test_wrong_way_and_zone_visits_are_in_the_summary(road_video, capsys):
    flowcount(
        "--input road.mp4 --count-line 0,120,320,120 --expect-direction in "
        "--zone 40,50,120,50,120,190,40,190 --dwell 0.5"
    )
    out = capsys.readouterr().out
    assert "wrong way               1" in out
    assert "zone1                     1 visit, longest 1 s" in out


def test_layout_from_the_dashboard_can_be_used(road_video, tmp_path, capsys):
    (tmp_path / "junction.yaml").write_text(
        "frame: [640, 480]\nlines: [{name: left lane, points: [[0, 240], [300, 240]]}]\n"
    )
    flowcount("--input road.mp4 --layout junction.yaml")
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["left", "lane", "in", "out"] in lines and ["total", "1", "0"] in lines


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
    names = ["seen.mp4", "t.csv", "t_events.csv", "t.db", "heat.png", "strip.jpg"]
    assert {f"out/{name}" for name in names} < {*saved}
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


@pytest.mark.parametrize("flag", ["--output", "--export-csv", "--export-db", "--heatmap"])
def test_never_overwrites_the_input_video(road_video, capsys, flag):
    before = road_video.read_bytes()
    assert flowcount(f"--input road.mp4 {flag} ./road.mp4") == 1
    assert "is the input video itself" in capsys.readouterr().err
    assert road_video.read_bytes() == before


def test_a_model_that_wont_load_leaves_earlier_results_alone(
    road_video, tmp_path, blob_detector, capsys
):
    (tmp_path / "earlier.csv").write_text("yesterday's counts")

    def load():
        raise RuntimeError("no such model")

    blob_detector.load = load
    assert flowcount("--input road.mp4 --export-csv earlier.csv") == 1
    assert capsys.readouterr().err == "flowcount: no such model\n"
    assert (tmp_path / "earlier.csv").read_text() == "yesterday's counts"


def test_ctrl_c_also_stops_a_loop_over_many_videos(road_video, tmp_path):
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
    assert "total                   0      0" in ended.stdout


def test_a_file_that_is_no_database_is_left_alone(road_video, tmp_path, capsys):
    for name in ("notes.txt", "earlier.csv"):
        (tmp_path / name).write_text("something else")
    assert flowcount("--input road.mp4 --export-csv earlier.csv --export-db notes.txt") == 1
    assert capsys.readouterr().err == "flowcount: file is not a database\n"
    for name in ("notes.txt", "earlier.csv"):
        assert (tmp_path / name).read_text() == "something else"


def test_the_totals_survive_a_picture_that_cannot_be_saved(road_video, monkeypatch, capsys):
    def disk_is_full(*_):
        raise OSError("no space left")

    monkeypatch.setattr(cli, "save_picture", disk_is_full)
    assert flowcount("--input road.mp4 --strip strip.jpg") == 1
    printed = capsys.readouterr()
    assert "total                   1      1" in printed.out
    assert printed.err == "flowcount: no space left\n"


def test_no_vehicles_means_no_heatmap_and_that_is_said(road_video, blob_detector, tmp_path, capsys):
    (tmp_path / "heat.jpg").write_text("yesterday's")
    blob_detector.detect = lambda frame: []
    assert flowcount("--input road.mp4 --heatmap heat.jpg") == 0
    printed = capsys.readouterr().out
    assert "No heatmap saved, because no vehicle was seen" in printed
    assert "Saved heat.jpg" not in printed


def test_a_typo_in_a_line_leaves_earlier_results_alone(road_video, tmp_path):
    for name in ("earlier.mp4", "earlier.csv"):
        (tmp_path / name).write_text("yesterday's work")
    outputs = "--output earlier.mp4 --export-csv earlier.csv"
    assert flowcount(f"--input road.mp4 --count-line 1,2,3 {outputs}") == 1
    for name in ("earlier.mp4", "earlier.csv"):
        assert (tmp_path / name).read_text() == "yesterday's work"


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_being_stopped_still_saves_and_reports(road_video, blob_detector, capsys, name):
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
    assert "total                   1      1" in printed.out
    assert "damaged" not in printed.err  # we stopped it; the video is fine
    assert cv2.VideoCapture("part.mp4").get(cv2.CAP_PROP_FRAME_COUNT) == 39


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("--input nope.mp4", "no such video: nope.mp4"),
        ("--input road.mp4 --count-line 1,2,x,4", "'x' in '1,2,x,4' is not a number"),
        ("--input road.mp4 --count-line 1,2,3", "should be pairs of x,y"),
        ("--input road.mp4 --count-line 900,0,900,240", "line1 is outside the 320x240 frame"),
        ("--input road.mp4 --zone 1,2,3,4", "zone1 needs at least 3 points, got 2"),
        ("--input road.mp4 --layout nope.yaml", "no such layout file: nope.yaml"),
        (
            "--input road.mp4 --layout empty.yaml",
            "nothing to count: the layout has no lines and no zones",
        ),
        ("--input road.mp4 --config nope.yaml", "no such config file: nope.yaml"),
        ("--input road.mp4 --output video", "cannot write video to video"),
        ("--input road.mp4 --heatmap heat", "cannot write a picture to heat"),
        ("--input road.mp4 --strip strip.gif", "cannot write a picture to strip.gif"),
        ("--input road.mp4 --zone 0,0,9,0,9,9 --strip s.jpg", "--strip needs a counting line"),
        ("--input road.mp4 --record-alerts clips", "--record-alerts needs something to alert on"),
        ("--input road.mp4 --alert-webhook https://a.example", "--alert-webhook needs something"),
        (
            "--input road.mp4 --zone 0,0,9,0,9,9 --stalled --alert-webhook a.example",
            "cannot send alerts to 'a.example'",
        ),
    ],
)
def test_mistakes_get_one_clear_line(road_video, tmp_path, capsys, options, message):
    (tmp_path / "empty.yaml").write_text("frame: [320, 240]")
    assert flowcount(options) == 1
    out, err = capsys.readouterr()
    assert message in err and err.count("\n") == 1 and "Traceback" not in err
    assert out == ""  # nobody had to wait for the end of the video to hear it


@pytest.mark.parametrize(
    "options",
    ["--dwell 5", "--stalled", "--intrusion", "--expect-direction in", "--detect-every 0"],
)
def test_options_that_would_do_nothing_are_refused(options, capsys):
    with pytest.raises(SystemExit) as stop:
        flowcount(f"--input road.mp4 {options}")
    assert stop.value.code == 2


def test_a_camera_outage_does_not_end_the_count(monkeypatch, capsys):
    class Camera(VideoSource):
        name, width, height, fps, is_live = "front door", 320, 240, 25, True
        reads = 0

        def read(self):
            self.reads += 1
            self.timestamp += 0.04
            if self.reads in (20, 21):
                return False, None  # it drops out...
            if self.reads > 45:
                raise KeyboardInterrupt  # ...and later someone presses Ctrl+C
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(frame, (100, 5 * self.reads), (140, 5 * self.reads + 28), (255,) * 3, -1)
            return True, frame

        def release(self):
            pass

    monkeypatch.setattr(shared, "create_video_source", lambda *_, **__: Camera())
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    assert flowcount("--input 0") == 0
    assert "total                   1      0" in capsys.readouterr().out


def test_window_needs_a_screen(monkeypatch):
    assert not cli.Window.is_possible()  # see the workplace fixture
    monkeypatch.setitem(os.environ, "DISPLAY", ":0")
    assert cli.Window.is_possible()


def test_a_damaged_video_is_reported(road_video, monkeypatch, caplog):
    video = create_video_source("road.mp4")
    video.total_frames = 500
    monkeypatch.setattr(shared, "create_video_source", lambda *_, **__: video)
    flowcount("--input road.mp4")
    assert "road.mp4 ended after 2 s of 20 s; it may be damaged" in caplog.text


def test_a_screen_recording_with_few_frames_is_not_damaged(road_video, monkeypatch, caplog):
    video, read = create_video_source("road.mp4"), VideoFileSource.read

    def every_fifth_frame(self):
        for _ in range(4):
            read(self)
        return read(self)

    monkeypatch.setattr(VideoFileSource, "read", every_fifth_frame)
    monkeypatch.setattr(shared, "create_video_source", lambda *_, **__: video)
    flowcount("--input road.mp4")
    assert "damaged" not in caplog.text


def test_a_long_stay_is_reported_and_exported(road_video, caplog):
    zone = "--zone 40,50,120,50,120,190,40,190"
    flowcount(f"--input road.mp4 {zone} --dwell 0.5 --export-csv t.csv")
    with open("t_events.csv", newline="") as file:
        assert [r["where"] for r in csv.DictReader(file) if r["kind"] == "dwell"] == ["zone1"]
    assert "car 1 has been in zone1 for" in caplog.text


def test_flags_add_to_the_layout_file(road_video, tmp_path, capsys):
    (tmp_path / "junction.yaml").write_text(
        "frame: [320, 240]\nlines: [{name: north, points: [[0, 60], [320, 60]]}]\n"
    )
    flowcount("--input road.mp4 --layout junction.yaml --count-line 0,180,320,180")
    out = capsys.readouterr().out
    assert "north" in out and "line1" in out


def test_lines_drawn_for_a_video_are_used_unless_others_are_given(road_video, tmp_path, capsys):
    (tmp_path / "road.layout.yaml").write_text(
        "frame: [320, 240]\nlines: [{name: north, points: [[0, 60], [320, 60]]}]\n"
    )
    flowcount("--input road.mp4")
    assert "north" in capsys.readouterr().out
    flowcount("--input road.mp4 --count-line 0,180,320,180")
    out = capsys.readouterr().out
    assert "north" not in out and "line1" in out


def test_the_sample_clip_has_lines_of_its_own(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_detector", lambda *_: sample.RecordedBoxes())
    monkeypatch.setattr(sample.RecordedBoxes, "load", lambda self: None, raising=False)
    flowcount("--input sample")
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["eastbound", "in", "out"] in lines and ["total", "35", "0"] in lines
    assert ["shoulder", "1", "visit,", "longest", "45", "s"] in lines


def test_detect_every_runs_yolo_less_often(road_video, blob_detector):
    detect, seen = blob_detector.detect, []
    blob_detector.detect = lambda frame: seen.append(frame) or detect(frame)
    flowcount("--input road.mp4 --detect-every 2")
    assert len(seen) == 25  # of 50 frames


def test_many_lines_share_the_height_of_one_strip():
    lines = [LineSpec(f"line{i}", ((0, i), (320, i))) for i in range(10)]
    zone = ZoneSpec("bay", ((0, 0), (9, 0), (9, 9)))
    args = cli.parse_arguments(["--input", "road.mp4", "--strip", "strip.png"])
    config = AppConfig.from_dict({"tracker": {"max_age": 99}})
    analytics = cli.build_analytics(args, config, None, Layout((320, 240), lines, [zone]))
    strips = [a for a in analytics.analyzers if isinstance(a, LineStrip)]
    assert [strip.room for strip in strips] == [30 * strip.frames_per_row for strip in strips]
    assert analytics.analyzers[0].grace_frames == 99  # as long as the tracker remembers


def test_the_strip_shows_every_line(road_video):
    lines = "--count-line 0,60,320,60 --count-line 0,180,320,180"
    flowcount(f"--input road.mp4 {lines} --strip strip.png")
    assert cv2.imread("strip.png").shape[0] == 2 * (LineStrip.MARGIN + LineStrip.HEIGHT)


def test_record_alerts_saves_only_the_alerts(road_video, tmp_path):
    line = "--count-line 0,120,320,120 --expect-direction in"
    flowcount(f"--input road.mp4 {line} --record-alerts clips")
    (clip,) = (tmp_path / "clips").iterdir()
    assert "wrong_way" in clip.name


def test_clips_have_the_right_length_and_everything_drawn_on_them(road_video, tmp_path):
    (tmp_path / "config.yaml").write_text(
        "video: {clip_seconds_before: 0.2, clip_seconds_after: 0.4}"
    )
    flowcount("--input road.mp4 --record-events clips")
    (path,) = (tmp_path / "clips").iterdir()
    clip = cv2.VideoCapture(str(path))
    assert 15 <= clip.get(cv2.CAP_PROP_FRAME_COUNT) <= 17  # 25 fps: 5 before, 1, 10 after
    picture = clip.read()[1].astype(int)
    assert np.ptp(picture, axis=2).max() > 100  # the video is gray, the counting line yellow


def test_the_output_can_be_set_in_the_config_file(road_video, tmp_path):
    (tmp_path / "config.yaml").write_text("video: {output_path: seen.mp4}")
    flowcount("--input road.mp4")
    assert (tmp_path / "seen.mp4").exists()


def test_live_takes_the_newest_frames_and_leaves_detect_every_alone(road_video, monkeypatch):
    camera, wrapped = create_video_source("road.mp4"), []
    camera.is_live = True

    def nobody_waits(seconds):
        raise KeyboardInterrupt  # the "camera" has stopped, so press Ctrl+C

    monkeypatch.setattr(shared, "create_video_source", lambda *_, **__: camera)
    monkeypatch.setattr(shared, "LatestFrameGrabber", lambda c: wrapped.append(c) or c)
    monkeypatch.setattr(cli, "pick_detect_every", lambda *_: pytest.fail("N was given"))
    monkeypatch.setattr(cli.time, "sleep", nobody_waits)
    assert flowcount("--input 0 --live --detect-every 2") == 0
    assert wrapped == [camera]


def test_live_runs_yolo_as_often_as_it_measured(road_video, blob_detector, monkeypatch):
    camera, detect, seen = create_video_source("road.mp4"), blob_detector.detect, []
    camera.is_live = True
    blob_detector.detect = lambda frame: seen.append(frame) or detect(frame)

    def nobody_waits(seconds):
        raise KeyboardInterrupt  # the "camera" has stopped, so press Ctrl+C

    monkeypatch.setattr(shared, "create_video_source", lambda *_, **__: camera)
    monkeypatch.setattr(shared, "LatestFrameGrabber", lambda camera: camera)
    monkeypatch.setattr(cli, "pick_detect_every", lambda *_: 3)
    monkeypatch.setattr(cli.time, "sleep", nobody_waits)
    assert flowcount("--input 0 --live") == 0
    assert len(seen) == 17  # of 49 frames; the first one was for measuring


def test_fps_limit_is_kept(road_video, tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("video: {fps_limit: 10}")
    pauses = []
    monkeypatch.setattr(cli.time, "sleep", pauses.append)
    flowcount("--input road.mp4")
    assert len(pauses) == 50 and max(pauses) <= 0.1  # as if every frame took no time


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


def test_q_stops_and_still_prints_the_totals(road_video, press, capsys):
    press(*[""] * 9, "q")
    assert flowcount("--input road.mp4") == 0
    out = capsys.readouterr().out
    assert "total" in out and "10 frames in" in out


def test_no_display_means_no_window(road_video, press):
    not_asked_for = press(*[""] * 50)
    flowcount("--input road.mp4 --no-display")
    assert len(list(not_asked_for)) == 50


@pytest.mark.parametrize("flag", ["--trails", "--show-speed"])
def test_flags_for_the_picture_change_it(road_video, flag):
    pictures = []
    for name, options in (("plain", ""), ("marked", flag)):
        flowcount(f"--input road.mp4 --output {name}.mp4 {options}")
        video = cv2.VideoCapture(f"{name}.mp4")
        for _ in range(30):
            picture = video.read()[1].astype(int)
        pictures.append(picture)
    assert np.abs(pictures[0] - pictures[1]).max() > 100


def test_p_pauses_and_s_saves_a_picture(road_video, press, tmp_path, capsys):
    not_asked_for = press("p", "", "", "p", "s", *[""] * 48)
    assert flowcount("--input road.mp4") == 0
    assert "50 frames in" in capsys.readouterr().out
    assert list(not_asked_for) == []  # during the pause it asked three times more
    (picture,) = tmp_path.glob("flowcount_*.jpg")
    assert cv2.imread(str(picture)).shape == (240, 320, 3)


@pytest.mark.parametrize("when", ["write_tracks", "close"])
def test_a_full_disk_costs_the_file_but_not_the_totals(road_video, monkeypatch, capsys, when):
    def disk_is_full(*_):
        raise OSError("No space left on device")

    monkeypatch.setattr(CSVExporter, when, disk_is_full)
    line = "--count-line 0,120,320,120"
    assert flowcount(f"--input road.mp4 {line} --export-csv t.csv --strip strip.png") == 1
    printed = capsys.readouterr()
    assert "total" in printed.out and "Saved strip.png" in printed.out
    assert printed.err.strip().endswith("flowcount: No space left on device")
    if when == "close":
        assert "Saved t.csv" not in printed.out


def test_a_mistake_leaves_the_last_results_alone(road_video, tmp_path):
    (tmp_path / "seen.mp4").write_text("the video from yesterday")
    (tmp_path / "notes.txt").write_text("this is no database, but a rather long line of text" * 9)
    for mistake in ("--count-line 0,50%,100%", "--layout nope.yaml", "--export-db notes.txt"):
        assert flowcount(f"--input road.mp4 --output seen.mp4 {mistake}") == 1
    assert (tmp_path / "seen.mp4").read_text() == "the video from yesterday"


def test_a_closed_terminal_costs_no_pictures(road_video, tmp_path, monkeypatch):
    class Gone(io.StringIO):
        def write(self, text):
            raise OSError("Input/output error")

    monkeypatch.setattr(sys, "stdout", Gone())
    assert flowcount("--input road.mp4 --heatmap heat.png --strip strip.png") == 0
    assert (tmp_path / "heat.png").exists() and (tmp_path / "strip.png").exists()


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="Windows has no SIGHUP")
def test_nohup_still_works(road_video):
    """It ignores the signal that a closing terminal sends, so that the count goes on."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    flowcount("--input road.mp4")
    assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN


def test_a_second_ctrl_c_does_not_interrupt_the_saving(road_video, monkeypatch, capsys):
    report = cli.AnalyticsManager.report

    def impatient(self):
        signal.raise_signal(signal.SIGINT)
        return report(self)

    def detect(frame):
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(cli.AnalyticsManager, "report", impatient)
    monkeypatch.setattr(cli, "build_detector", lambda *_: SimpleNamespace(load=int, detect=detect))
    flowcount("--input road.mp4")
    assert "total                   0      0" in capsys.readouterr().out


def test_a_video_without_a_readable_picture_is_an_error(road_video, monkeypatch, capsys):
    monkeypatch.setattr(VideoFileSource, "read", lambda self: (False, None))
    assert flowcount("--input road.mp4") == 1
    assert "no picture in road.mp4 can be read" in capsys.readouterr().err


@pytest.mark.parametrize("mistake", ["--output notes/seen.mp4", "--record-events notes"])
def test_a_wrong_folder_leaves_the_last_results_alone(road_video, tmp_path, mistake):
    (tmp_path / "notes").write_text("a file, not a folder")
    (tmp_path / "earlier.csv").write_text("yesterday's counts")
    assert flowcount(f"--input road.mp4 --export-csv earlier.csv {mistake}") == 1
    assert (tmp_path / "earlier.csv").read_text() == "yesterday's counts"


@pytest.mark.parametrize(
    ("options", "seconds"),
    [
        ("", (None, None, None)),
        ("--stalled", (None, cli.STALLED_AFTER_S, None)),
        ("--intrusion --dwell 60", (60, None, cli.INTRUSION_AFTER_S)),
        ("--stalled 30 --intrusion 3", (None, 30, 3)),
    ],
)
def test_alerts_go_for_every_zone_on_the_command_line(road_video, options, seconds):
    zones = "--zone 0,0,9,0,9,9 --zone 50%,0,100%,0,100%,50%"
    args = cli.parse_arguments(f"--input road.mp4 {zones} {options}".split())
    with create_video_source("road.mp4") as source:
        layout = cli.choose_layout(args, source)
    assert [(z.dwell, z.stalled, z.intrusion) for z in layout.zones] == [seconds, seconds]


def test_alerts_are_sent_to_a_web_address(road_video, monkeypatch):
    sent = []
    monkeypatch.setattr(AlertWebhook, "_post", lambda self, request, _: sent.append(request.data))
    zone = "--zone 40,50,120,50,120,190,40,190 --dwell 0.5"
    assert flowcount(f"--input road.mp4 {zone} --alert-webhook https://example.com/hook") == 0
    told = [json.loads(message) for message in sent]
    assert [(t["kind"], t["source"]) for t in told] == [
        ("dwell", "road.mp4"),
        ("dwell_clear", "road.mp4"),
    ]
