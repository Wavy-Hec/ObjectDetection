"""The options that the command line and the dashboard share."""

import argparse
import inspect
import time
from types import SimpleNamespace

import numpy as np
import pytest

from flowcount import options
from flowcount.config import AppConfig
from flowcount.detector import ObjectDetector
from flowcount.layout import Layout
from flowcount.options import (
    add_shared_arguments,
    build_detector,
    build_tracker,
    ended_early,
    layout_file,
    measure_detect_every,
    resolve_classes,
    resolve_config,
)
from flowcount.presets import PRESETS
from flowcount.tracker import Tracker


@pytest.fixture
def parse(tmp_path):
    """Parse options together with a config file that has the given text."""

    def _parse(flags="", config=""):
        path = tmp_path / "config.yaml"
        path.write_text(config)
        parser = argparse.ArgumentParser()
        add_shared_arguments(parser)
        args = parser.parse_args([*flags.split(), "--config", str(path)])
        return args, resolve_config(args)

    return _parse


# Settings


def test_options_win_over_the_config_file(parse):
    _, config = parse(
        "--model a.pt --confidence 0 --imgsz 960 --device cpu "
        "--max-age 90 --min-hits 5 --iou-threshold 0.2",
        "detector: {confidence_threshold: 0.5, nms_iou: 0.6}",
    )
    expected = AppConfig.from_dict(
        {
            "detector": {
                "model_name": "a.pt",
                "confidence_threshold": 0,
                "image_size": 960,
                "device": "cpu",
                "nms_iou": 0.6,  # has no option, so it comes from the file
            },
            "tracker": {"max_age": 90, "min_hits": 5, "iou_threshold": 0.2},
        }
    )
    assert config == expected


def test_impossible_value(parse):
    with pytest.raises(ValueError, match="confidence_threshold should be a number from 0 to 1"):
        parse("--confidence 35")


def test_detector_gets_the_settings(parse):
    args, config = parse(
        "--classes car",
        "detector: {model_name: a.pt, device: cpu, min_box_size: 9, nms_iou: 0.6, "
        "confidence_threshold: 0.4, image_size: 960, use_half: false}",
    )
    detector = build_detector(args, config)
    expected = {"model_name": "a.pt", "device": "cpu", "min_box_size": 9, "nms_iou": 0.6}
    expected |= {"conf_threshold": 0.4, "img_size": 960, "target_classes": {"car"}}
    expected |= {"_use_half": False}
    assert {name: getattr(detector, name) for name in expected} == expected


def test_segmentation_model(parse):
    args, config = parse()
    args.segmentation = True
    assert build_detector(args, config).model_name == "yolo11n-seg.pt"


def test_tracker_gets_the_settings():
    settings = {"max_age": 9, "min_hits": 7, "iou_threshold": 0.5, "class_aware": False}
    settings |= {"track_high_thresh": 0.6, "track_low_thresh": 0.2, "output_coast": 4}
    config = AppConfig.from_dict({"tracker": {**settings, "lookalikes": ["cat", "Dog"]}})
    tracker = build_tracker(config)
    assert {name: getattr(tracker, name) for name in settings} == settings
    assert tracker.lookalikes == {"cat", "dog"}


def test_python_defaults_match_the_config():
    """Tracker() and ObjectDetector() count like the commands do."""
    given = {**vars(AppConfig().tracker), "lookalikes": tuple(AppConfig().tracker.lookalikes)}
    assert given == {n: p.default for n, p in inspect.signature(Tracker).parameters.items()}
    names = {"confidence_threshold": "conf_threshold", "image_size": "img_size"}
    parameters = inspect.signature(ObjectDetector).parameters
    for name, value in vars(AppConfig().detector).items():
        assert parameters[names.get(name, name)].default == value, name


# Classes


@pytest.mark.parametrize(
    ("flags", "config", "expected"),
    [
        ("", "", set(PRESETS["traffic"])),
        ("", "detector: {target_classes: [dog]}", {"dog"}),
        ("", "detector: {target_classes: [Car, BUS]}", {"car", "bus"}),
        ("--preset tools", "detector: {target_classes: [dog]}", set(PRESETS["tools"])),
        ("--preset none", "detector: {target_classes: [dog]}", None),
        ("--preset tools --classes car bus", "", {"car", "bus"}),
        ("--classes Car, Bus", "", {"car", "bus"}),
        ("--classes car,bus,", "", {"car", "bus"}),
    ],
)
def test_which_classes_win(parse, flags, config, expected):
    assert resolve_classes(*parse(flags, config)) == expected


@pytest.mark.parametrize(
    ("flags", "config"),
    [("--classes cars", ""), ("", "detector: {target_classes: [cars]}")],
)
def test_typo_in_a_class(parse, flags, config):
    with pytest.raises(ValueError, match=r"unknown class 'cars', did you mean 'car'\?"):
        resolve_classes(*parse(flags, config))


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ("--classes forklift", {"forklift"}),  # not similar to any class
        ("--classes cars --model yolov8x-worldv2.pt", {"cars"}),  # knows any word
    ],
)
def test_unknown_class_that_is_no_typo(parse, flags, expected):
    assert resolve_classes(*parse(flags)) == expected


def test_strict_classes_only_when_asked(parse):
    assert not build_detector(*parse("--model mytraffic.pt")).strict_classes
    detector = build_detector(*parse("--model mytraffic.pt --classes tram"))
    assert detector.strict_classes and detector.model_name == "mytraffic.pt"


# Videos and cameras


def test_webcam_gets_the_settings(parse, monkeypatch):
    args, config = parse("", "video: {webcam_width: 640, webcam_height: 480, webcam_fps: 15}")
    args.input, asked = "0", {}
    monkeypatch.setattr(options, "create_video_source", lambda source, **given: asked.update(given))
    options.open_source(args, config)
    assert asked == {"webcam_width": 640, "webcam_height": 480, "webcam_fps": 15}


def test_live_with_a_video_file(parse, road_video, caplog):
    args, config = parse("--live")
    args.input = str(road_video)
    with options.open_source(args, config) as source:
        assert not source.is_live
    assert "--live is for cameras" in caplog.text


@pytest.mark.parametrize(("seconds", "every"), [(0.0, 1), (0.045, 2), (0.15, 3)])
def test_live_measures_the_detector(seconds, every):
    class SlowDetector:
        is_loaded = False

        def detect(self, frame):
            time.sleep(seconds if self.is_loaded else 0.3)  # loading the model isn't timed
            self.is_loaded = True

    assert measure_detect_every(SlowDetector(), np.zeros((4, 4, 3)), fps=30) == every


@pytest.mark.parametrize(
    ("last_frame_at", "total_frames", "message"),
    [
        (9.96, 250, None),
        (8.96, 250, None),  # 9 s with its last frame
        (8.90, 250, "road.mp4 ended after 9 s of 10 s; it may be damaged"),
        (9.96, 0, None),  # a file that doesn't give its length
    ],
)
def test_ended_early(last_frame_at, total_frames, message):
    source = SimpleNamespace(
        name="road.mp4", fps=25, timestamp=last_frame_at, total_frames=total_frames
    )
    assert ended_early(source) == message


@pytest.mark.parametrize(
    ("name", "is_live", "file"),
    [
        ("traffic.mp4", False, "traffic.layout.yaml"),
        ("webcam 0", True, "webcam_0.layout.yaml"),
        ("rtsp://192.168.1.20:554/stream", True, "192.168.1.20_554_stream.layout.yaml"),
        (f"traffic?key={'0' * 300}", True, f"traffic_key_{'0' * 138}.layout.yaml"),
        ("a" + "ö" * 200, True, f"a{'ö' * 74}.layout.yaml"),  # an ö has two bytes
    ],
)
def test_name_of_the_layout_file(name, is_live, file):
    assert str(layout_file(SimpleNamespace(name=name, is_live=is_live))) == file


def test_lines_for_a_long_address_can_be_saved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = layout_file(SimpleNamespace(name=f"https://example.com/{'0' * 300}", is_live=True))
    Layout.across_the_middle(640, 360).save(file)
    assert Layout.load(file).lines
