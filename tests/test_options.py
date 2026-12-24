"""The settings that the command line and the dashboard share."""

import argparse
import inspect
import time

import numpy as np
import pytest

from flowcount import options
from flowcount.config import AppConfig
from flowcount.detector import ObjectDetector
from flowcount.options import (
    add_shared_arguments,
    build_detector,
    build_tracker,
    layout_file,
    pick_detect_every,
    resolve_classes,
    resolve_config,
)
from flowcount.presets import PRESETS
from flowcount.tracker import Tracker


@pytest.fixture
def parse(tmp_path):
    """Parse flags against a config file with the given text."""

    def _parse(flags="", config=""):
        path = tmp_path / "config.yaml"
        path.write_text(config)
        parser = argparse.ArgumentParser()
        add_shared_arguments(parser)
        args = parser.parse_args([*flags.split(), "--config", str(path)])
        return args, resolve_config(args)

    return _parse


def test_flags_win_over_the_config_file(parse):
    _, config = parse("--confidence 0.4 --max-age 90", "detector: {image_size: 960}")
    assert config.detector.confidence_threshold == 0.4
    assert config.tracker.max_age == 90
    assert config.detector.image_size == 960  # no flag given, so the file's value


def test_a_flag_set_to_zero_is_not_mistaken_for_missing(parse):
    _, config = parse("--confidence 0", "detector: {confidence_threshold: 0.5}")
    assert config.detector.confidence_threshold == 0


@pytest.mark.parametrize(
    ("flags", "config", "expected"),
    [
        ("", "", set(PRESETS["traffic"])),
        ("", "detector: {target_classes: [dog]}", {"dog"}),
        ("", "detector: {target_classes: [Car, BUS]}", {"car", "bus"}),
        ("--preset tools", "detector: {target_classes: [dog]}", set(PRESETS["tools"])),
        ("--preset none", "detector: {target_classes: [dog]}", None),
        ("--preset tools --classes car bus", "", {"car", "bus"}),
    ],
)
def test_which_classes_win(parse, flags, config, expected):
    assert resolve_classes(*parse(flags, config)) == expected


@pytest.mark.parametrize("typed", ["car truck", "Car, Truck", "car,truck,"])
def test_classes_can_be_typed_in_any_usual_way(parse, typed):
    assert resolve_classes(*parse(f"--classes {typed}")) == {"car", "truck"}


def test_a_typo_does_not_switch_to_another_model(parse):
    with pytest.raises(ValueError, match="unknown class 'cars', did you mean 'car'?"):
        resolve_classes(*parse("--classes cars"))
    with pytest.raises(ValueError, match="unknown class 'cars', did you mean 'car'?"):
        resolve_classes(*parse("", "detector: {target_classes: [cars]}"))
    assert resolve_classes(*parse("--classes forklift")) == {"forklift"}  # not a typo
    world = "--classes cars --model yolov8x-worldv2.pt"
    assert resolve_classes(*parse(world)) == {"cars"}


def test_a_model_you_trained_only_has_to_know_what_you_ask_for(parse):
    trained = "--model mytraffic.pt"
    assert not build_detector(*parse(trained)).strict_classes  # nobody asked for car, bus...
    assert build_detector(*parse(f"{trained} --classes tram")).strict_classes
    assert build_detector(*parse(f"{trained} --classes tram")).model_name == "mytraffic.pt"


def test_an_impossible_flag_is_an_error(parse):
    with pytest.raises(ValueError, match="confidence_threshold should be a number from 0 to 1"):
        parse("--confidence 35")


def test_lookalikes_come_from_the_config(parse):
    _, config = parse("", "tracker: {lookalikes: [cat, Dog]}")
    assert build_tracker(config).lookalikes == {"cat", "dog"}


@pytest.mark.parametrize(("seconds", "every"), [(0.0, 1), (0.045, 2), (0.15, 3)])
def test_live_mode_detects_as_often_as_it_can_keep_up(seconds, every):
    class SlowDetector:
        def detect(self, frame):
            time.sleep(seconds)

    assert pick_detect_every(SlowDetector(), np.zeros((4, 4, 3)), fps=30, tries=1) == every


def test_every_flag_reaches_its_setting(parse):
    _, config = parse(
        "--model a.pt --confidence 0.4 --imgsz 960 --device cpu "
        "--max-age 90 --min-hits 5 --iou-threshold 0.2"
    )
    d, t = config.detector, config.tracker
    assert (d.model_name, d.confidence_threshold) == ("a.pt", 0.4)
    assert (d.image_size, d.device) == (960, "cpu")
    assert (t.max_age, t.min_hits, t.iou_threshold) == (90, 5, 0.2)


def test_the_detector_gets_every_setting_from_the_config(parse):
    args, config = parse(
        "--classes car",
        "detector: {model_name: a.pt, device: cpu, min_box_size: 9, nms_iou: 0.6, "
        "confidence_threshold: 0.4, image_size: 960, use_half: false}",
    )
    detector = build_detector(args, config)
    assert (detector.model_name, detector.device) == ("a.pt", "cpu")
    assert (detector.min_box_size, detector.nms_iou) == (9, 0.6)
    assert (detector.conf_threshold, detector.img_size) == (0.4, 960)
    assert detector.target_classes == {"car"} and not detector._use_half


def test_a_webcam_gets_its_settings_from_the_config(parse, monkeypatch):
    args, config = parse("", "video: {webcam_width: 640, webcam_height: 480, webcam_fps: 15}")
    args.input, asked = "0", {}
    monkeypatch.setattr(options, "create_video_source", lambda source, **given: asked.update(given))
    options.open_source(args, config)
    assert asked == {"webcam_width": 640, "webcam_height": 480, "webcam_fps": 15}


def test_live_changes_nothing_for_a_video_file(parse, road_video, caplog):
    args, config = parse("--live")
    args.input = str(road_video)
    with options.open_source(args, config) as source:
        assert not source.is_live
    assert "--live is for cameras" in caplog.text


def test_segmentation_needs_another_model(parse):
    args, config = parse()
    args.segmentation = True
    assert build_detector(args, config).model_name == "yolo11n-seg.pt"


def test_the_tracker_gets_every_number_from_the_config():
    settings = {"max_age": 9, "min_hits": 7, "iou_threshold": 0.5, "class_aware": False}
    settings |= {"track_high_thresh": 0.6, "track_low_thresh": 0.2, "output_coast": 4}
    tracker = build_tracker(AppConfig.from_dict({"tracker": settings}))
    assert {name: getattr(tracker, name) for name in settings} == settings


def test_python_users_get_the_defaults_of_the_config_file():
    """Tracker() and ObjectDetector() have to count like the commands do."""
    given = {**vars(AppConfig().tracker), "lookalikes": tuple(AppConfig().tracker.lookalikes)}
    assert given == {n: p.default for n, p in inspect.signature(Tracker).parameters.items()}
    names = {"confidence_threshold": "conf_threshold", "image_size": "img_size"}
    parameters = inspect.signature(ObjectDetector).parameters
    for name, value in vars(AppConfig().detector).items():
        assert parameters[names.get(name, name)].default == value, name


def test_loading_the_model_is_not_timed():
    class SlowToLoad:
        loaded = False

        def detect(self, frame):
            if not self.loaded:
                time.sleep(0.3)
            self.loaded = True

    assert pick_detect_every(SlowToLoad(), np.zeros((4, 4, 3)), fps=30) == 1


@pytest.mark.parametrize(
    ("name", "is_live", "file"),
    [
        ("traffic.mp4", False, "traffic.layout.yaml"),
        ("webcam 0", True, "webcam_0.layout.yaml"),
        ("rtsp://192.168.1.20:554/stream", True, "192.168.1.20_554_stream.layout.yaml"),
    ],
)
def test_every_video_has_a_layout_file_of_its_own(name, is_live, file):
    source = argparse.Namespace(name=name, is_live=is_live)
    assert str(layout_file(source)) == file
