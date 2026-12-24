"""Settings shared by the command line and the dashboard, so both count the same way.

Every setting comes from config.yaml unless its flag is given.
"""

from __future__ import annotations

import argparse
import difflib
import logging
import math
import os
import re
import time
from pathlib import Path

from . import sample
from .analytics import AlertWebhook, CSVExporter, SQLiteExporter
from .config import AppConfig, load_config
from .detector import COCO_CLASSES, ObjectDetector, is_official
from .layout import Layout
from .presets import PRESETS
from .tracker import Tracker
from .video_source import LatestFrameGrabber, VideoSource, create_video_source

logger = logging.getLogger(__name__)

# With --live, run YOLO at least on every 3rd frame: fast vehicles move too far in
# between, and some are lost.
MAX_LIVE_DETECT_EVERY = 3

# flag -> where its value lives in config.yaml
OVERRIDES = {
    "model": ("detector", "model_name"),
    "confidence": ("detector", "confidence_threshold"),
    "imgsz": ("detector", "image_size"),
    "device": ("detector", "device"),
    "max_age": ("tracker", "max_age"),
    "min_hits": ("tracker", "min_hits"),
    "iou_threshold": ("tracker", "iou_threshold"),
}


def at_least_one(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("should be a whole number, 1 or more")
    return int(text)


def add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags that both ``flowcount`` and ``flowcount-web`` understand."""
    group = parser.add_argument_group("what to look for")
    group.add_argument("--model", "-m", help="YOLO weights, e.g. yolo11n.pt (fast) to yolo11x.pt")
    group.add_argument("--confidence", type=float, help="ignore boxes YOLO is less sure of (0-1)")
    group.add_argument("--imgsz", type=int, help="picture size YOLO sees; bigger finds more")
    group.add_argument("--device", help="auto, cpu, cuda or cuda:1")
    group.add_argument(
        "--preset",
        choices=[*PRESETS, "none"],
        help="a ready-made set of classes. All but traffic use YOLO-World, a much larger model. "
        "none looks for everything the model knows",
    )
    group.add_argument(
        "--classes", nargs="+", metavar="CLASS", help="exactly these classes; wins over --preset"
    )

    group = parser.add_argument_group("speed")
    group.add_argument(
        "--live",
        action="store_true",
        help="for cameras: always work on the newest frame, and run YOLO as often as this "
        f"computer can manage (at least every {MAX_LIVE_DETECT_EVERY}rd frame)",
    )
    group.add_argument(
        "--detect-every", type=at_least_one, metavar="N", help="run YOLO on every Nth frame only"
    )

    group = parser.add_argument_group("tracking")
    group.add_argument("--max-age", type=int, help="frames to remember a vehicle nobody sees")
    group.add_argument("--min-hits", type=int, help="detections before a vehicle is counted")
    group.add_argument("--iou-threshold", type=float, help="overlap needed to match a box")

    parser.add_argument("--config", help="settings file (default: ./config.yaml)")


def add_webhook_argument(group) -> None:
    group.add_argument(
        "--alert-webhook",
        metavar="URL",
        help="send every alert to this web address, as JSON",
    )


def resolve_config(args: argparse.Namespace) -> AppConfig:
    """config.yaml with every flag that was given applied on top."""
    config = load_config(args.config)
    for flag, (section, setting) in OVERRIDES.items():
        value = getattr(args, flag)
        if value is not None:
            config.set(section, setting, value)
    return config


def is_same_file(path: str, other: str) -> bool:
    return os.path.exists(path) and os.path.exists(other) and os.path.samefile(path, other)


def is_sample(args: argparse.Namespace) -> bool:
    """``--input sample`` is the clip that comes with FlowCount, unless there is such a file."""
    return args.input == "sample" and not os.path.exists("sample")


def open_source(args: argparse.Namespace, config: AppConfig) -> VideoSource:
    source = create_video_source(
        str(sample.VIDEO) if is_sample(args) else args.input,
        webcam_width=config.video.webcam_width,
        webcam_height=config.video.webcam_height,
        webcam_fps=config.video.webcam_fps,
    )
    if args.live and source.is_live:
        return LatestFrameGrabber(source)
    if args.live:
        logger.warning("--live is for cameras; it changes nothing for a video file")
    return source


def layout_file(source: VideoSource) -> Path:
    """Where the lines drawn for a video are kept: traffic.mp4 -> traffic.layout.yaml."""
    name = source.name.split("://")[-1] if source.is_live else Path(source.name).stem
    return Path(re.sub(r"[^\w.-]+", "_", name) + ".layout.yaml")


def usual_layout(args: argparse.Namespace, source: VideoSource) -> Layout:
    """What to count if no line or zone is given: what was drawn for this video before.

    Without that, whatever crosses the middle of the picture.
    """
    file = layout_file(source)
    if file.exists():
        logger.info("Lines and zones from %s", file)
        return Layout.load(file)
    if is_sample(args):
        return Layout.load(sample.LAYOUT)
    logger.info("No line or zone given, so counting across the middle of the picture")
    return Layout.across_the_middle(source.width, source.height)


def resolve_classes(args: argparse.Namespace, config: AppConfig) -> set[str] | None:
    """Which classes to detect; None means all the model knows.

    First match wins: --classes, --preset, target_classes in the config, then
    the traffic preset.
    """
    if args.classes:
        return read_classes(args.classes, config.detector.model_name)
    if args.preset:
        return None if args.preset == "none" else set(PRESETS[args.preset])
    if config.detector.target_classes:
        return read_classes(config.detector.target_classes, config.detector.model_name)
    return set(PRESETS["traffic"])


def read_classes(words: list[str], model_name: str) -> set[str]:
    """Accept "Car, truck" as well as "car truck", and catch near misses like "cars".

    If an official model doesn't know a name, YOLO-World is used instead, which is
    much larger. A typo should not cause that.
    """
    names = {name.strip().lower() for word in words for name in word.split(",")} - {""}
    if is_official(model_name):
        for name in sorted(names - COCO_CLASSES):
            for meant in difflib.get_close_matches(name, COCO_CLASSES, n=1, cutoff=0.85):
                raise ValueError(
                    f"unknown class {name!r}, did you mean {meant!r}? "
                    f"(To really look for {name!r}, add --model yolov8x-worldv2.pt)"
                )
    return names


def build_detector(args: argparse.Namespace, config: AppConfig) -> ObjectDetector:
    d = config.detector
    return ObjectDetector(
        model_name=d.model_name,
        conf_threshold=d.confidence_threshold,
        img_size=d.image_size,
        use_segmentation=getattr(args, "segmentation", False),  # not in the dashboard
        target_classes=resolve_classes(args, config),
        use_half=d.use_half,
        device=d.device,
        min_box_size=d.min_box_size,
        nms_iou=d.nms_iou,
        strict_classes=bool(args.classes or args.preset or d.target_classes),
    )


def build_tracker(config: AppConfig) -> Tracker:
    t = config.tracker
    return Tracker(
        max_age=t.max_age,
        min_hits=t.min_hits,
        iou_threshold=t.iou_threshold,
        class_aware=t.class_aware,
        track_high_thresh=t.track_high_thresh,
        track_low_thresh=t.track_low_thresh,
        output_coast=t.output_coast,
        lookalikes=[name.lower() for name in t.lookalikes],
    )


def open_exporters(args: argparse.Namespace, source: VideoSource) -> list:
    """What --export-db, --export-csv and --alert-webhook ask for."""
    exporters: list = []
    if args.export_db:  # first, because this fails if the file is no database
        exporters.append(SQLiteExporter(args.export_db, source=source.name))
    if args.export_csv:
        exporters.append(CSVExporter(args.export_csv))
    if args.alert_webhook:
        exporters.append(AlertWebhook(args.alert_webhook, source=source.name))
    return exporters


def pick_detect_every(detector, frame, fps: float, tries: int = 3) -> int:
    """How many frames to move on between detections to keep up with a live camera."""
    detector.detect(frame)  # the first call also loads the model, so don't time it
    start = time.perf_counter()
    for _ in range(tries):
        detector.detect(frame)
    seconds = (time.perf_counter() - start) / tries
    every = min(MAX_LIVE_DETECT_EVERY, max(1, math.ceil(seconds * fps)))
    logger.info(
        "YOLO takes %.0f ms and a frame arrives every %.0f ms: running it on %s",
        seconds * 1000,
        1000 / fps,
        "every frame" if every == 1 else f"1 frame in {every}",
    )
    return every
