"""Options shared by the command line and the dashboard.

An option that isn't given has its value from config.yaml.
"""

from __future__ import annotations

import argparse
import difflib
import logging
import math
import os
import re
import time
from collections.abc import Iterable
from pathlib import Path

from . import __version__, sample
from .analytics import AlertWebhook, CSVExporter, SQLiteExporter
from .analytics.base import how_long
from .analytics.webhook import check_address
from .config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from .detector import COCO_CLASSES, ObjectDetector, is_official
from .layout import Layout
from .presets import PRESETS
from .stabilizer import SteadySource
from .tracker import Tracker
from .video_source import LatestFrameGrabber, VideoSource, create_video_source

logger = logging.getLogger(__name__)

# With --live, run YOLO at least on every 3rd frame. With longer gaps, fast vehicles move so
# far in between that some are lost.
MAX_LIVE_DETECT_EVERY = 3
TIMED_RUNS = 3  # runs of YOLO that are timed for --live

# A class name this similar to one the model knows is taken for a typo (1 is the same name).
SIMILAR_NAME = 0.85

# A video that ends before this share of its length may be damaged.
ENDED_EARLY = 0.9

# option -> its section and name in config.yaml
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
    """Add the options that both ``flowcount`` and ``flowcount-web`` have."""
    defaults = AppConfig()
    detector, tracker = defaults.detector, defaults.tracker

    group = parser.add_argument_group("what to look for")
    group.add_argument(
        "--model",
        "-m",
        metavar="FILE",
        help="YOLO model, from yolo11n.pt (fastest) to yolo11x.pt (most accurate), or one you "
        f"trained (default: {detector.model_name})",
    )
    group.add_argument(
        "--confidence",
        type=float,
        metavar="N",
        help="lowest confidence of a detection, from 0 to 1 "
        f"(default: {detector.confidence_threshold})",
    )
    group.add_argument(
        "--imgsz",
        type=int,
        metavar="PIXELS",
        help="image size for YOLO; larger finds smaller vehicles but is slower "
        f"(default: {detector.image_size})",
    )
    group.add_argument(
        "--device", metavar="NAME", help=f"auto, cpu, cuda or cuda:1 (default: {detector.device})"
    )
    group.add_argument(
        "--preset",
        choices=[*PRESETS, "none"],
        help="a list of classes (default: traffic). office, tools, lab and general use "
        "YOLO-World, a much larger model. none looks for everything the model knows",
    )
    group.add_argument(
        "--classes",
        nargs="+",
        metavar="CLASS",
        help="classes to look for, for example: car bus (overrides --preset)",
    )

    group = parser.add_argument_group("computing time")
    group.add_argument(
        "--live",
        action="store_true",
        help="for cameras: always use the newest frame, and run YOLO as often as this computer "
        f"can, but at least once every {MAX_LIVE_DETECT_EVERY} frames",
    )
    group.add_argument(
        "--detect-every",
        type=at_least_one,
        metavar="N",
        help="run YOLO only on every Nth frame (default: every frame)",
    )

    group = parser.add_argument_group("camera")
    group.add_argument(
        "--stabilize",
        action="store_true",
        help="keep the picture still when the camera sways in the wind or gets knocked, so that "
        "lines and zones stay on the road",
    )

    group = parser.add_argument_group("tracking")
    group.add_argument(
        "--max-age",
        type=int,
        metavar="FRAMES",
        help="frames until a vehicle that is no longer detected is forgotten "
        f"(default: {tracker.max_age})",
    )
    group.add_argument(
        "--min-hits",
        type=int,
        metavar="N",
        help=f"detections before a vehicle is counted (default: {tracker.min_hits})",
    )
    group.add_argument(
        "--iou-threshold",
        type=float,
        metavar="N",
        help="overlap (IOU) a detection needs with the predicted box of a vehicle, from 0 to 1 "
        f"(default: {tracker.iou_threshold})",
    )

    parser.add_argument(
        "--config",
        metavar="FILE",
        help=f"settings file (default: {DEFAULT_CONFIG_PATH} in the current folder)",
    )
    parser.add_argument("--version", action="version", version=f"FlowCount {__version__}")


def webhook_address(url: str) -> str:
    try:
        check_address(url)
    except ValueError as problem:
        raise argparse.ArgumentTypeError(problem) from None
    return url


def add_webhook_argument(group) -> None:
    group.add_argument(
        "--alert-webhook",
        type=webhook_address,
        metavar="URL",
        help="send every alert to this web address, as JSON",
    )


def resolve_config(args: argparse.Namespace) -> AppConfig:
    """The settings from config.yaml, replaced by the options that were given."""
    config = load_config(args.config)
    for option, (section, setting) in OVERRIDES.items():
        value = getattr(args, option)
        if value is not None:
            config.set(section, setting, value)
    return config


def check_outputs(source: str, outputs: Iterable[str | Path | None]) -> None:
    """Raise ValueError if a file would overwrite the input video or another one."""
    paths = [path for path in outputs if path]
    for path in paths:
        if os.path.exists(path) and os.path.exists(source) and os.path.samefile(path, source):
            raise ValueError(f"{path} is the input video itself, and would be overwritten")
    if len({os.path.abspath(path) for path in paths}) < len(paths):
        raise ValueError("two of the files to save have the same name")


def is_sample(args: argparse.Namespace) -> bool:
    """``--input sample`` is the clip that comes with FlowCount, unless there is such a file."""
    return args.input == "sample" and not os.path.exists("sample")


def open_source(args: argparse.Namespace, config: AppConfig) -> VideoSource:
    video = str(sample.VIDEO) if is_sample(args) else args.input
    source = create_video_source(
        video,
        webcam_width=config.video.webcam_width,
        webcam_height=config.video.webcam_height,
        webcam_fps=config.video.webcam_fps,
    )
    if args.live and source.is_live:
        source = LatestFrameGrabber(source)
    elif args.live:
        logger.warning("--live is for cameras. It does nothing for a video file")
    return SteadySource(source) if args.stabilize else source


def layout_file(source: VideoSource) -> Path:
    """Where the lines drawn for a video are kept: traffic.mp4 -> traffic.layout.yaml."""
    name = source.name.split("://")[-1] if source.is_live else Path(source.name).stem
    name = re.sub(r"[^\w.-]+", "_", name)
    # A file name has at most 255 bytes, and on Windows a whole path has at most 260 characters.
    name = name.encode()[:150].decode(errors="ignore")
    return Path(f"{name}.layout.yaml")


def usual_layout(args: argparse.Namespace, source: VideoSource) -> Layout:
    """What to count if no line or zone is given.

    That is the layout that was drawn for this video, or else a line across the middle.
    """
    file = layout_file(source)
    if file.exists():
        logger.info("Lines and zones from %s", file)
        return Layout.load(file).scaled_to(source.width, source.height)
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
    """Read "Car, truck" or "car truck". A name with a typo, such as "cars", is an error.

    Without this check, a typo would download YOLO-World, a much larger model that is used
    when an official model doesn't know a name.
    """
    names = {name.strip().lower() for name in ",".join(words).split(",")} - {""}
    if is_official(model_name):
        for name in sorted(names - COCO_CLASSES):
            similar = difflib.get_close_matches(name, COCO_CLASSES, n=1, cutoff=SIMILAR_NAME)
            if similar:
                raise ValueError(
                    f"unknown class {name!r}, did you mean {similar[0]!r}? "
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
    """The exporters for --export-db, --export-csv and --alert-webhook."""
    exporters: list = []
    if args.export_db:  # before the CSV files are emptied, because this can fail
        exporters.append(SQLiteExporter(args.export_db, source=source.name))
    if args.export_csv:
        exporters.append(CSVExporter(args.export_csv))
    if args.alert_webhook:
        exporters.append(AlertWebhook(args.alert_webhook, source=source.name))
    return exporters


def ended_early(source: VideoSource) -> str | None:
    """A message if a video stopped well before the end that its file gives, or None.

    This compares seconds. Videos from phones and screen recorders can have fewer frames than
    their length and frame rate suggest.
    """
    length = source.total_frames / source.fps
    if source.timestamp + 1 / source.fps >= ENDED_EARLY * length:
        return None
    ended, whole = how_long(source.timestamp), how_long(length)
    return f"{source.name} ended after {ended} of {whole}; it may be damaged"


def measure_detect_every(detector, frame, fps: float) -> int:
    """Return N so that YOLO keeps up with a live camera if it runs on every Nth frame."""
    detector.detect(frame)  # the first run is slower, so don't time it
    start = time.perf_counter()
    for _ in range(TIMED_RUNS):
        detector.detect(frame)
    seconds = (time.perf_counter() - start) / TIMED_RUNS
    every = min(MAX_LIVE_DETECT_EVERY, max(1, math.ceil(seconds * fps)))
    how_often = "every frame" if every == 1 else f"1 frame in {every}"
    logger.info(
        "YOLO takes %.0f ms and a frame arrives every %.0f ms: running it on %s",
        seconds * 1000,
        1000 / fps,
        how_often,
    )
    return every
