"""The ``flowcount`` command."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import signal
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .analytics import (
    ALERTS,
    AnalyticsManager,
    Analyzer,
    EventClipRecorder,
    HeatmapAccumulator,
    LineCrossingCounter,
    LineStrip,
)
from .analytics.base import how_long
from .config import AppConfig
from .files import check_picture_name, check_writable, save_picture
from .layout import ZONE_ALERTS, ZONE_SETTINGS, Layout
from .learning import FEWEST_VEHICLES, LayoutLearner, picture_of
from .logging_config import setup_logging
from .options import (
    add_shared_arguments,
    add_webhook_argument,
    build_detector,
    build_tracker,
    check_outputs,
    ended_early,
    measure_detect_every,
    open_exporters,
    open_source,
    resolve_config,
    usual_layout,
)
from .pipeline import Pipeline
from .video_source import VideoSource
from .video_writer import VideoWriter
from .visualization import Canvas

logger = logging.getLogger(__name__)

# Seconds between progress messages.
PROGRESS_EVERY_S = 5.0

# --stalled, --intrusion and --debris without a number mean this many seconds.
STALLED_AFTER_S = 10.0
INTRUSION_AFTER_S = 1.5
DEBRIS_AFTER_S = 30.0

# The strips of all lines go into one picture, and a .jpg can't be higher than 65,535 pixels.
MAX_STRIP_ROWS = 300

# A camera is lost after this many seconds without a picture. Shorter pauses are normal.
SILENT_AFTER_S = 5.0

# Seconds to wait before asking a camera for a frame again, and before asking a lost one.
RETRY_WAIT_S = 0.01
LOST_CAMERA_WAIT_S = 1.0


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="flowcount",
        usage="flowcount --input VIDEO [options]",
        description="Count traffic in a video, webcam or IP camera.",
        epilog="A config.yaml in the current folder changes the defaults. "
        "In the window: q quits, p pauses, s saves a picture.",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        metavar="VIDEO",
        help="a video file, 0 for a webcam, the address of a camera (rtsp://, https://), or "
        "'sample' for the included clip",
    )
    parser.add_argument(
        "--stop-after",
        type=float,
        metavar="SECONDS",
        help="stop after this many seconds of a video, or of watching a camera",
    )

    group = parser.add_argument_group("what to count")
    group.add_argument(
        "--count-line",
        action="append",
        default=[],
        metavar="X1,Y1,X2,Y2",
        help="count what crosses this line, in pixels or percent, for example 0,50%%,100%%,50%%. "
        "'in' is to the right, seen from the first point toward the second. Can be repeated",
    )
    group.add_argument(
        "--expect-direction",
        choices=["in", "out"],
        help="alert on anything that crosses the other way (applies to every --count-line)",
    )
    group.add_argument(
        "--zone",
        action="append",
        default=[],
        metavar="X1,Y1,X2,Y2,...",
        help="watch the area between these points (3 or more). Can be repeated",
    )
    group.add_argument(
        "--dwell",
        type=float,
        metavar="SECONDS",
        help="alert on anything that stays in a zone this long (applies to every --zone)",
    )
    group.add_argument(
        "--stalled",
        type=float,
        nargs="?",
        const=STALLED_AFTER_S,
        metavar="SECONDS",
        help="alert on vehicles that stand still in a zone this long "
        f"(applies to every --zone; {STALLED_AFTER_S:g} without a number)",
    )
    group.add_argument(
        "--intrusion",
        type=float,
        nargs="?",
        const=INTRUSION_AFTER_S,
        metavar="SECONDS",
        help="alert on people who are in a zone this long "
        f"(applies to every --zone; {INTRUSION_AFTER_S:g} without a number)",
    )
    group.add_argument(
        "--debris",
        type=float,
        nargs="?",
        const=DEBRIS_AFTER_S,
        metavar="SECONDS",
        help="alert on things that lie in a zone this long, such as a lost load "
        f"(applies to every --zone; {DEBRIS_AFTER_S:g} without a number)",
    )
    group.add_argument(
        "--length",
        action="append",
        default=[],
        type=float,
        metavar="METERS",
        help="measure speeds in km/h: the real length of a --zone with four corners, in the "
        "direction in which vehicles drive. Give one for every --zone, or one for all of them",
    )
    group.add_argument(
        "--layout",
        metavar="FILE",
        help="lines and zones from a file (default: those drawn for this video in the dashboard)",
    )

    group = parser.add_argument_group("what to save")
    group.add_argument("--output", "-o", metavar="FILE", help="the annotated video (.mp4)")
    group.add_argument("--export-csv", metavar="FILE", help="every vehicle and event, as CSV")
    group.add_argument("--export-db", metavar="FILE", help="the same in a SQLite database")
    group.add_argument(
        "--heatmap",
        nargs="?",
        const="heatmap.jpg",
        metavar="FILE",
        help="a picture of where vehicles spend their time (heatmap.jpg without a name)",
    )
    group.add_argument(
        "--strip",
        metavar="FILE",
        help="a picture of everything that crossed the lines, to check the count by eye",
    )
    group.add_argument(
        "--learn-layout",
        metavar="FILE",
        help="propose a counting line for each direction, from where vehicles drive: a layout "
        "(.yaml) and a picture of it",
    )
    clips = group.add_mutually_exclusive_group()
    clips.add_argument(
        "--record-events",
        metavar="DIR",
        help="a short video clip of every event; events close together share one",
    )
    clips.add_argument("--record-alerts", metavar="DIR", help="the same, but only for alerts")
    add_webhook_argument(group)

    group = parser.add_argument_group("picture")
    group.add_argument("--no-display", action="store_true", help="don't open a window")
    group.add_argument("--trails", action="store_true", help="draw the path of every vehicle")
    group.add_argument(
        "--show-speed",
        action="store_true",
        help="show speeds in pixels per frame (for km/h, see --length)",
    )
    group.add_argument("--segmentation", action="store_true", help="fill the shape of each vehicle")

    add_shared_arguments(parser)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="how much to report while it runs (default: INFO)",
    )

    args = parser.parse_args(argv)
    if args.stop_after is not None and args.stop_after <= 0:
        parser.error("--stop-after needs a number above 0")
    if args.expect_direction and not args.count_line:
        parser.error("--expect-direction needs a --count-line")
    for setting in ZONE_SETTINGS:
        if getattr(args, setting) and not args.zone:
            parser.error(f"--{setting} needs a --zone")
    if len(args.length) > 1 and len(args.length) != len(args.zone):
        parser.error("give one --length for all zones, or one for every --zone")
    return args


def parse_points(text: str, width: int, height: int) -> list[list[float]]:
    """Read "0,50%,1280,360" as points. Percentages are of the width or the height."""
    numbers = []
    for i, part in enumerate(text.split(",")):
        part = part.strip()
        try:
            number = float(part.removesuffix("%"))
        except ValueError:
            raise ValueError(f"{part!r} in {text!r} is not a number") from None
        if part.endswith("%"):
            size = width if i % 2 == 0 else height
            number = number * size / 100
        numbers.append(number)
    if len(numbers) % 2:
        raise ValueError(f"{text!r} should be pairs of x,y, but has {len(numbers)} numbers")
    return [[numbers[i], numbers[i + 1]] for i in range(0, len(numbers), 2)]


def choose_layout(args: argparse.Namespace, source: VideoSource) -> Layout:
    """Lines and zones from --layout, --count-line and --zone, or the usual ones without these.

    With --learn-layout, there are no usual ones.
    """
    width, height = source.width, source.height
    if not (args.layout or args.count_line or args.zone):
        return Layout((width, height)) if args.learn_layout else usual_layout(args, source)
    start = Layout.load(args.layout) if args.layout else Layout((width, height))
    # As a dict, so that from_dict() checks the new lines and zones and names them.
    data = start.scaled_to(width, height).to_dict()
    for text in args.count_line:
        points = parse_points(text, width, height)
        data["lines"].append({"points": points, "expect": args.expect_direction})
    alerts = {alert: getattr(args, alert) for alert in ZONE_ALERTS}
    lengths = args.length or [None]
    if len(lengths) == 1:
        lengths = lengths * len(args.zone)
    for text, length in zip(args.zone, lengths, strict=True):
        points = parse_points(text, width, height)
        data["zones"].append({"points": points, "length": length, **alerts})
    return Layout.from_dict(data)


def check_options(args: argparse.Namespace, layout: Layout, output: str | None) -> None:
    """Raise ValueError if the options can't work with this video and layout."""
    outputs = [output, args.export_csv, args.export_db, args.heatmap, args.strip]
    if args.learn_layout:
        outputs.append(picture_of(args.learn_layout))
    check_outputs(args.input, outputs)
    if output and not output.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
        raise ValueError(f"cannot write video to {output} (use a name ending in .mp4)")
    for path in (args.heatmap, args.strip):
        if path:
            check_picture_name(path)
    if args.learn_layout:
        if not args.learn_layout.lower().endswith((".yaml", ".yml")):
            raise ValueError(
                f"cannot write a layout to {args.learn_layout} (use a name ending in .yaml)"
            )
        for file in (Path(args.learn_layout), picture_of(args.learn_layout)):
            if file.exists():
                raise ValueError(f"{file} exists already. Choose another name for --learn-layout")
    if not (layout.lines or layout.zones or args.learn_layout):
        raise ValueError("nothing to count: the layout has no lines and no zones")
    if args.strip and not layout.lines:
        raise ValueError("--strip needs a counting line")

    alerts = [line.expect for line in layout.lines]
    for zone in layout.zones:
        alerts += [getattr(zone, alert) for alert in ZONE_ALERTS]
    for option in ("record_alerts", "alert_webhook"):
        if getattr(args, option) and not any(alerts):
            raise ValueError(
                f"--{option.replace('_', '-')} needs something to alert on: "
                "--expect-direction, --dwell, --stalled, --intrusion or --debris"
            )


def choose_detect_every(args: argparse.Namespace, detector, source: VideoSource) -> int:
    """Run YOLO on every Nth frame: this returns N, as given or measured for --live."""
    if args.detect_every:
        return args.detect_every
    if args.live and source.is_live:
        ok, frame = source.read()
        if ok:
            return measure_detect_every(detector, frame, source.fps)
    return 1


def build_analytics(
    args: argparse.Namespace, config: AppConfig, source: VideoSource, layout: Layout
) -> AnalyticsManager:
    analyzers = layout.analyzers(grace_frames=config.tracker.max_age)
    if args.heatmap:
        analyzers.append(HeatmapAccumulator())
    if args.strip:
        lines = [a for a in analyzers if isinstance(a, LineCrossingCounter)]
        rows = min(LineStrip.MAX_ROWS, MAX_STRIP_ROWS // len(lines))
        analyzers += [LineStrip(line, rows) for line in lines]
    if args.learn_layout:
        analyzers.append(LayoutLearner())
    recorder = None
    folder = args.record_alerts or args.record_events
    if folder:
        recorder = EventClipRecorder(
            folder,
            fps=source.fps,
            before_s=config.video.clip_seconds_before,
            after_s=config.video.clip_seconds_after,
            only=ALERTS if args.record_alerts else None,
        )
    return AnalyticsManager(analyzers, open_exporters(args, source), recorder)


class Window:
    """The picture on screen, and its keys: q or Esc quits, p pauses, s saves a picture."""

    TITLE = "FlowCount"
    QUIT_KEYS = (ord("q"), 27)  # 27 is Esc

    def __init__(self):
        cv2.namedWindow(self.TITLE, cv2.WINDOW_NORMAL)

    @staticmethod
    def is_possible() -> bool:
        """False without a screen. On Linux, OpenCV would then end the program."""
        if not sys.platform.startswith("linux"):
            return True
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    def show(self, frame: np.ndarray, status: str) -> bool:
        """Show one frame, and wait here while paused. False means quit."""
        view = frame.copy()
        Canvas(view).label(status, [(12, 12)])
        cv2.imshow(self.TITLE, view)
        key = self._pressed_key()
        if key == ord("p"):
            Canvas(view).label("Paused. Press p to continue", [(12, 12)])
            cv2.imshow(self.TITLE, view)
            key = self._pressed_key(100)
            while key != ord("p") and key not in self.QUIT_KEYS:
                key = self._pressed_key(100)
        if key == ord("s"):
            name = f"flowcount_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
            if cv2.imwrite(name, frame):
                logger.info("Saved %s", name)
            else:
                logger.info("Could not save %s", name)
        return key not in self.QUIT_KEYS

    def wait(self, seconds: float) -> bool:
        """Keep the window responsive while there is no new frame. False means quit."""
        return self._pressed_key(int(seconds * 1000)) not in self.QUIT_KEYS

    @staticmethod
    def _pressed_key(milliseconds: int = 1) -> int:
        """The key that is pressed within this time, or 255."""
        return cv2.waitKey(milliseconds) & 0xFF

    def close(self) -> None:
        cv2.destroyAllWindows()


def open_window(args: argparse.Namespace, config: AppConfig) -> Window | None:
    if args.no_display or not config.video.display:
        return None
    if not Window.is_possible():
        logger.warning("No screen found, so there is no window. --no-display hides this message")
        return None
    return Window()


def run(args: argparse.Namespace) -> None:
    config = resolve_config(args)
    output = args.output or config.video.output_path
    with open_source(args, config) as source:
        # Check everything before opening an output file, because opening one empties it.
        layout = choose_layout(args, source)
        check_options(args, layout, output)
        detector = build_detector(args, config)
        detector.load()
        detect_every = choose_detect_every(args, detector, source)
        window = open_window(args, config)
        if output:
            check_writable(output)

        analytics = build_analytics(args, config, source, layout)
        writer = VideoWriter(output, source.fps, (source.width, source.height)) if output else None
        pipeline = Pipeline(
            detector,
            build_tracker(config),
            analytics_manager=analytics,
            show_trails=args.trails or config.visualization.show_trails,
            show_speed=args.show_speed,
            detect_every=detect_every,
        )
        started = time.monotonic()
        try:
            watch(source, pipeline, window, writer, config.video.fps_limit, args.stop_after)
        except KeyboardInterrupt:
            logger.info("Stopped")
        finally:
            seconds = time.monotonic() - started
            if window:
                window.close()
            if writer and not analytics.attempt(writer.close):
                writer = None
            analytics.finish()
            print_summary(analytics, writer, pipeline.frame_index, seconds)
            save_pictures(args, analytics.analyzers)  # last, so an error here can't lose the totals
        if analytics.problems:
            raise analytics.problems[0]


def watch(
    source: VideoSource,
    pipeline: Pipeline,
    window: Window | None,
    writer: VideoWriter | None,
    fps_limit: float | None,
    stop_after: float | None,
) -> None:
    """Process frames until the video or the time is over, or the window is closed with q."""
    # Drawing takes longer than tracking and counting, so skip it if nothing shows the result.
    draw = bool(window or writer or pipeline.analytics_manager.recorder)
    camera_is_lost = False
    started = last_message = last_picture = time.monotonic()
    while True:
        frame_started = time.monotonic()
        _, frame = source.read()
        seconds = time.monotonic() - started if source.is_live else source.timestamp
        if stop_after is not None and seconds >= stop_after:
            return
        if frame is None and not source.is_live:
            check_the_end(source, pipeline.frame_index)
            return
        if frame is None:
            if not camera_is_lost and time.monotonic() - last_picture > SILENT_AFTER_S:
                camera_is_lost = True
                logger.warning("No picture from %s. Trying until it is back", source.name)
            pause = LOST_CAMERA_WAIT_S if camera_is_lost else RETRY_WAIT_S
            if window is None:
                time.sleep(pause)
            elif not window.wait(pause):
                return
            continue
        camera_is_lost, last_picture = False, time.monotonic()

        result = pipeline.process_frame(frame, annotate=draw, timestamp=source.timestamp)
        if writer:
            writer.write(result.frame, source.timestamp)
        status = f"{result.fps:.0f} fps   {len(result.tracks)} in view"
        if window and not window.show(result.frame, status):
            return

        now = time.monotonic()
        if now - last_message > PROGRESS_EVERY_S:
            last_message = now
            frames = f"{result.frame_index:,}"
            if source.total_frames:
                frames += f" of {source.total_frames:,}"
            logger.info("%s frames, %.0f fps", frames, result.fps)
        if fps_limit:
            time.sleep(max(0.0, 1 / fps_limit - (now - frame_started)))


def check_the_end(source: VideoSource, frames: int) -> None:
    """Raise OSError if a video had no frames, and warn if it ended too early."""
    if not frames:
        raise OSError(f"no picture in {source.name} can be read. It may be damaged")
    if problem := ended_early(source):
        logger.warning(problem)


def print_safely(text: str) -> None:
    """Print, or do nothing if the terminal has been closed."""
    with contextlib.suppress(OSError):
        print(text, flush=True)


def print_summary(
    analytics: AnalyticsManager, writer: VideoWriter | None, frames: int, seconds: float
) -> None:
    """Print the totals, and the files that were saved along the way."""
    report = analytics.report()
    if report:
        print_safely(f"\n{report}")
    print_safely("")
    if frames:
        print_safely(f"{frames:,} frames in {how_long(seconds)}, {frames / seconds:.1f} a second")

    if writer and writer.frames_written:
        print_safely(f"Saved {writer.path}")
    for exporter in analytics.exporters:
        for path in exporter.files:
            print_safely(f"Saved {path}")
    if analytics.recorder:
        for path in analytics.recorder.clips:
            print_safely(f"Saved {path}")


def save_pictures(args: argparse.Namespace, analyzers: list[Analyzer]) -> None:
    """Save the heatmap, the strip and the proposed lines, which are only complete at the end."""
    for analyzer in analyzers:
        if isinstance(analyzer, HeatmapAccumulator):
            if analyzer.save(args.heatmap):
                print_safely(f"Saved {args.heatmap}")
            else:
                print_safely("No heatmap saved, because no vehicle was seen")
        if isinstance(analyzer, LayoutLearner):
            files = analyzer.save(args.learn_layout)
            for file in files:
                print_safely(f"Saved {file}")
            if not files:
                print_safely(
                    f"No line proposed: fewer than {FEWEST_VEHICLES} vehicles drove one way"
                )
    strips = [a for a in analyzers if isinstance(a, LineStrip) and a.columns]
    if strips:
        save_picture(args.strip, np.concatenate([strip.render() for strip in strips]))
        text = f"Saved {args.strip}"
        if strips[0].is_full:
            text += f" (it shows the first {how_long(strips[0].seconds)})"
        print_safely(text)


def run_until_stopped(args: argparse.Namespace) -> None:
    """Run, and save everything even if the program is stopped early.

    Ctrl+C sends the signal SIGINT, `kill` sends SIGTERM, and a closed terminal SIGHUP.
    Each of them raises KeyboardInterrupt, which ends the video, and run() then saves the
    results. People often press Ctrl+C twice, so the second one is ignored. The third one
    also stops the saving.

    `nohup flowcount ...` keeps running after the terminal is closed. It starts the program
    with SIGHUP ignored, and that must stay so.
    """
    received: list[int] = []

    def stop(signum, frame) -> None:
        received.append(signum)
        if len(received) != 2:
            raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)  # Windows has no SIGHUP
        if number and signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, stop)
    # Without a frame there is nothing to save, so run() doesn't catch it before the first one.
    with contextlib.suppress(KeyboardInterrupt):
        run(args)
    if received:
        end_by(received[0])


def end_by(signum: int) -> None:
    """End the program with this signal. A shell only stops a loop over many videos then."""
    signal.signal(signum, signal.SIG_DFL)
    signal.raise_signal(signum)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    setup_logging(args.log_level)
    if hasattr(sys.stdout, "reconfigure"):
        # Windows terminals can't print every character. Print "?" for those.
        sys.stdout.reconfigure(errors="replace")
    try:
        run_until_stopped(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, cv2.error) as problem:
        print(f"flowcount: {problem}", file=sys.stderr)
        return 1
    return 0
