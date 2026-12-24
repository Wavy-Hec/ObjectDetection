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
from .analytics.base import check_picture_name, how_long, save_picture
from .config import AppConfig
from .layout import ZONE_ALERTS, Layout
from .logging_config import setup_logging
from .options import (
    add_shared_arguments,
    add_webhook_argument,
    build_detector,
    build_tracker,
    is_same_file,
    open_exporters,
    open_source,
    pick_detect_every,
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

# --stalled and --intrusion without a number mean this many seconds.
STALLED_AFTER_S = 10.0
INTRUSION_AFTER_S = 1.5


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="flowcount",
        description="Count traffic in a video, webcam or IP camera.",
        epilog="Defaults are in config.yaml. In the window: q quits, p pauses, s saves a picture.",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="a video file, 0 for a webcam, rtsp://..., or the word sample for the clip that "
        "comes with FlowCount",
    )

    group = parser.add_argument_group("what to count")
    group.add_argument(
        "--count-line",
        action="append",
        default=[],
        metavar="X1,Y1,X2,Y2",
        help="count what crosses this line, in pixels or percent: 0,50%%,100%%,50%% goes across "
        "the middle. Standing on the first point and looking at the second, crossing to your "
        "right is 'in'. Can be repeated",
    )
    group.add_argument(
        "--expect-direction",
        choices=["in", "out"],
        help="alert on anything that crosses a --count-line the other way; goes for all of them",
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
        help="alert on anything that stays in a --zone this long; goes for all of them",
    )
    group.add_argument(
        "--stalled",
        type=float,
        nargs="?",
        const=STALLED_AFTER_S,
        metavar="SECONDS",
        help="alert on vehicles that stand still in a --zone this long "
        f"(without a number: {STALLED_AFTER_S:g})",
    )
    group.add_argument(
        "--intrusion",
        type=float,
        nargs="?",
        const=INTRUSION_AFTER_S,
        metavar="SECONDS",
        help="alert on people who are in a --zone this long "
        f"(without a number: {INTRUSION_AFTER_S:g})",
    )
    group.add_argument(
        "--layout",
        metavar="FILE",
        help="lines and zones drawn in the dashboard (default: those drawn for this video)",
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
        help="a picture of where vehicles spend their time (default name: heatmap.jpg)",
    )
    group.add_argument(
        "--strip",
        metavar="FILE",
        help="a picture of everything that crossed the line, to check the count by eye",
    )
    clips = group.add_mutually_exclusive_group()
    clips.add_argument(
        "--record-events",
        metavar="DIR",
        help="short clips of what happens; events close together share one",
    )
    clips.add_argument(
        "--record-alerts",
        metavar="DIR",
        help="the same, but only for alerts",
    )
    add_webhook_argument(group)

    group = parser.add_argument_group("picture")
    group.add_argument("--no-display", action="store_true", help="don't open a window")
    group.add_argument("--trails", action="store_true", help="draw the path of every vehicle")
    group.add_argument("--show-speed", action="store_true", help="show speeds, in pixels per frame")
    group.add_argument("--segmentation", action="store_true", help="fill the shape of each vehicle")

    add_shared_arguments(parser)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="how much to report while it runs (default: INFO)",
    )

    args = parser.parse_args(argv)
    if args.expect_direction and not args.count_line:
        parser.error("--expect-direction needs a --count-line")
    for alert in ZONE_ALERTS:
        if getattr(args, alert) and not args.zone:
            parser.error(f"--{alert} needs a --zone")
    return args


def parse_points(text: str, width: int, height: int) -> list[list[float]]:
    """Read "0,50%,1280,360" as points; percentages are of the width or the height."""
    numbers = []
    for i, part in enumerate(text.split(",")):
        size = height if i % 2 else width
        try:
            number = float(part.strip().removesuffix("%"))
        except ValueError:
            raise ValueError(f"{part!r} in {text!r} is not a number") from None
        numbers.append(number * size / 100 if part.strip().endswith("%") else number)
    if len(numbers) % 2:
        raise ValueError(f"{text!r} should be pairs of x,y, but has {len(numbers)} numbers")
    return [[x, y] for x, y in zip(numbers[::2], numbers[1::2], strict=True)]


def choose_layout(args: argparse.Namespace, source: VideoSource) -> Layout:
    """Lines and zones from --layout, --count-line and --zone; without any, the usual ones."""
    if not (args.layout or args.count_line or args.zone):
        return usual_layout(args, source)
    width, height = source.width, source.height
    start = Layout.load(args.layout) if args.layout else Layout((width, height))
    data = start.scaled_to(width, height).to_dict()
    for text in args.count_line:
        points = parse_points(text, width, height)
        data["lines"].append({"points": points, "expect": args.expect_direction})
    alerts = {alert: getattr(args, alert) for alert in ZONE_ALERTS}
    for text in args.zone:
        data["zones"].append({"points": parse_points(text, width, height), **alerts})
    return Layout.from_dict(data)


def check_options_make_sense(args: argparse.Namespace, layout: Layout, output: str | None) -> None:
    """Stop now if the options can't work, and not after the whole video."""
    if output and not output.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
        raise ValueError(f"cannot write video to {output} (use a name ending in .mp4)")
    for path in (args.heatmap, args.strip):
        if path:
            check_picture_name(path)
    if not (layout.lines or layout.zones):
        raise ValueError("nothing to count: the layout has no lines and no zones")
    if args.strip and not layout.lines:
        raise ValueError("--strip needs a counting line")
    alerts = [line.expect for line in layout.lines]
    alerts += [getattr(zone, alert) for zone in layout.zones for alert in ZONE_ALERTS]
    for option in ("record_alerts", "alert_webhook"):
        if getattr(args, option) and not any(alerts):
            raise ValueError(
                f"--{option.replace('_', '-')} needs something to alert on: "
                "--expect-direction, --dwell, --stalled or --intrusion"
            )


def build_analytics(
    args: argparse.Namespace, config: AppConfig, source: VideoSource, layout: Layout
) -> AnalyticsManager:
    analyzers = layout.analyzers(grace_frames=config.tracker.max_age)
    if args.heatmap:
        analyzers.append(HeatmapAccumulator())
    if args.strip:
        lines = [a for a in analyzers if isinstance(a, LineCrossingCounter)]
        # They go into one picture, and a .jpg can't be higher than 65,535 pixels.
        rows = min(LineStrip.MAX_ROWS, 300 // len(lines))
        analyzers += [LineStrip(line, rows) for line in lines]
    recorder = None
    if folder := args.record_alerts or args.record_events:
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

    def __init__(self):
        cv2.namedWindow(self.TITLE, cv2.WINDOW_NORMAL)

    @staticmethod
    def is_possible() -> bool:
        """Without a screen OpenCV doesn't raise an error on Linux, it ends the program."""
        if not sys.platform.startswith("linux"):
            return True
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    def show(self, frame: np.ndarray, status: str) -> bool:
        """Show one frame. Waits here while paused. False means quit."""
        view = frame.copy()
        Canvas(view).label(status, [(12, 12)])
        cv2.imshow(self.TITLE, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("p"):
            Canvas(view).label("Paused. Press p to go on", [(12, 12)])
            cv2.imshow(self.TITLE, view)
            while (key := cv2.waitKey(100) & 0xFF) not in (ord("p"), ord("q"), 27):
                pass
        if key == ord("s"):
            now = time.time_ns() // 1_000_000  # milliseconds
            name = f"flowcount_{time.strftime('%Y%m%d_%H%M%S')}_{now % 1000:03}.jpg"
            saved = cv2.imwrite(name, frame)
            logger.info("Saved %s" if saved else "Could not save %s", name)
        return key not in (ord("q"), 27)

    def wait(self, seconds: float) -> bool:
        """Keep the window alive while there is nothing new to show. False means quit."""
        return cv2.waitKey(int(seconds * 1000)) & 0xFF not in (ord("q"), 27)

    def close(self) -> None:
        cv2.destroyAllWindows()


def run(args: argparse.Namespace) -> None:
    config = resolve_config(args)
    output = args.output or config.video.output_path
    for path in (output, args.export_csv, args.export_db, args.heatmap, args.strip):
        if path and is_same_file(path, args.input):
            raise ValueError(f"{path} is the input video itself, and would be overwritten")

    source = open_source(args, config)
    with source:
        # Everything that can go wrong comes before the first output is opened,
        # so that a typo can't empty the results of an earlier run.
        layout = choose_layout(args, source)
        check_options_make_sense(args, layout, output)
        detector = build_detector(args, config)
        detector.load()
        every = args.detect_every or 1
        if args.live and source.is_live and not args.detect_every:
            ok, frame = source.read()
            every = pick_detect_every(detector, frame, source.fps) if ok else 1

        window = None
        if config.video.display and not args.no_display:
            if Window.is_possible():
                window = Window()
            else:
                logger.warning("There is no screen, so no window. (--no-display hides this)")
        if output:  # opened to add to it: finds a wrong folder, and keeps what is in the file
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            open(output, "ab").close()
            if not os.path.getsize(output):
                os.remove(output)
        analytics = build_analytics(args, config, source, layout)
        writer = VideoWriter(output, source.fps, (source.width, source.height)) if output else None
        pipeline = Pipeline(
            detector,
            build_tracker(config),
            analytics_manager=analytics,
            show_trails=args.trails or config.visualization.show_trails,
            show_speed=args.show_speed,
            detect_every=every,
        )
        frames, seconds = 0, 0.0
        try:
            frames, seconds = watch(
                source, pipeline, window, writer, analytics.recorder, config.video.fps_limit
            )
        finally:
            if writer and not analytics.attempt(writer.close):
                writer = None
            if window:
                window.close()
            analytics.finish()
            print_summary(analytics, writer, frames, seconds)
            # After the totals: nothing that goes wrong with a picture can cost them.
            save_pictures(args, analytics.analyzers)
        if analytics.problems:
            raise analytics.problems[0]


def watch(
    source: VideoSource,
    pipeline: Pipeline,
    window: Window | None,
    writer: VideoWriter | None,
    recorder: EventClipRecorder | None,
    fps_limit: float | None,
) -> tuple[int, float]:
    """Process frames until the video ends or someone stops it.

    Returns how many frames, and how many seconds that took.
    """
    frames, camera_is_down, reached_the_end = 0, False, False
    started = last_message = time.monotonic()
    # Drawing is the slowest part after YOLO, so skip it when nobody will see it.
    draw = bool(window or writer or recorder)
    try:
        while True:
            frame_started = time.monotonic()
            ok, frame = source.read()
            if not ok or frame is None:
                if not source.is_live:
                    reached_the_end = True
                    break
                if not camera_is_down:
                    logger.warning("No picture from %s. Trying until it is back", source.name)
                camera_is_down = True
                if window and not window.wait(1.0):
                    break
                if not window:
                    time.sleep(1.0)
                continue
            camera_is_down = False
            frames += 1

            result = pipeline.process_frame(frame, annotate=draw, timestamp=source.timestamp)
            if writer:
                writer.write(result.frame, source.timestamp)
            status = f"{result.fps:.0f} fps   {len(result.tracks)} in view"
            if window and not window.show(result.frame, status):
                break

            now = time.monotonic()
            if now - last_message > PROGRESS_EVERY_S:
                last_message = now
                share = f" of {source.total_frames:,}" if source.total_frames else ""
                logger.info("%s%s frames, %.0f fps", f"{frames:,}", share, result.fps)
            if fps_limit:
                time.sleep(max(0.0, 1 / fps_limit - (now - frame_started)))
    except KeyboardInterrupt:
        logger.info("Stopped")
    if reached_the_end and not frames:
        raise OSError(f"no picture in {source.name} can be read. It may be damaged")
    if reached_the_end:
        # In seconds, because phones and screen recorders leave out frames.
        length = source.total_frames / source.fps
        if source.timestamp + 1 / source.fps < 0.9 * length:
            ended, whole = how_long(source.timestamp), how_long(length)
            logger.warning("%s ended after %s of %s; it may be damaged", source.name, ended, whole)
    return frames, time.monotonic() - started


def say(text: str) -> None:
    """Print, if there is still somewhere to print to: the terminal may have been closed."""
    with contextlib.suppress(OSError):
        print(text, flush=True)


def print_summary(
    analytics: AnalyticsManager, writer: VideoWriter | None, frames: int, seconds: float
) -> None:
    """The totals, and the files that were saved along the way."""
    say(f"\n{analytics.report()}\n")
    if seconds:
        say(f"{frames:,} frames in {how_long(seconds)}, {frames / seconds:.1f} a second")

    if writer and writer.frames_written:
        say(f"Saved {writer.path}")
    for exporter in analytics.exporters:
        for path in exporter.files:
            say(f"Saved {path}")
    for path in analytics.recorder.clips if analytics.recorder else []:
        say(f"Saved {path}")


def save_pictures(args: argparse.Namespace, analyzers: list[Analyzer]) -> None:
    """The heatmap and the strip, which are only complete at the end."""
    for analyzer in analyzers:
        if isinstance(analyzer, HeatmapAccumulator):
            saved = analyzer.save(args.heatmap)
            nothing = "No heatmap saved, because no vehicle was seen"
            say(f"Saved {args.heatmap}" if saved else nothing)
    strips = [a for a in analyzers if isinstance(a, LineStrip) and a.columns]
    if strips:
        save_picture(args.strip, np.concatenate([strip.render() for strip in strips]))
        full = f" (it shows the first {how_long(strips[0].seconds)})" if strips[0].is_full else ""
        say(f"Saved {args.strip}{full}")


def end_by(signum: int) -> None:
    """End the way a stopped program should. A shell then also stops a loop over many videos."""
    with contextlib.suppress(OSError):
        sys.stdout.flush()
    signal.signal(signum, signal.SIG_DFL)
    signal.raise_signal(signum)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    setup_logging(args.log_level)
    if hasattr(sys.stdout, "reconfigure"):  # a name Windows can't print must not cost the totals
        sys.stdout.reconfigure(errors="replace")

    # Ctrl+C, `kill`, a shutdown and a closed terminal all save everything first.
    stopped_by: list[int] = []

    def stop(signum, frame) -> None:
        stopped_by.append(signum)
        if len(stopped_by) != 2:  # a second Ctrl+C must not interrupt the saving; a third one may
            raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)  # Windows has no SIGHUP
        if number and signal.getsignal(number) != signal.SIG_IGN:  # nohup ignores it, so do we
            signal.signal(number, stop)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, cv2.error) as problem:
        print(f"flowcount: {problem}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass  # stopped before the first frame, so there is nothing to save
    if stopped_by:
        end_by(stopped_by[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
