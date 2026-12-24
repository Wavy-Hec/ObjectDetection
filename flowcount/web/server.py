"""FlowCount's web dashboard (FastAPI).

One background thread runs the same Pipeline as the command line and publishes
the latest picture and numbers. Web requests only ever read those, so any number
of slow viewers can't hold up the counting.

  GET  /             the page
  GET  /video        live picture (MJPEG)
  GET  /frame.jpg    latest picture; ?clean=true without anything drawn on it
  GET  /heatmap.jpg  where vehicles spend their time
  GET  /api/stats    latest numbers (/ws/stats pushes the same over a websocket)
  GET  /api/layout   the counting lines and zones
  PUT  /api/layout   change them
  GET  /healthz      200 while all is well, 503 when something is wrong

Without --input it shows the sample clip, which needs no YOLO and no GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import sample
from ..analytics import (
    ALERTS,
    AnalyticsManager,
    Event,
    HeatmapAccumulator,
    LineCrossingCounter,
    Zone,
)
from ..analytics.base import ENDED_BY_EXIT, how_long
from ..config import AppConfig
from ..layout import Layout
from ..logging_config import setup_logging
from ..options import (
    add_shared_arguments,
    add_webhook_argument,
    build_detector,
    build_tracker,
    is_same_file,
    layout_file,
    open_exporters,
    open_source,
    pick_detect_every,
    resolve_config,
    usual_layout,
)
from ..pipeline import Pipeline, ProcessResult
from ..video_source import VideoSource, create_video_source
from ..visualization import FONT_FILE

logger = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent / "static"

EVENTS_KEPT = 30
HEATMAP_EVERY_S = 2.0
NO_SIGNAL_AFTER_S = 5.0
SAMPLE_PAUSE_S = 5.0  # between the end of the sample clip and its next start

# The chart has one column for each of these many seconds. A camera gets one per
# minute; for a video, the first that makes 20 columns or fewer.
COLUMN_SECONDS = (5, 10, 30, 60, 300, 600, 1800, 3600)
CAMERA_COLUMN_S = 60
COLUMNS_KEPT = 60

# Pictures for the page are shrunk to this width. Counting uses the full size;
# sending a 4K camera at full size would take about 280 Mbit/s per viewer.
STREAM_WIDTH = 1280
JPEG_QUALITY = 80


class DashboardEngine:
    """Counts on a background thread and keeps the latest results for the web pages."""

    def __init__(
        self,
        source: VideoSource,
        detector,
        layout: Layout,
        config: AppConfig | None = None,
        layout_file: Path | None = None,
        detect_every: int | None = 1,
        open_exporters: Callable[[], list] = list,
        is_sample: bool = False,
    ):
        """
        Args:
            layout_file: Where edited lines and zones are saved; None keeps them
                in memory only.
            detect_every: Run the detector on every Nth frame. None measures
                what this computer can keep up with.
            open_exporters: Makes the exporters. Called again each time a video
                is counted from the start.
            is_sample: Start over, from zero, when the video has ended.
        """
        self.source = source
        self.detector = detector
        self.config = config or AppConfig()
        self.layout = layout.scaled_to(source.width, source.height)
        self.layout_file = layout_file
        self.detect_every = detect_every
        self.open_exporters = open_exporters
        self.is_sample = is_sample
        self.duration = source.total_frames / source.fps  # 0 for a camera
        self.column_s = CAMERA_COLUMN_S
        if self.duration:
            fits = (s for s in COLUMN_SECONDS if self.duration / s <= 20)
            self.column_s = next(fits, COLUMN_SECONDS[-1])

        # Used by the worker thread only.
        self.pipeline: Pipeline | None = None
        self.analytics = AnalyticsManager()
        self.heatmap = HeatmapAccumulator()
        self._heatmap_at = 0.0
        self._since = 0.0  # when counting started
        self._time = 0.0  # of the latest frame
        self._events: deque[dict] = deque(maxlen=EVENTS_KEPT)
        self._history: deque[list] = deque(maxlen=COLUMNS_KEPT)  # [start, in, out]
        self._finished_at = 0.0
        self._unused_frame: np.ndarray | None = None  # YOLO failed on it, so try it again

        # Written by the worker and read by web requests, or the other way
        # round. Always under the lock.
        self._lock = threading.Lock()
        self._new_layout: Layout | None = None
        self._layout_version = 0  # goes up with every change, so that open pages notice
        self._stats: dict = {}
        self._jpeg: bytes | None = None
        self._clean_frame: np.ndarray | None = None
        self._heatmap_jpeg: bytes | None = None
        self._seq = 0  # goes up by one with every new picture
        self._last_frame_at: float | None = None
        self._no_picture = False
        self._error: str | None = None
        self._finished = False
        self._incomplete: str | None = None  # why the final counts are too low, if they are
        self.closing = False  # the program is about to end, so the video streams should, too

        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start counting. Returns at once: loading a model can take a while."""
        self._running = True
        self._thread = threading.Thread(target=self._work, name="counting", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None or not self._running:
            return  # not started, or stopped already
        self._running = False
        self._thread.join(timeout=5.0)
        if self._thread.is_alive() and not self._finished:  # it waits for a silent camera
            self._finished = True
            self.analytics.finish()

    def _work(self) -> None:
        # A video is played at its own speed. A camera sets the pace itself: waiting here as well
        # would leave no time to catch up after a slow frame.
        period = 0.0 if self.source.is_live else 1.0 / self.source.fps
        while self._running:
            started = time.monotonic()
            problem = None
            try:
                self._load()
                if self._running:  # or somebody stopped it meanwhile, so leave the files alone
                    self.tick()
            except Exception as error:  # keep the page alive, and tell its viewers
                problem = str(error) or type(error).__name__
                if problem != self._error:
                    logger.exception("could not process a frame")
            with self._lock:
                self._error = problem
            time.sleep(1.0 if problem else max(0.0, period - (time.monotonic() - started)))
        # Closed on the thread that uses them: OpenCV can crash if a camera is
        # closed while another thread is still reading from it.
        self.source.release()
        if not self._finished:
            self.analytics.finish()

    def tick(self) -> None:
        """Process one frame and publish the results."""
        self._use_new_layout()
        if self._finished:
            if not self.is_sample or time.monotonic() < self._finished_at + SAMPLE_PAUSE_S:
                return
            self._start_over()
        if self.pipeline is None:
            self._begin()  # may fail, so do it before using up a frame
        assert self.pipeline is not None

        frame, self._unused_frame = self._unused_frame, None
        if frame is None:
            ok, frame = self.source.read()
            with self._lock:
                self._no_picture = not ok
            if not ok or frame is None:
                if not self.source.is_live:
                    self._finish()
                return
        if self.detect_every is None:
            self.detect_every = pick_detect_every(self.detector, frame, self.source.fps)
            self.pipeline.detect_every = self.detect_every
        frames_before = self.pipeline.frame_index
        try:
            result = self.pipeline.process_frame(frame, timestamp=self.source.timestamp)
        except Exception as problem:
            if self.pipeline.frame_index == frames_before and not self.source.is_live:
                self._unused_frame = frame  # a video waits here until YOLO works again
            else:
                with self._lock:
                    self._incomplete = str(problem) or type(problem).__name__
            raise
        self._time = self.source.timestamp
        self._remember(result.events)

        now = time.monotonic()
        heatmap_jpeg = self._heatmap_jpeg
        if now - self._heatmap_at >= HEATMAP_EVERY_S:
            self._heatmap_at = now
            heatmap_jpeg = to_jpeg(self.heatmap.overlay(frame))

        stats = self._numbers(result)
        jpeg = to_jpeg(result.frame)
        with self._lock:
            self._stats, self._jpeg, self._heatmap_jpeg = stats, jpeg, heatmap_jpeg
            self._clean_frame = frame
            self._last_frame_at = now
            self._seq += 1

    def _load(self) -> None:
        """Before any file is opened: a typo in the model's name must not empty old results."""
        if hasattr(self.detector, "load"):
            self.detector.load()

    def _begin(self) -> None:
        """Set everything to zero. Runs on the worker, because it may load the model."""
        self._load()
        exporters = self.open_exporters()
        self.heatmap = HeatmapAccumulator()
        self._heatmap_at = float("-inf")
        self.analytics = AnalyticsManager(self._analyzers(), exporters)
        self.pipeline = Pipeline(
            self.detector,
            build_tracker(self.config),
            analytics_manager=self.analytics,
            detect_every=self.detect_every or 1,
            show_trails=self.config.visualization.show_trails,
        )
        self._since = time.time()
        self._events.clear()
        self._history.clear()

    def _analyzers(self) -> list:
        max_age = self.config.tracker.max_age
        return [*self.layout.analyzers(max_age, previous=self.analytics.analyzers), self.heatmap]

    def _use_new_layout(self) -> None:
        """Switch to edited lines, if there are any. Never in the middle of a frame."""
        with self._lock:
            new, self._new_layout = self._new_layout, None
        if not new or not self.pipeline:
            return
        if self.source.is_live:
            self._remember(self.analytics.replace(self._analyzers()))
            return
        try:
            self._start_over()
        except Exception:
            with self._lock:
                self._new_layout = self._new_layout or new  # try again
            raise

    def _start_over(self) -> None:
        """Count a video again from its first frame."""
        self.source.rewind()  # first, because this fails if the file has been moved
        if hasattr(self.detector, "rewind"):
            self.detector.rewind()
        if not self._finished:
            self.analytics.discard()
        self.analytics = AnalyticsManager()
        self.pipeline = None
        self._unused_frame = None
        with self._lock:
            self._finished = False
            self._incomplete = None

    def _finish(self) -> None:
        """The video has ended."""
        self._remember(self.analytics.finish())
        problem = str(self.analytics.problems[0]) if self.analytics.problems else None
        if self._time + 1 / self.source.fps < 0.9 * self.duration:
            ended, whole = how_long(self._time), how_long(self.duration)
            problem = f"{self.source.name} ended after {ended} of {whole}; it may be damaged"
            logger.warning(problem)
        self._finished_at = time.monotonic()
        with self._lock:
            self._finished = True
            self._incomplete = self._incomplete or problem
            self._stats = {**self._stats, "events": list(self._events)}

    def _remember(self, events: list[Event]) -> None:
        column = self._time // self.column_s * self.column_s
        while self._history and self._history[-1][0] > column:
            self._history.pop()  # the computer's clock was set back
        if not self._history or self._history[-1][0] != column:
            self._history.append([column, 0, 0])
        for event in events:
            if event.kind in ENDED_BY_EXIT:
                continue
            if event.kind == "line_cross":
                self._history[-1][1 if event.data["direction"] == "in" else 2] += 1
            self._events.append(
                {
                    "time": self._time,
                    "kind": event.kind,
                    "text": event.summary(),
                    "where": event.data.get("line") or event.data.get("zone"),
                    "alert": event.kind in ALERTS,
                }
            )

    def _numbers(self, result: ProcessResult) -> dict:
        lines = [a for a in self.analytics.analyzers if isinstance(a, LineCrossingCounter)]
        by_class: dict[str, dict[str, int]] = {}
        for line in lines:
            for way in ("in", "out"):
                for label, n in line.counts[way].items():
                    by_class.setdefault(label, {"in": 0, "out": 0})[way] += n
        return {
            "since": self._since,
            "time": self._time,
            "fps": round(result.fps, 1),
            "frame": result.frame_index,
            "detect_every": self.detect_every,
            "tracks": len(result.tracks),
            "counts": {
                "in": sum(line.total_in for line in lines),
                "out": sum(line.total_out for line in lines),
                "by_class": by_class,
            },
            "lines": [
                {"name": line.name, "in": line.total_in, "out": line.total_out} for line in lines
            ],
            "zones": self._zones(),
            "history": [list(column) for column in self._history],
            "events": list(self._events),
        }

    def _zones(self) -> list[dict]:
        zones = [a for a in self.analytics.analyzers if isinstance(a, Zone)]
        return [
            {
                "name": zone.name,
                "inside": zone.inside,
                "longest_s": round(zone.longest_stay, 1),
                "alert": zone.alert,
            }
            for zone in zones
        ]

    @property
    def mode(self) -> str:
        """sample, video or camera."""
        if self.is_sample:
            return "sample"
        return "camera" if self.source.is_live else "video"

    def status(self) -> str:
        """warming, ok, no signal, finished or error."""
        if self._error or (self._finished and self._incomplete):
            return "error"
        if self._finished:
            return "finished"
        if self._last_frame_at is None:
            return "no signal" if self._no_picture else "warming"
        silent = time.monotonic() - self._last_frame_at > NO_SIGNAL_AFTER_S
        return "no signal" if silent and self.source.is_live else "ok"

    def stats(self) -> dict:
        with self._lock:
            return {
                "status": self.status(),
                "error": self._error or (self._incomplete if self._finished else None),
                "mode": self.mode,
                "source": self.source.name,
                "duration": self.duration,
                "column_s": self.column_s,
                "layout_version": self._layout_version,
                **self._stats,
            }

    def latest(self) -> tuple[int, bytes | None]:
        """(number, JPEG) of the newest picture; the number tells viewers if it is new."""
        with self._lock:
            return self._seq, self._jpeg

    def clean_jpeg(self) -> bytes | None:
        """The newest picture without anything drawn on it."""
        with self._lock:
            frame = self._clean_frame
        return to_jpeg(frame)

    def heatmap_jpeg(self) -> bytes | None:
        with self._lock:
            return self._heatmap_jpeg

    def change_layout(self, layout: Layout) -> None:
        """Use another layout from the next frame on, and save it if there is a file for it."""
        layout = layout.scaled_to(self.source.width, self.source.height)
        with self._lock:  # around both, so that the file and the count can't differ
            if self.layout_file:
                layout.save(self.layout_file)
            self.layout = self._new_layout = layout
            self._layout_version += 1


def to_jpeg(picture: np.ndarray | None) -> bytes | None:
    if picture is None:
        return None
    height, width = picture.shape[:2]
    if width > STREAM_WIDTH:
        size = (STREAM_WIDTH, round(height * STREAM_WIDTH / width))
        picture = cv2.resize(picture, size, interpolation=cv2.INTER_LINEAR)  # AREA is 3x slower
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return data.tobytes() if ok else None


def sample_engine() -> DashboardEngine:
    """The clip that comes with FlowCount, with the boxes that YOLO found in it earlier."""
    source = create_video_source(str(sample.VIDEO))
    source.name = "I-580 in Richmond, California"
    return DashboardEngine(
        source, sample.RecordedBoxes(), Layout.load(sample.LAYOUT), is_sample=True
    )


def engine_for(args: argparse.Namespace) -> DashboardEngine:
    """What the options ask for."""
    config = resolve_config(args)
    source = open_source(args, config)
    file = Path(args.layout) if args.layout else layout_file(source)
    if args.export_csv and is_same_file(args.export_csv, args.input):
        raise ValueError(f"{args.export_csv} is the input video itself, and would be overwritten")

    keep_up = args.live and source.is_live
    return DashboardEngine(
        source,
        build_detector(args, config),
        Layout.load(file) if args.layout and file.exists() else usual_layout(args, source),
        config,
        layout_file=file,
        detect_every=args.detect_every or (None if keep_up else 1),
        open_exporters=lambda: open_exporters(args, source),
    )


def build_app(
    engine: DashboardEngine | None = None,
    read_only: bool = False,
    allowed_hosts: Sequence[str] = ("*",),
) -> FastAPI:
    """The dashboard for an engine; for the sample clip if none is given.

    Args:
        read_only: Refuse layout changes. For when strangers can reach the page.
        allowed_hosts: Names this server may be addressed by. Anything else is
            refused, which stops other websites from reading a local camera
            through the visitor's own browser ("DNS rebinding").
    """
    engine = engine or sample_engine()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start()
        yield
        engine.stop()

    app = FastAPI(title="FlowCount", lifespan=lifespan)
    app.state.engine = engine
    app.mount("/static", StaticFiles(directory=STATIC))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    def picture(jpeg: bytes | None) -> Response:
        if jpeg is None:
            return Response("no picture yet", status_code=503)
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/font.ttf", include_in_schema=False)
    def font():
        return FileResponse(FONT_FILE, headers={"Cache-Control": "max-age=86400"})

    @app.get("/frame.jpg")
    def frame_jpg(clean: bool = False):
        return picture(engine.clean_jpeg() if clean else engine.latest()[1])

    @app.get("/heatmap.jpg")
    def heatmap_jpg():
        return picture(engine.heatmap_jpeg())

    @app.get("/api/stats")
    def stats():
        return engine.stats()

    @app.get("/healthz")
    def healthz():
        status = engine.stats()["status"]
        healthy = status in ("ok", "warming", "finished")
        return JSONResponse({"status": status}, status_code=200 if healthy else 503)

    def layout_answer() -> dict:
        saved_in = str(engine.layout_file) if engine.layout_file else None
        return {
            **engine.layout.to_dict(),
            "mode": engine.mode,
            "read_only": read_only,
            "saved_in": saved_in,
        }

    @app.get("/api/layout")
    def get_layout():
        return layout_answer()

    @app.put("/api/layout")
    def put_layout(data: dict = Body()):  # noqa: B008 (FastAPI's way to read a JSON body)
        if read_only:
            raise HTTPException(403, "this dashboard is read-only")
        try:
            engine.change_layout(Layout.from_dict(data))
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from problem
        except OSError as problem:
            raise HTTPException(500, f"could not save the layout: {problem}") from problem
        return layout_answer()

    @app.get("/video")
    def video():
        # Chrome shows a picture only once the next one is announced. So do that right
        # away: after a video has ended there is no next one, and the page stays black.
        head = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"

        async def pictures():
            shown = 0
            yield head
            while not engine.closing:
                number, jpeg = engine.latest()
                if jpeg and number != shown:
                    shown = number
                    yield jpeg + b"\r\n" + head
                await asyncio.sleep(0.02)

        return StreamingResponse(pictures(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/stats")
    async def push_stats(socket: WebSocket):
        # A browser lets any website open a websocket to this computer, and says which one
        # it is ("null" if that is hidden). Other programs don't say, and may read.
        asking = socket.headers.get("origin")
        known = asking is None or urlsplit(asking).hostname in allowed_hosts
        if not known and "*" not in allowed_hosts:
            await socket.close(1008)
            return
        await socket.accept()
        try:
            while True:
                await socket.send_json(engine.stats())
                await asyncio.sleep(0.2)
        except (WebSocketDisconnect, RuntimeError):
            pass  # the viewer left

    return app


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="flowcount-web",
        description="Count traffic and watch it in the browser.",
        epilog="Defaults are in config.yaml.",
    )
    parser.add_argument(
        "--input",
        "-i",
        help="a video file, 0 for a webcam, or rtsp://... Without it you see the sample clip that "
        "comes with FlowCount, which needs no YOLO",
    )
    parser.add_argument(
        "--layout",
        metavar="FILE",
        help="lines and zones: read at the start, and saved when you edit them on the page "
        "(default: the name of the video with .layout.yaml)",
    )
    parser.add_argument("--export-csv", metavar="FILE", help="save every vehicle and event as CSV")
    parser.add_argument("--export-db", metavar="FILE", help="the same in a SQLite database")
    add_webhook_argument(parser)
    parser.add_argument("--read-only", action="store_true", help="don't allow editing on the page")
    parser.add_argument(
        "--host", default="127.0.0.1", help="0.0.0.0 lets other computers in (default: 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, default=8000, help="default: 8000")
    add_shared_arguments(parser)
    args = parser.parse_args(argv)
    if not args.input:  # the sample clip has its lines, its boxes and nothing to save
        for name, value in vars(args).items():
            if value not in (None, False) and name not in ("host", "port", "read_only"):
                parser.error(f"--{name.replace('_', '-')} needs --input")
    return args


def main() -> None:
    import uvicorn

    args = parse_arguments()
    setup_logging()
    try:
        # The port first. A second FlowCount by mistake would otherwise start counting, and empty
        # the files the first one is writing, before it finds out that the port is taken.
        family = socket.AF_INET6 if ":" in args.host else socket.AF_INET
        door = socket.create_server((args.host, args.port), family=family)
    except (OSError, OverflowError) as problem:
        sys.exit(f"flowcount-web: can't use port {args.port}, is it taken? ({problem})")
    try:
        engine = engine_for(args) if args.input else sample_engine()
    except (OSError, ValueError) as problem:
        sys.exit(f"flowcount-web: {problem}")

    this_computer = ["127.0.0.1", "localhost", "[::1]", "::1"]
    is_private = args.host in this_computer
    here = "localhost" if is_private or args.host in ("0.0.0.0", "::") else args.host
    print(f"\n  FlowCount is at http://{here}:{args.port}  (Ctrl+C stops it)")
    if not is_private:
        print(f"  Others in your network: http://<the address of this computer>:{args.port}")
    print()
    # A closed terminal should save everything, like Ctrl+C. After nohup it should do nothing.
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, lambda *_: signal.raise_signal(signal.SIGTERM))

    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            engine.closing = True  # uvicorn waits for open video streams, and calls them errors
            super().handle_exit(sig, frame)

    app = build_app(engine, args.read_only, this_computer if is_private else ["*"])
    config = uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
    with contextlib.suppress(KeyboardInterrupt):
        Server(config).run(sockets=[door])
    engine.stop()  # uvicorn leaves this out after a second Ctrl+C
