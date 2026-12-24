"""FlowCount's web dashboard (FastAPI) and the ``flowcount-web`` command.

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
import signal
import socket
import sys
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..layout import Layout
from ..logging_config import setup_logging
from ..options import (
    add_shared_arguments,
    add_webhook_argument,
    build_detector,
    is_same_file,
    layout_file,
    open_exporters,
    open_source,
    resolve_config,
    usual_layout,
)
from ..visualization import FONT_FILE
from .engine import DashboardEngine, sample_engine

STATIC = Path(__file__).resolve().parent / "static"

STATS_EVERY_S = 0.2
CHECK_FOR_PICTURE_S = 0.02

# Names for --host that only this computer can reach.
THIS_COMPUTER = ["127.0.0.1", "localhost", "[::1]", "::1"]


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

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/font.ttf", include_in_schema=False)
    def font():
        return FileResponse(FONT_FILE, headers={"Cache-Control": "max-age=86400"})

    @app.get("/frame.jpg")
    def frame_jpg(clean: bool = False):
        return jpeg_response(engine.clean_jpeg() if clean else engine.latest()[1])

    @app.get("/heatmap.jpg")
    def heatmap_jpg():
        return jpeg_response(engine.heatmap_jpeg())

    @app.get("/video")
    def video():
        return StreamingResponse(
            video_stream(engine), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    @app.get("/api/stats")
    def stats():
        return engine.stats()

    @app.websocket("/ws/stats")
    async def push_stats(websocket: WebSocket):
        if not may_connect(websocket.headers.get("origin"), allowed_hosts):
            await websocket.close(1008)  # the code for "policy violation"
            return
        await websocket.accept()
        with contextlib.suppress(WebSocketDisconnect, RuntimeError):  # the viewer left
            while True:
                await websocket.send_json(engine.stats())
                await asyncio.sleep(STATS_EVERY_S)

    @app.get("/healthz")
    def healthz():
        status = engine.stats()["status"]
        healthy = status in ("ok", "warming", "finished")
        return JSONResponse({"status": status}, status_code=200 if healthy else 503)

    @app.get("/api/layout")
    def get_layout():
        return {
            **engine.layout.to_dict(),
            "mode": engine.mode,
            "read_only": read_only,
            "saved_in": str(engine.layout_file) if engine.layout_file else None,
        }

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
        return get_layout()

    return app


def jpeg_response(jpeg: bytes | None) -> Response:
    if jpeg is None:
        return Response("no picture yet", status_code=503)
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


async def video_stream(engine: DashboardEngine):
    """Yield every new picture, as the parts of an MJPEG stream."""
    # Chrome shows a picture only when the header of the next one arrives. So send that
    # header right after the picture, or the last picture of a video is never shown.
    header = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    shown = 0
    yield header
    while not engine.closing:
        number, jpeg = engine.latest()
        if jpeg and number != shown:
            shown = number
            yield jpeg + b"\r\n" + header
        await asyncio.sleep(CHECK_FOR_PICTURE_S)


def may_connect(origin: str | None, allowed_hosts: Sequence[str]) -> bool:
    """True if a websocket may be opened from this origin.

    A browser lets any website open a websocket to this computer, and sends the
    website's address as the origin ("null" if it is hidden). Other programs
    send none, and are allowed.
    """
    if origin is None or "*" in allowed_hosts:
        return True
    return urlsplit(origin).hostname in allowed_hosts


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="flowcount-web",
        usage="flowcount-web [--input VIDEO] [options]",
        description="Count traffic and watch it in the browser.",
        epilog="A config.yaml in this folder changes the defaults.",
    )
    parser.add_argument(
        "--input",
        "-i",
        metavar="VIDEO",
        help="a video file, 0 for a webcam, or an rtsp:// address "
        "(default: the included sample clip, which needs no YOLO)",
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
        "--host",
        metavar="ADDRESS",
        default="127.0.0.1",
        help="0.0.0.0 lets other computers in (default: 127.0.0.1)",
    )
    parser.add_argument("--port", metavar="N", type=int, default=8000, help="default: 8000")
    add_shared_arguments(parser)
    args = parser.parse_args(argv)
    if not args.input:  # the sample clip has its own lines and boxes, and nothing is saved
        for name, value in vars(args).items():
            if value not in (None, False) and name not in ("host", "port", "read_only"):
                parser.error(f"--{name.replace('_', '-')} needs --input")
    return args


def engine_for(args: argparse.Namespace) -> DashboardEngine:
    """The engine for a video or camera, set up as the options say."""
    config = resolve_config(args)
    source = open_source(args, config)
    if args.export_csv and is_same_file(args.export_csv, args.input):
        raise ValueError(f"{args.export_csv} is the input video itself, and would be overwritten")

    file = Path(args.layout) if args.layout else layout_file(source)
    layout = Layout.load(file) if args.layout and file.exists() else usual_layout(args, source)
    measure = args.live and source.is_live
    return DashboardEngine(
        source,
        build_detector(args, config),
        layout,
        config,
        layout_file=file,
        detect_every=args.detect_every or (None if measure else 1),
        open_exporters=lambda: open_exporters(args, source),
    )


class Server(uvicorn.Server):
    """Ends the video streams when the program is stopped. Uvicorn alone would wait for them."""

    def __init__(self, config: uvicorn.Config, engine: DashboardEngine):
        super().__init__(config)
        self.engine = engine

    def handle_exit(self, sig, frame):
        self.engine.closing = True
        super().handle_exit(sig, frame)


def open_port(host: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        return socket.create_server((host, port), family=family)
    except (OSError, OverflowError) as problem:
        sys.exit(f"flowcount-web: can't use port {port}, is it taken? ({problem})")


def print_address(host: str, port: int) -> None:
    here = "localhost" if host in (*THIS_COMPUTER, "0.0.0.0", "::") else host
    print(f"\n  FlowCount is at http://{here}:{port}  (Ctrl+C stops it)")
    if host not in THIS_COMPUTER:
        print(f"  Others in your network: http://<the address of this computer>:{port}")
    print()


def main() -> None:
    args = parse_arguments()
    setup_logging()
    # Take the port before opening any files. If FlowCount is already running, this
    # fails here, and the files of the first one are not emptied.
    listener = open_port(args.host, args.port)
    try:
        engine = engine_for(args) if args.input else sample_engine()
    except (OSError, ValueError) as problem:
        sys.exit(f"flowcount-web: {problem}")
    print_address(args.host, args.port)

    # Closing the terminal sends SIGHUP: save everything, as for Ctrl+C. nohup ignores it.
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, lambda *_: signal.raise_signal(signal.SIGTERM))

    app = build_app(engine, args.read_only, THIS_COMPUTER if args.host in THIS_COMPUTER else ["*"])
    config = uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
    with contextlib.suppress(KeyboardInterrupt):
        Server(config, engine).run(sockets=[listener])
    engine.stop()  # uvicorn leaves this out after a second Ctrl+C
