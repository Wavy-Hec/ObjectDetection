"""Where frames come from: a webcam, a video file, or a network camera.

``create_video_source()`` picks the right one. They all work the same way:
``read()`` gives the next frame, and ``timestamp`` says when that frame was.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

STREAM_SCHEMES = tuple(
    f"{name}://" for name in ("rtsp", "rtsps", "rtmp", "rtmps", "http", "https", "udp", "tcp")
)


class VideoSourceError(OSError):
    """A camera or video could not be opened."""


class VideoSource(ABC):
    """Something that delivers frames. Use it in a ``with`` block, or call release()."""

    name: str  # for people
    width: int
    height: int
    fps: float
    is_live: bool  # a camera, as opposed to a file with an end
    total_frames: int = 0  # 0 when unknown
    timestamp: float = 0.0  # of the latest frame: seconds into a file, clock time for a camera

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]:
        """The next frame, as (True, frame), or (False, None) if there is none."""

    @abstractmethod
    def release(self) -> None:
        """Close it."""

    def rewind(self) -> None:
        """Start again from the first frame. Only a video file can."""
        raise NotImplementedError(f"{self.name} can't be played again")

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class CameraSource(VideoSource):
    """What webcams and network cameras share: if one drops out, it is opened again."""

    is_live = True

    # How often read() tries to reopen the camera before it returns (False, None),
    # and how long it waits first. The wait doubles each time. Calling read()
    # again tries again.
    ATTEMPTS = 3
    FIRST_WAIT_S = 0.5

    def __init__(self, name: str, usual_fps: float):
        self.name = name
        self.cap = self._open()
        self.width, self.height = _size(self.cap)
        self.fps = _fps(self.cap, name, usual_fps)
        logger.info("Opened %s: %dx%d at %.4g fps", name, self.width, self.height, self.fps)

    @abstractmethod
    def _open(self) -> cv2.VideoCapture:
        """Connect. Raises VideoSourceError if that fails."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.cap.read()
        for attempt in range(self.ATTEMPTS):
            if ok:
                break
            time.sleep(self.FIRST_WAIT_S * 2**attempt)
            logger.warning("Lost %s, reconnecting", self.name)
            self.cap.release()
            try:
                self.cap = self._open()
            except VideoSourceError:
                continue
            ok, frame = self.cap.read()
        self.timestamp = time.time()
        return ok, frame if ok else None

    def release(self) -> None:
        self.cap.release()


class WebcamSource(CameraSource):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: float = 30):
        """Size and fps are what we ask for; the camera may pick the closest it has."""
        self.index = index
        self.wanted = {
            # Without MJPG most webcams can only send large pictures slowly.
            cv2.CAP_PROP_FOURCC: cv2.VideoWriter.fourcc(*"MJPG"),
            cv2.CAP_PROP_BUFFERSIZE: 1,
            cv2.CAP_PROP_FRAME_WIDTH: width,
            cv2.CAP_PROP_FRAME_HEIGHT: height,
            cv2.CAP_PROP_FPS: fps,
        }
        super().__init__(f"webcam {index}", usual_fps=fps)

    def _open(self) -> cv2.VideoCapture:
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            raise VideoSourceError(f"cannot open {self.name}: is it connected, and not in use?")
        for setting, value in self.wanted.items():
            cap.set(setting, value)
        return cap


class StreamSource(CameraSource):
    """A network camera."""

    # Without limits a dead camera can block for minutes.
    TIMEOUT_MS = 5000

    def __init__(self, url: str):
        self.url = url
        super().__init__(_without_password(url), usual_fps=30)

    def _open(self) -> cv2.VideoCapture:
        limits = [
            *(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.TIMEOUT_MS),
            *(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.TIMEOUT_MS),
        ]
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, limits)
        if not cap.isOpened():
            raise VideoSourceError(f"cannot open {self.name}: check the address and the camera")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap


class VideoFileSource(VideoSource):
    is_live = False

    def __init__(self, path: str):
        """``path`` can also be the web address of a video file."""
        self.path = path
        self.name = _without_password(Path(path).name)
        self.cap = self._open()
        self.width, self.height = _size(self.cap)
        self.fps = _fps(self.cap, self.name, usual=30)
        seconds = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / (self.cap.get(cv2.CAP_PROP_FPS) or 1)
        self.total_frames = max(0, round(seconds * self.fps))
        self._frames_read = 0
        logger.info(
            "Opened %s: %dx%d at %.4g fps, %s frames",
            self.name,
            self.width,
            self.height,
            self.fps,
            self.total_frames or "unknown",
        )

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.cap.read()
        if ok:
            # Use the file's own clock: phones and screen recorders don't film
            # at an even rate. Some files have none; then count frames.
            own_time = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if self._frames_read == 0:
                self.timestamp = max(0.0, own_time)
            elif own_time > self.timestamp:
                self.timestamp = own_time
            else:
                self.timestamp += 1 / self.fps
            self._frames_read += 1
        return ok, frame

    def _open(self) -> cv2.VideoCapture:
        if "://" not in self.path and not os.path.exists(self.path):
            raise VideoSourceError(f"no such video: {self.path}")
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise VideoSourceError(f"cannot open {_without_password(self.path)}: is it a video?")
        if not cap.get(cv2.CAP_PROP_FRAME_WIDTH):
            raise VideoSourceError(f"no picture in {self.name} can be read. It may be damaged")
        return cap

    def rewind(self) -> None:
        """Start again from the first frame."""
        old, self.cap = self.cap, self._open()
        old.release()
        self._frames_read = 0

    def release(self) -> None:
        self.cap.release()


class LatestFrameGrabber(VideoSource):
    """Wraps a camera so that ``read()`` always gives its newest frame.

    A camera keeps sending whether or not we keep up. Read one by one, frames
    queue up and the picture falls further and further behind. This reads them
    on a thread of its own and keeps only the last one, so a slow computer skips
    frames instead of lagging.
    """

    is_live = True

    def __init__(self, source: VideoSource, read_timeout: float = 1.0):
        """
        Args:
            source: The camera. The grabber takes it over, and closes it.
            read_timeout: Seconds read() waits for a new frame before it
                returns (False, None). The thread keeps trying regardless.
        """
        self.name, self.fps = source.name, source.fps
        self.width, self.height = source.width, source.height
        self._source = source
        self._read_timeout = read_timeout
        self._changed = threading.Condition()
        self._newest: tuple[np.ndarray, float] | None = None  # frame, timestamp
        self._stopped = False
        self._thread = threading.Thread(target=self._grab, name="camera", daemon=True)
        self._thread.start()

    def _grab(self) -> None:
        pause = 0.5
        while not self._stopped:
            ok, frame = self._source.read()
            if not ok or frame is None:
                time.sleep(pause)  # an outage: try again, less and less often
                pause = min(pause * 2, 10.0)
                continue
            pause = 0.5
            with self._changed:
                self._newest = (frame, self._source.timestamp)
                self._changed.notify_all()
        # Closed here, not in release(): OpenCV can crash if a camera is closed
        # while another thread is still reading from it.
        self._source.release()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Wait for a frame newer than the last one returned."""
        with self._changed:
            self._changed.wait_for(
                lambda: self._newest is not None or self._stopped, self._read_timeout
            )
            if self._newest is None:
                return False, None
            (frame, self.timestamp), self._newest = self._newest, None
            return True, frame

    def release(self) -> None:
        self._stopped = True
        with self._changed:
            self._changed.notify_all()
        self._thread.join(timeout=2.0)


def create_video_source(
    source: int | str, *, webcam_width: int = 1280, webcam_height: int = 720, webcam_fps: float = 30
) -> VideoSource:
    """Open a webcam ("0"), a stream address ("rtsp://...") or a video file.

    Raises VideoSourceError if it can't be opened.
    """
    text = str(source)
    if text.isdigit():
        return WebcamSource(int(text), webcam_width, webcam_height, webcam_fps)
    if text.lower().startswith(STREAM_SCHEMES) and not _is_file_on_the_web(text):
        return StreamSource(text)
    return VideoFileSource(text)


def _is_file_on_the_web(url: str) -> bool:
    """A video file behind http has an end. A camera doesn't, and must be reconnected."""
    if not url.lower().startswith("http"):
        return False
    probe = cv2.VideoCapture(url)  # without a time limit: some web servers are slow
    frames = probe.get(cv2.CAP_PROP_FRAME_COUNT)
    probe.release()
    return frames > 0


def _size(cap: cv2.VideoCapture) -> tuple[int, int]:
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def _fps(cap: cv2.VideoCapture, name: str, usual: float) -> float:
    """Keep the decimals: rounding 29.97 to 29 makes saved video run 3% slow."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    if 0 < fps < 1000:  # 1000 only means that times are in milliseconds, as in .webm files
        return float(fps)
    logger.warning("%s doesn't say its frame rate; assuming %.4g", name, usual)
    return float(usual)


def _without_password(address: str) -> str:
    """rtsp://admin:secret@camera/1 -> rtsp://camera/1, for logs, files and the dashboard."""
    address = re.sub(r"(?<=://)[^/]*@", "", address)
    secret = r"(?i)((?:pas\w*|pwd|psw|token|key|auth|sig\w*)=)[^&/?]*?(?=_[a-z]+=|[&/?]|$)"
    return re.sub(secret, r"\1***", address)
