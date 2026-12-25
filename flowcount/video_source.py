"""Reads frames from a webcam, a video file or a network camera.

``create_video_source()`` returns the right class for an address. In all of them, ``read()``
returns the next frame, and ``timestamp`` is the time of that frame.
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
import threading
import time
import zlib
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

STREAM_SCHEMES = ("rtsp", "rtsps", "rtmp", "rtmps", "http", "https", "udp", "tcp")


class VideoSourceError(OSError):
    """A camera or video could not be opened."""


class VideoSource(ABC):
    """Something that delivers frames. Use it in a ``with`` block, or call release()."""

    name: str  # for messages and files, without passwords
    width: int
    height: int
    fps: float
    is_live: bool  # True for a camera, False for a video file
    total_frames: int = 0  # 0 when unknown
    timestamp: float = 0.0  # of the latest frame: seconds into a file, clock time for a camera

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]:
        """The next frame, as (True, frame), or (False, None) if there is none."""

    @abstractmethod
    def release(self) -> None:
        """Close the camera or file."""

    def rewind(self) -> None:
        """Start again from the first frame. This only works with a video file."""
        raise NotImplementedError(f"{self.name} can't be played again")

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class CameraSource(VideoSource):
    """A webcam or network camera. If the connection is lost, it is opened again."""

    is_live = True

    # How often read() tries to open a lost camera again before it returns (False, None), and
    # the seconds before the first attempt. The wait doubles each time.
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

    def _next(self) -> np.ndarray | None:
        """The next frame of this connection, or None if it is lost."""
        ok, frame = self.cap.read()
        return frame if ok else None

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = self._next()
        for attempt in range(self.ATTEMPTS):
            if frame is not None:
                break
            logger.warning("Lost %s, reconnecting", self.name)
            time.sleep(self.FIRST_WAIT_S * 2**attempt)
            self.cap.release()
            try:
                self.cap = self._open()
            except VideoSourceError:
                continue
            frame = self._next()
        self.timestamp = time.time()
        return frame is not None, frame

    def release(self) -> None:
        self.cap.release()


class WebcamSource(CameraSource):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: float = 30):
        """The camera may use another size or frame rate, if it doesn't have these."""
        self.index = index
        self.wanted = {
            # Without MJPG, most webcams send large frames only at a low rate.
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

    # Without these limits, a camera that doesn't answer can block the program for minutes.
    TIMEOUT_MS = 5000

    def __init__(self, url: str):
        self.url = url
        super().__init__(_without_password(url), usual_fps=30)

    def _open(self) -> cv2.VideoCapture:
        limits = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.TIMEOUT_MS]
        limits += [cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.TIMEOUT_MS]
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, limits)
        if not cap.isOpened():
            raise VideoSourceError(f"cannot open {self.name}: check the address and the camera")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _next(self) -> np.ndarray | None:
        started = time.monotonic()
        frame = super()._next()
        # When the time is up, OpenCV may still return an old frame that was left in its decoder.
        return frame if time.monotonic() - started < self.TIMEOUT_MS / 1000 else None


class HlsSource(StreamSource):
    """A camera on the web that sends its video in pieces (HLS, with .m3u8 in the address).

    A piece is some seconds long and arrives at once. Then nothing comes until the next one is
    ready. So this hands out the frames at the speed at which they were filmed, by the times in
    the stream. The picture is 10 to 40 seconds old.
    """

    # The next piece takes longer than a frame from another camera.
    TIMEOUT_MS = 15_000

    # A new connection starts some pieces back, with frames that were already shown. They are
    # skipped, so that no vehicle counts twice. This many of the last frames are remembered.
    REMEMBERED = 3000

    # When a piece comes late, the video plays up to this much faster until it is on time again.
    CATCH_UP_SPEED = 1.5

    # If it is later than this, or if this much video is missing, it goes on from there instead.
    OUT_OF_STEP_S = 3.0

    _time_in_stream = 0.0  # of the last frame
    _due = _shown = -math.inf  # when that frame should have been handed out, and when it was

    def __init__(self, url: str):
        self._recent: deque[int] = deque(maxlen=self.REMEMBERED)  # checksums of the last frames
        super().__init__(url)

    def _open(self) -> cv2.VideoCapture:
        self._is_new_connection = True
        return super()._open()

    def _next(self) -> np.ndarray | None:
        frame = super()._next()
        repeats = len(self._recent) if self._is_new_connection else 0  # there can't be more
        while repeats and frame is not None and _checksum(frame) in self._recent:
            frame, repeats = super()._next(), repeats - 1
        if frame is not None:
            self._is_new_connection = False
            self._recent.append(_checksum(frame))
        return frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = super().read()
        if ok:
            self._wait_for_its_turn(self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            # When it was due, not when it came. Otherwise vehicles would seem to drive faster
            # while the video catches up.
            self.timestamp = time.time() - (time.monotonic() - self._due)
        return ok, frame

    def _wait_for_its_turn(self, time_in_stream: float) -> None:
        now = time.monotonic()
        step = time_in_stream - self._time_in_stream  # how much later it was filmed than the last
        self._time_in_stream = time_in_stream
        self._due += step
        if not 0 <= step <= self.OUT_OF_STEP_S or now - self._due > self.OUT_OF_STEP_S:
            step, self._due, self._shown = 0.0, now, now
        self._shown = max(now, self._due, self._shown + step / self.CATCH_UP_SPEED)
        time.sleep(self._shown - now)


class VideoFileSource(VideoSource):
    is_live = False

    def __init__(self, path: str):
        """``path`` can also be the web address of a video file."""
        self.path = path
        self.name = _without_password(Path(path).name)
        self.cap = self._open()
        self.width, self.height = _size(self.cap)
        self.fps = _fps(self.cap, self.name, usual=30)
        # A .webm file can have a rate of 1000, which _fps() replaces. Its frame count is then in
        # milliseconds, too. So work out the length in seconds first.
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
            # The times in the file, because phones and screen recorders film at an uneven rate.
            # A file without them always gives 0. Then go by the frame rate.
            time_in_file = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if self._frames_read == 0:
                self.timestamp = max(0.0, time_in_file)
            elif time_in_file > self.timestamp:
                self.timestamp = time_in_file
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
        reopened = self._open()  # if this fails, the open file can still be read
        self.cap.release()
        self.cap = reopened
        self._frames_read = 0

    def release(self) -> None:
        self.cap.release()


class LatestFrameGrabber(VideoSource):
    """Wraps a camera so that ``read()`` always returns its newest frame.

    If a computer is slower than the camera, unread frames pile up and the video falls
    further and further behind. This reads them on a separate thread and keeps only the newest one.
    """

    is_live = True

    # While the camera is lost, the thread waits between attempts. The wait starts at
    # CameraSource.FIRST_WAIT_S and doubles each time, up to this many seconds.
    LONGEST_WAIT_S = 10.0

    def __init__(self, source: VideoSource, read_timeout: float = 1.0):
        """
        Args:
            source: The camera. The grabber takes it over, and closes it.
            read_timeout: Seconds read() waits for a new frame before it
                returns (False, None). The thread goes on trying.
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
        wait = CameraSource.FIRST_WAIT_S
        while not self._stopped:
            ok, frame = self._source.read()
            if not ok or frame is None:
                time.sleep(wait)
                wait = min(wait * 2, self.LONGEST_WAIT_S)
                continue
            wait = CameraSource.FIRST_WAIT_S
            with self._changed:
                self._newest = (frame, self._source.timestamp)
                self._changed.notify_all()
        # OpenCV can crash if a camera is closed while another thread is reading from it. So this
        # thread closes it, and release() only asks for that.
        self._source.release()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Wait for a frame newer than the last one returned."""
        with self._changed:
            self._changed.wait_for(
                lambda: self._newest is not None or self._stopped, self._read_timeout
            )
            if self._newest is None:
                return False, None
            frame, self.timestamp = self._newest
            self._newest = None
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
    scheme, separator, _ = text.lower().partition("://")
    if separator and scheme in STREAM_SCHEMES and not _is_file_on_the_web(text):
        return HlsSource(text) if ".m3u8" in text.lower() else StreamSource(text)
    return VideoFileSource(text)


def _is_file_on_the_web(url: str) -> bool:
    """True if this is the address of a video file. Only a file has a number of frames."""
    if not url.lower().startswith("http"):
        return False
    probe = cv2.VideoCapture(url)  # without a time limit: some web servers are slow
    frames = probe.get(cv2.CAP_PROP_FRAME_COUNT)
    probe.release()
    return frames > 0


def _size(cap: cv2.VideoCapture) -> tuple[int, int]:
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def _fps(cap: cv2.VideoCapture, name: str, usual: float) -> float:
    """The frame rate, with its decimals: at 29 instead of 29.97, saved video plays 3% slower."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    if 0 < fps < 1000:  # 1000 means that the file has its times in milliseconds
        return float(fps)
    logger.warning("%s doesn't say its frame rate; assuming %.4g", name, usual)
    return float(usual)


def _checksum(frame: np.ndarray) -> int:
    """The same number for the same picture. Every 8th pixel in both directions is enough."""
    return zlib.crc32(frame[::8, ::8].tobytes())


def _without_password(address: str) -> str:
    """The address as it may appear in logs, file names and the dashboard."""
    # rtsp://admin:secret@camera/1 becomes rtsp://camera/1.
    address = re.sub(r"(?<=://)[^/]*@", "", address)
    # Passwords and tokens can also be in the rest of the address:
    #   http://camera/video?token=secret&size=2
    #   rtsp://camera/user=admin&password=secret&channel=1
    #   rtsp://recorder/user=admin_password=secret_channel=1
    names = r"pas\w*|pwd|psw|token|key|auth|sig\w*"
    end = r"[&/?]|_[a-z]+=|$"  # where the secret ends
    return re.sub(rf"(?i)((?:{names})=).*?(?={end})", r"\1***", address)
