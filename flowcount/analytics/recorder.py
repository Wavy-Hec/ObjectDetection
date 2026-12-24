"""Saves a short video clip around each event.

The last few seconds are always kept in memory, so a clip can start shortly before
its event. Events close together share one clip.
"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from collections.abc import Container
from pathlib import Path

import cv2
import numpy as np

from ..video_writer import VideoWriter
from .base import Event

logger = logging.getLogger(__name__)


class EventClipRecorder:
    # Clips are shrunk to this width, because two seconds are always kept in memory. At
    # 30 fps that is about 170 MB. In 4K it would be 1.5 GB.
    MAX_WIDTH = 1280

    # On a busy road one event follows another. Start a new clip after this long.
    MAX_CLIP_S = 60.0

    def __init__(
        self,
        out_dir: str | Path,
        fps: float = 30.0,
        before_s: float = 2.0,
        after_s: float = 3.0,
        only: Container[str] | None = None,
    ):
        """
        Args:
            fps: Frame rate of the saved clips.
            before_s: Seconds to include before the event.
            after_s: Seconds to include after it.
            only: Kinds of event that get a clip, e.g. ``ALERTS`` (None = all).
        """
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.before_s = before_s
        self.after_s = after_s
        self.only = only
        self.clips: list[Path] = []
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._writer: VideoWriter | None = None
        self._event_at = 0.0

    def process(self, frame: np.ndarray, events: list[Event], timestamp: float) -> None:
        """Call this for every frame, with the events that happened in it."""
        frame = self._shrink(frame)
        event = next((e for e in events if self.only is None or e.kind in self.only), None)
        if event is not None:
            self._event_at = timestamp
            if self._writer is not None and self._writer.seconds > self.MAX_CLIP_S:
                self._finish_clip()
            if self._writer is None:
                self._start_clip(event, frame)

        if self._writer is None:
            self._recent.append((timestamp, frame))
            # Below 0, the computer's clock was set back.
            while not 0 <= timestamp - self._recent[0][0] <= self.before_s:
                self._recent.popleft()
        else:
            self._writer.write(frame, timestamp)
            if not 0 <= timestamp - self._event_at < self.after_s:
                self._finish_clip()

    def _shrink(self, frame: np.ndarray) -> np.ndarray:
        """A copy of the frame that is at most MAX_WIDTH wide."""
        height, width = frame.shape[:2]
        if width <= self.MAX_WIDTH:
            return frame.copy()
        new_height = round(height * self.MAX_WIDTH / width / 2) * 2  # codecs need even sizes
        return cv2.resize(frame, (self.MAX_WIDTH, new_height), interpolation=cv2.INTER_AREA)

    def _start_clip(self, event: Event, frame: np.ndarray) -> None:
        """Start a clip with the frames before the event."""
        size = (frame.shape[1], frame.shape[0])
        self._writer = VideoWriter(self._new_path(event), self.fps, size)
        for timestamp, earlier in self._recent:
            self._writer.write(earlier, timestamp)
        self._recent.clear()

    def _new_path(self, event: Event) -> Path:
        """A name with the time and the event that no file has yet."""
        what = f"{event.kind}_{event.class_label}_{event.track_id}"
        name = f"{time.strftime('%Y%m%d_%H%M%S')}_{re.sub(r'[^A-Za-z0-9]+', '_', what)}"
        path = self.out_dir / f"{name}.mp4"
        number = 2
        while path.exists():
            path = self.out_dir / f"{name}_{number}.mp4"
            number += 1
        return path

    def _finish_clip(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self.clips.append(self._writer.path)
            logger.info("Saved %s", self._writer.path)
        self._writer = None

    def close(self) -> None:
        self._finish_clip()
