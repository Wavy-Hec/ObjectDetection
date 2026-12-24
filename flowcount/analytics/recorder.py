"""Saves a short video clip around each event.

The last few seconds are always kept in memory, so a clip starts shortly before
the event that triggered it. Events close together share one clip.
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

# What counts as an alert, for recording only what needs a look.
ALERTS = frozenset({"wrong_way", "dwell"})


class EventClipRecorder:
    # Clips are shrunk to this width. It keeps the seconds held in memory small:
    # about 170 MB at 30 fps, where a 4K camera would need 1.5 GB.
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
            only: Kinds of event worth a clip, e.g. ``ALERTS``. None means all.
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
        self._stop_at = 0.0

    def process(self, frame: np.ndarray, events: list[Event], timestamp: float) -> None:
        """Feed every frame here, with the events that happened in it."""
        height, width = frame.shape[:2]
        if width > self.MAX_WIDTH:
            # Even sizes: video codecs want them.
            size = (self.MAX_WIDTH, round(height * self.MAX_WIDTH / width / 2) * 2)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        else:
            frame = frame.copy()

        trigger = next((e for e in events if self.only is None or e.kind in self.only), None)
        if trigger is not None:
            self._stop_at = timestamp + self.after_s
            if self._writer is not None and self._writer.seconds > self.MAX_CLIP_S:
                self._finish_clip()
            if self._writer is None:
                self._writer = self._start_clip(trigger, frame)
                for then, earlier in self._recent:
                    self._writer.write(earlier, then)
                self._recent.clear()

        if self._writer is not None:
            self._writer.write(frame, timestamp)
            if not self._stop_at - self.after_s <= timestamp < self._stop_at:
                self._finish_clip()
        else:
            self._recent.append((timestamp, frame))
            # Below 0: the computer's clock was set back.
            while not 0 <= timestamp - self._recent[0][0] <= self.before_s:
                self._recent.popleft()

    def _start_clip(self, event: Event, frame: np.ndarray) -> VideoWriter:
        """Name it after the moment and the event, so no run overwrites another's clips."""
        what = f"{event.kind}_{event.class_label}_{event.track_id}"
        name = f"{time.strftime('%Y%m%d_%H%M%S')}_{re.sub(r'[^A-Za-z0-9]+', '_', what)}"
        path = self.out_dir / f"{name}.mp4"
        copies = 2
        while path.exists():
            path = self.out_dir / f"{name}_{copies}.mp4"
            copies += 1
        return VideoWriter(path, self.fps, (frame.shape[1], frame.shape[0]))

    def _finish_clip(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self.clips.append(self._writer.path)
            logger.info("Saved %s", self._writer.path)
        self._writer = None

    def close(self) -> None:
        self._finish_clip()
