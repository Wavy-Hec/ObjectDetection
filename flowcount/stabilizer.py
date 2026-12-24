"""Keeps the picture still when the camera sways in the wind or gets knocked.

Lines and zones are places in the picture, so they are no longer on the road when the camera
moves. This remembers the first picture and picks points in it that are easy to find again,
such as the corners of road markings, signs and buildings. It looks for them in every new
picture, works out how the camera has turned, and moves the picture back by that much.

SteadySource wraps a video or a camera, so the rest of FlowCount only gets steady pictures.
"""

from __future__ import annotations

import logging
import math

import cv2
import numpy as np

from .video_source import VideoSource

logger = logging.getLogger(__name__)

# Pictures are compared at this width. Finer details only make it slower.
LOOK_WIDTH = 640

# Points are picked in every part of the picture. If they were all on one sign, a small error
# there would be a large one on the other side.
PARTS_ACROSS, PARTS_DOWN = 8, 5
POINTS_PER_PART = 8

# A point is recognized by the square around it, which is this many pixels wide.
SQUARE = 31

# How far a point may be from where the others say it should be, in pixels. One that is farther
# away is on something that moves by itself, such as a car or a tree.
POINT_ERROR = 1.0

# The points that agree have to be in this many of the 40 parts. In tests with known movements,
# all 220 results of this kind were right, and most of the others were wrong.
MIN_PARTS = 10

# What lasts for this many frames is no gust of wind and no passing truck. That is 10 seconds
# at 30 frames a second.
LASTING = 300

# A camera was knocked if the middle of the picture has moved by this share of its width.
KNOCKED = 0.03


class SteadySource(VideoSource):
    """A video or camera whose picture stands still, even if the camera doesn't."""

    def __init__(self, source: VideoSource):
        self.source = source
        self.name, self.fps, self.is_live = source.name, source.fps, source.is_live
        self.width, self.height = source.width, source.height
        self.total_frames = source.total_frames
        self._stabilizer = Stabilizer()

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.source.read()
        self.timestamp = self.source.timestamp
        return ok, None if frame is None else self._stabilizer.steady(frame)

    def rewind(self) -> None:
        self.source.rewind()
        self._stabilizer = Stabilizer()

    def release(self) -> None:
        self.source.release()


class Stabilizer:
    def __init__(self) -> None:
        # How the camera has moved since the first picture, as a homography: it says where each
        # place in the first picture is now. In pixels of the shrunk pictures.
        self.moved = np.eye(3)
        self._old: np.ndarray | None = None  # the picture that new ones are compared with
        self._old_moved = np.eye(3)  # how the camera had moved when it was taken
        self._points = np.empty((0, 2), np.float32)  # in the old picture
        self._reported = (0.0, 0.0)  # how far the middle had moved in the last message
        self._misses = 0  # up by one if the old picture isn't found in a new one, else down
        self._was_found = False  # has the old picture been found again at all?
        self._frames_away = 0  # frames in a row since a knock

    def steady(self, frame: np.ndarray) -> np.ndarray:
        """The picture as it would be if the camera hadn't moved."""
        height, width = frame.shape[:2]
        scale = min(1.0, LOOK_WIDTH / width)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self._old is None or self._old.shape != gray.shape:
            self._remember(gray)
            return frame

        found = self._compare(gray)
        if found is not None:
            self.moved = found @ self._old_moved
        self._watch(gray, found is not None)

        shrink = np.diag([scale, scale, 1.0])
        moved = np.linalg.inv(shrink) @ self.moved @ shrink
        return cv2.warpPerspective(
            frame, moved, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )

    def _remember(self, gray: np.ndarray) -> None:
        """Compare new pictures with this one from now on."""
        self._old, self._old_moved = gray, self.moved
        self._points = pick_points(gray)
        self._misses, self._was_found, self._frames_away = 0, False, 0

    def _compare(self, gray: np.ndarray) -> np.ndarray | None:
        """The homography from the old picture to this one, or None if it can't be told."""
        if self._old is None or len(self._points) < MIN_PARTS:
            return None
        last = self.moved @ np.linalg.inv(self._old_moved)
        start = cv2.perspectiveTransform(self._points[:, None], last)[:, 0]
        there, _ = follow(self._points, self._old, gray, start)
        # Follow them back, too. A point that was mixed up with another one doesn't come back to
        # where it began.
        back, is_found = follow(there, gray, self._old, self._points)
        good = is_found & (np.abs(back - self._points).max(axis=1) < POINT_ERROR)
        if good.sum() < MIN_PARTS:
            return None

        points = self._points[good]
        found, agree = cv2.findHomography(points, there[good], cv2.USAC_ACCURATE, POINT_ERROR)
        if found is None:
            return None
        height, width = gray.shape
        parts = {
            (int(x * PARTS_ACROSS / width), int(y * PARTS_DOWN / height))
            for x, y in points[agree.ravel() > 0]
        }
        return found if len(parts) >= MIN_PARTS else None

    def _watch(self, gray: np.ndarray, is_found: bool) -> None:
        """Report a move that lasts, and remember a new picture when the old one won't do."""
        self._misses = max(0, self._misses - 1) if is_found else self._misses + 1
        self._was_found = self._was_found or is_found
        height, width = gray.shape
        ((x, y),) = cv2.perspectiveTransform(np.array([[[width / 2, height / 2]]]), self.moved)[0]
        middle = (x - width / 2, y - height / 2)
        away = math.dist(middle, self._reported) / width
        self._frames_away = self._frames_away + 1 if away > KNOCKED else 0

        if self._frames_away >= LASTING and is_found:
            logger.warning("The camera has moved by %.0f%% of the picture's width", 100 * away)
            self._reported = middle
            self._remember(gray)
        elif self._misses >= 2 * LASTING:
            if self._was_found:
                logger.warning("The camera shows something else. Check the lines and zones")
            self._remember(gray)
        elif self._misses >= LASTING and is_found:  # it is getting darker, or lighter
            self._remember(gray)


def follow(
    points: np.ndarray, old: np.ndarray, new: np.ndarray, start: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find points of the old picture in the new one (Lucas-Kanade optical flow).

    The search begins at ``start``. Returns where the points are, and which of them were found.
    """
    found, status, _ = cv2.calcOpticalFlowPyrLK(
        old,
        new,
        points,
        start.copy(),  # OpenCV writes the result into it
        winSize=(SQUARE, SQUARE),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    return np.asarray(found), np.asarray(status).ravel() == 1


def pick_points(gray: np.ndarray) -> np.ndarray:
    """The clearest corners in every part of a picture, as rows of x and y."""
    found = [np.empty((0, 2), np.float32)]
    for rows in np.array_split(np.arange(gray.shape[0]), PARTS_DOWN):
        for columns in np.array_split(np.arange(gray.shape[1]), PARTS_ACROSS):
            part = gray[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
            corners = cv2.goodFeaturesToTrack(part, POINTS_PER_PART, 0.01, minDistance=5)
            if corners is not None:
                found.append(corners[:, 0] + (columns[0], rows[0]))
    return np.concatenate(found).astype(np.float32)
