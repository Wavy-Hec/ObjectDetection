"""A real clip that comes with FlowCount, to try everything on. See README.md next to it."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path

from ..detector import Detection

FOLDER = Path(__file__).resolve().parent
VIDEO = FOLDER / "i580.mp4"
LAYOUT = FOLDER / "i580.yaml"
BOXES = FOLDER / "i580_boxes.csv.gz"


class RecordedBoxes:
    """Stands in for YOLO: gives back what it found in the clip, frame after frame."""

    def __init__(self):
        self.frames: defaultdict[int, list[Detection]] = defaultdict(list)
        with gzip.open(BOXES, "rt", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                box = [float(row[side]) for side in ("x1", "y1", "x2", "y2")]
                found = Detection(box, row["class"], float(row["confidence"]))
                self.frames[int(row["frame"])].append(found)
        self.rewind()

    def rewind(self) -> None:
        self.at = 0

    def detect(self, frame) -> list[Detection]:
        """The boxes of the next frame. Call it once per frame, in order."""
        self.at += 1
        return self.frames[self.at]
