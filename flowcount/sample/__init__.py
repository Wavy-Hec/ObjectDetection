"""The traffic video that comes with FlowCount. README.md in this folder has its source."""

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
    """Used in place of YOLO. Returns the boxes that YOLO found in the clip earlier."""

    def __init__(self):
        self.frames: defaultdict[int, list[Detection]] = defaultdict(list)
        with gzip.open(BOXES, "rt", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                box = [float(row[side]) for side in ("x1", "y1", "x2", "y2")]
                found = Detection(box, row["class"], float(row["confidence"]))
                self.frames[int(row["frame"])].append(found)
        self.rewind()

    def rewind(self) -> None:
        self.frame_number = 0

    def detect(self, frame) -> list[Detection]:
        """The boxes of the next frame. Call it once per frame, in order."""
        self.frame_number += 1
        return self.frames[self.frame_number]
