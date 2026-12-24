"""Measure how well FlowCount counts traffic in which every vehicle was labeled by hand.

    python scripts/evaluate.py ua_detrac_training_set
    python scripts/evaluate.py ua_detrac_training_set --detect-every 3
    python scripts/evaluate.py ua_detrac_training_set --without lookalikes

The folder has to contain the 11 recordings below, from the UA-DETRAC dataset (Wen et al.,
2020). They are in ua_detrac_training_set.zip on
https://huggingface.co/datasets/abhineet123/ua_detrac. YOLO's boxes are saved next to the
pictures, so only the first run takes long.

A labeled vehicle has crossed a line if its first and its last position are on different
sides. FlowCount is right if it counts a vehicle in the same direction, at most 25 frames and
100 pixels away from there. Whatever else it counts is extra.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import flowcount.analytics.line_counter as line_counter
import flowcount.tracker as tracker
from flowcount import AnalyticsManager, Detection, LineCrossingCounter, ObjectDetector
from flowcount.analytics.base import orient, segments_intersect
from flowcount.boxes import share_inside
from flowcount.pipeline import Pipeline

VEHICLES = {"car", "truck", "bus"}  # the dataset has no motorcycles or bicycles
MAX_FRAMES, MAX_PIXELS = 25, 100


def level(*heights):
    return [((0, y), (960, y)) for y in heights]


def upright(*places):
    return [((x, 0), (x, 540)) for x in places]


# Three lines across the road in each recording. The pictures are 960x540.
LINES = {
    "MVI_20034": level(250, 300, 350),
    "MVI_20062": level(250, 300, 350),
    "MVI_39771": level(250, 300, 350),
    "MVI_39851": level(200, 300, 350),
    "MVI_40152": [((400, 250), (400, 540)), ((500, 200), (500, 540)), ((600, 170), (600, 540))],
    "MVI_40181": upright(300, 480, 600),
    "MVI_40244": level(250, 300, 350),
    "MVI_40962": level(200, 300, 400),
    "MVI_41063": upright(300, 480, 600),
    "MVI_63552": upright(300, 480, 600),
    "MVI_63563": upright(300, 480, 600),
}


def switch_off(rule: str) -> dict:
    """Make FlowCount work without one of its rules. Returns options for the tracker."""
    if rule == "lookalikes":  # car, truck and bus are different things
        return {"lookalikes": ()}
    if rule == "second-round":  # boxes with a low confidence are ignored
        return {"track_low_thresh": 0.35}
    if rule == "double-boxes":  # two boxes on one vehicle are both kept
        tracker.DOUBLE_BOX_IOU = 1.0
    if rule == "grow":  # a fast vehicle's first two boxes have to overlap
        tracker.NEWBORN_GROW = 0.0
    if rule == "origin":  # crossings before a vehicle is shown don't count
        LineCrossingCounter._where_it_came_from = lambda self, track, ctx: track.get_center()
    if rule == "margin":  # any change of sides counts, however small
        line_counter.LINE_MARGIN = 0.0
        LineCrossingCounter._reach = lambda self, track: 0.0
        line_counter.is_elsewhere = lambda box, place: True
    return {}


RULES = ("lookalikes", "second-round", "double-boxes", "grow", "origin", "margin")


class SavedBoxes:
    """What YOLO finds in a recording, from the file next to its pictures."""

    def __init__(self, folder: Path, model: str):
        file = folder / f"{Path(model).stem}.json"
        if not file.exists():
            print(f"Looking for vehicles in {folder.name} with {model}")
            yolo = ObjectDetector(model, target_classes=VEHICLES)
            found = [
                [(d.bbox, d.class_label, d.confidence) for d in yolo.detect(cv2.imread(str(path)))]
                for path in sorted(folder.glob("*.jpg"))
            ]
            file.write_text(json.dumps(found))
        self.frames = json.loads(file.read_text())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """The frame is only its number here."""
        return [Detection(*box) for box in self.frames[int(frame[0, 0])]]


def middle(box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def read_labels(folder: Path) -> tuple[list[dict], list]:
    """The path of every vehicle as {frame: center}, and the areas that were not labeled."""
    paths: defaultdict[str, dict] = defaultdict(dict)
    unlabeled = []
    with open(folder / "annotations.csv", newline="") as file:
        for row in csv.DictReader(file):
            box = [float(row[side]) for side in ("xmin", "ymin", "xmax", "ymax")]
            if row["class"] == "ignored":
                unlabeled.append(box)
            else:
                paths[row["target_id"]][int(row["filename"][5:-4]) - 1] = middle(box)
    return list(paths.values()), unlabeled


def true_crossings(paths: list[dict], line) -> list[tuple]:
    """(frame, direction, place) for every labeled vehicle that crossed the line."""
    crossings = []
    for path in paths:
        sides = [(frame, center, orient(*line, center)) for frame, center in sorted(path.items())]
        sides = [side for side in sides if side[2] != 0]
        if len(sides) < 2 or (sides[0][2] > 0) == (sides[-1][2] > 0):
            continue
        # It can change sides more than once if it waits on the line. The last time counts.
        pairs = list(zip(sides, sides[1:], strict=False))
        before, after = [p for p in pairs if (p[0][2] > 0) != (p[1][2] > 0)][-1]
        if segments_intersect(before[1], after[1], *line):
            crossings.append((after[0], "in" if after[2] > 0 else "out", after[1]))
    return crossings


def count(boxes: SavedBoxes, lines, unlabeled, detect_every: int, options: dict) -> list[list]:
    """The same from FlowCount, for each line."""
    counters = [LineCrossingCounter(*line, name=str(i)) for i, line in enumerate(lines)]
    pipeline = Pipeline(
        boxes,
        tracker.Tracker(**options),
        analytics_manager=AnalyticsManager(counters),
        detect_every=detect_every,
    )
    crossings: list[list] = [[] for _ in lines]
    for frame in range(len(boxes.frames)):
        result = pipeline.process_frame(np.array([[frame]]), annotate=False, timestamp=frame / 25)
        places = {track.id: track.get_center() for track in result.tracks}
        for event in result.events:
            x, y = places[event.track_id]
            if not any(share_inside([x, y, x + 1, y + 1], area) > 0 for area in unlabeled):
                crossing = (frame, event.data["direction"], (x, y))
                crossings[int(event.data["line"])].append(crossing)
    return crossings


def compare(truth: list[tuple], counted: list[tuple]) -> tuple[int, int]:
    """(missed, extra). Pairs them up so that they fit best in total."""
    if not truth or not counted:
        return len(truth), len(counted)
    apart = np.full((len(truth), len(counted)), 1e6)
    for i, (frame, direction, place) in enumerate(truth):
        for j, (when, way, where) in enumerate(counted):
            frames, pixels = abs(frame - when), math.dist(place, where)
            if way == direction and frames <= MAX_FRAMES and pixels <= MAX_PIXELS:
                apart[i, j] = frames + pixels / 4
    pairs = sum(apart[i, j] < 1e6 for i, j in zip(*linear_sum_assignment(apart), strict=True))
    return len(truth) - pairs, len(counted) - pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="with one folder for each recording")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--detect-every", type=int, default=1, metavar="N")
    parser.add_argument("--without", choices=RULES, help="switch one of FlowCount's rules off")
    args = parser.parse_args()

    options = switch_off(args.without) if args.without else {}
    total = np.zeros(3, dtype=int)
    print(f"{'':<12}{'crossings':>10}{'missed':>8}{'extra':>7}")
    for name, lines in LINES.items():
        folder = args.folder / name
        paths, unlabeled = read_labels(folder)
        boxes = SavedBoxes(folder, args.model)
        counted = count(boxes, lines, unlabeled, args.detect_every, options)
        result = np.zeros(3, dtype=int)
        for line, crossings in zip(lines, counted, strict=True):
            truth = true_crossings(paths, line)
            result += [len(truth), *compare(truth, crossings)]
        print(f"{name:<12}{result[0]:>10}{result[1]:>8}{result[2]:>7}")
        total += result
    print(f"{'total':<12}{total[0]:>10}{total[1]:>8}{total[2]:>7}")


if __name__ == "__main__":
    main()
