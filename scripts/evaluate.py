"""Measure how well FlowCount counts traffic in which every vehicle was labeled by hand.

    python scripts/evaluate.py ua_detrac_training_set
    python scripts/evaluate.py ua_detrac_training_set --detect-every 3
    python scripts/evaluate.py ua_detrac_training_set --without lookalikes
    python scripts/evaluate.py ua_detrac_training_set --set LINE_MARGIN=0.2
    python scripts/evaluate.py ua_detrac_training_set --lines proposed
    python scripts/evaluate.py ua_detrac_training_set --tracker bytetrack

The folder has to contain the 11 recordings below, from the UA-DETRAC dataset (Wen et al.,
2020). They are in ua_detrac_training_set.zip on
https://huggingface.co/datasets/abhineet123/ua_detrac. YOLO's boxes are saved next to the
pictures, so only the first run takes long.

A labeled vehicle has crossed a line if its first and its last position are on different
sides. FlowCount has found it if it counts something in the same direction, at most 25 frames
earlier or later, that is at most 50 pixels away from where the labeled vehicle is at that
moment. Whatever else it counts is extra, except in areas where nothing was labeled.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from inspect import signature
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.trackers import track as their_tracking

import flowcount.analytics.line_counter as line_counter
from flowcount import (
    AnalyticsManager,
    Detection,
    LineCrossingCounter,
    ObjectDetector,
    boxes,
    motion,
    riders,
    tracker,
)
from flowcount.analytics.base import orient, segments_intersect
from flowcount.config import DetectorConfig
from flowcount.learning import LayoutLearner
from flowcount.pipeline import Pipeline

VEHICLES = {"car", "truck", "bus"}  # the dataset has no motorcycles or bicycles
MAX_FRAMES, MAX_PIXELS = 25, 50
NO_PAIR = 1e6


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
        tracker.Tracker._is_second_box = lambda self, det: False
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


def change(setting: str) -> dict:
    """Read "NAME=VALUE" and change that number. Returns options for the tracker.

    It can be a number from the parts about following vehicles and lines in docs/rules.md, or an
    option of the tracker.
    """
    name, _, value = setting.partition("=")
    if name in signature(tracker.Tracker).parameters:
        return {name: float(value)}
    modules = [m for m in (boxes, motion, riders, tracker, line_counter) if hasattr(m, name)]
    if not modules:
        raise SystemExit(f"there is no number called {name}")
    kind = type(getattr(modules[0], name))  # some have to be whole numbers
    for module in modules:  # those that import it have a copy of their own
        setattr(module, name, kind(value))
    return {}


class SavedBoxes:
    """What YOLO finds in a recording, from the file next to its pictures."""

    def __init__(self, folder: Path, model: str, confidence: float):
        file = folder / f"{Path(model).stem}_{confidence}.json"
        if not file.exists():
            pictures = sorted(folder.glob("*.jpg"))
            if not pictures:
                raise SystemExit(f"{folder} has no pictures")
            print(f"Looking for vehicles in {folder.name} with {model}")
            yolo = ObjectDetector(model, conf_threshold=confidence, target_classes=VEHICLES)
            found = []
            for path in pictures:
                detections = yolo.detect(cv2.imread(str(path)))
                found.append([(d.bbox, d.class_label, d.confidence) for d in detections])
            file.write_text(json.dumps(found))
        self.frames = json.loads(file.read_text())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """The frame is only its number here."""
        return [Detection(*box) for box in self.frames[int(frame[0, 0])]]


def proposed_lines(yolo: SavedBoxes) -> list:
    """The lines that --learn-layout proposes for a recording."""
    learner = LayoutLearner()
    pipeline = Pipeline(yolo, tracker.Tracker(), analytics_manager=AnalyticsManager([learner]))
    for frame in range(len(yolo.frames)):
        pipeline.process_frame(np.array([[frame]]), annotate=False, timestamp=frame / 25)
    return [(tuple(line.p1), tuple(line.p2)) for line in learner.propose()]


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
                frame = int(row["filename"].removeprefix("image").removesuffix(".jpg")) - 1
                paths[row["target_id"]][frame] = middle(box)
    return list(paths.values()), unlabeled


def true_crossings(paths: list[dict], line) -> list[tuple]:
    """(frame, direction, path) for every labeled vehicle that crossed the line."""
    crossings = []
    for path in paths:
        places = []
        for frame, center in sorted(path.items()):
            orientation = orient(*line, center)
            if orientation != 0:
                side = "in" if orientation > 0 else "out"
                places.append((frame, center, side))
        if not places or places[0][2] == places[-1][2]:
            continue
        # It can change sides more than once if it waits on the line. The last time counts.
        changes = [(a, b) for a, b in pairwise(places) if a[2] != b[2]]
        (_, before, _), (frame, after, side) = changes[-1]
        if segments_intersect(before, after, *line):
            crossings.append((frame, side, path))
    return crossings


def count(yolo: SavedBoxes, lines, detect_every: int, options: dict) -> list[list]:
    """(frame, direction, place) for every vehicle that FlowCount counts, for each line."""
    counters = [LineCrossingCounter(*line, name=str(i)) for i, line in enumerate(lines)]
    pipeline = Pipeline(
        yolo,
        tracker.Tracker(**options),
        analytics_manager=AnalyticsManager(counters),
        detect_every=detect_every,
    )
    crossings: list[list] = [[] for _ in lines]
    for frame in range(len(yolo.frames)):
        result = pipeline.process_frame(np.array([[frame]]), annotate=False, timestamp=frame / 25)
        places = {track.id: track.get_center() for track in result.tracks}
        for event in result.events:
            crossing = (frame, event.data["direction"], places[event.track_id])
            crossings[int(event.data["line"])].append(crossing)
    return crossings


def count_like_ultralytics(
    folder: Path, lines, detect_every: int, model: str, name: str
) -> list[list]:
    """What the ObjectCounter of Ultralytics counts with one of its trackers.

    A vehicle counts once for each line, when the last step of its middle crosses it.
    """
    # A single picture has no frame rate, so tell the tracker how much time has passed.
    their_tracking._frame_dt = lambda dataset, i: detect_every / 25
    yolo = YOLO(model)
    kinds = [number for number, label in yolo.names.items() if label in VEHICLES]
    settings = {"tracker": f"{name}.yaml", "classes": kinds, "verbose": False}
    last: dict = {}  # number -> where the middle was
    done = set()
    crossings: list[list] = [[] for _ in lines]
    pictures = sorted(folder.glob("*.jpg"))
    for frame in range(0, len(pictures), detect_every):
        found = yolo.track(cv2.imread(str(pictures[frame])), persist=True, **settings)[0].boxes
        numbers = [] if found.id is None else found.id.tolist()
        for number, box in zip(numbers, found.xyxy.tolist(), strict=False):
            here = middle(box)
            before = last.get(number)
            last[number] = here
            for i, line in enumerate(lines):
                if before and (i, number) not in done and segments_intersect(before, here, *line):
                    done.add((i, number))
                    direction = "in" if orient(*line, here) > 0 else "out"
                    crossings[i].append((frame, direction, here))
    return crossings


def compare(truth: list[tuple], counted: list[tuple], unlabeled: list) -> tuple[int, int]:
    """(missed, extra). Pairs them up so that they fit best in total."""
    apart = np.full((len(truth), len(counted)), NO_PAIR)
    for i, (frame, direction, path) in enumerate(truth):
        for j, (when, way, place) in enumerate(counted):
            if way != direction or abs(frame - when) > MAX_FRAMES:
                continue
            nearest = min(path, key=lambda labeled: abs(labeled - when))
            pixels = math.dist(path[nearest], place)
            if pixels <= MAX_PIXELS:
                # The 4 isn't important: with 1 or 16 instead, the totals are the same.
                apart[i, j] = abs(frame - when) + pixels / 4
    rows, columns = linear_sum_assignment(apart)
    found = {j for i, j in zip(rows, columns, strict=True) if apart[i, j] < NO_PAIR}
    extra = 0
    for j, (_, _, (x, y)) in enumerate(counted):
        is_unlabeled = any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in unlabeled)
        if j not in found and not is_unlabeled:
            extra += 1
    return len(truth) - len(found), extra


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="with one folder for each recording")
    parser.add_argument("--model", default="yolo11n.pt")
    usual = DetectorConfig().confidence_threshold
    parser.add_argument(
        "--confidence",
        type=float,
        metavar="N",
        help=f"ignore YOLO's boxes with a lower confidence (default: {usual})",
    )
    parser.add_argument("--detect-every", type=int, default=1, metavar="N")
    parser.add_argument(
        "--tracker",
        choices=("bytetrack", "botsort", "ultralytics-tracker"),
        help="count with this tracker from Ultralytics instead. YOLO runs again for this, because "
        "some of them also look at the pictures",
    )
    parser.add_argument("--without", choices=RULES, help="switch one of FlowCount's rules off")
    parser.add_argument(
        "--lines",
        choices=("three", "proposed", "middle"),
        default="three",
        help="count at three fixed lines, at those that --learn-layout proposes, or across the "
        "middle of the picture, as FlowCount does if it isn't given a line",
    )
    parser.add_argument(
        "--set",
        metavar="NAME=VALUE",
        help="change a number for following vehicles or for lines (see docs/rules.md), or a "
        "setting of the tracker (see config.yaml)",
    )
    args = parser.parse_args()
    if args.tracker and (args.confidence or args.without or args.set or args.lines != "three"):
        parser.error("--tracker only goes with --model and --detect-every")

    # In the dataset, the folders have names like detrac_60_MVI_63563.
    folders = {name: next(args.folder.glob(f"*{name}"), None) for name in LINES}
    for name, folder in folders.items():
        if folder is None:
            parser.error(f"{args.folder} has no recording {name}")

    options = switch_off(args.without) if args.without else {}
    options |= change(args.set) if args.set else {}
    total = np.zeros(3, dtype=int)
    print(f"{'':<12}{'crossings':>10}{'missed':>8}{'extra':>7}")
    for name, folder in folders.items():
        paths, unlabeled = read_labels(folder)
        if args.tracker:
            lines = LINES[name]
            counted = count_like_ultralytics(
                folder, lines, args.detect_every, args.model, args.tracker
            )
        else:
            yolo = SavedBoxes(folder, args.model, args.confidence or usual)
            if args.lines == "proposed":
                lines = proposed_lines(yolo)
            elif args.lines == "middle":
                lines = level(270)
            else:
                lines = LINES[name]
            counted = count(yolo, lines, args.detect_every, options)
        result = np.zeros(3, dtype=int)
        for line, crossings in zip(lines, counted, strict=True):
            truth = true_crossings(paths, line)
            result += [len(truth), *compare(truth, crossings, unlabeled)]
        print(f"{name:<12}{result[0]:>10}{result[1]:>8}{result[2]:>7}")
        total += result
    print(f"{'total':<12}{total[0]:>10}{total[1]:>8}{total[2]:>7}")


if __name__ == "__main__":
    main()
