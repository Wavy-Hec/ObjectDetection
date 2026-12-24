"""Measures how long each part of FlowCount takes.

    python scripts/bench.py                                      # everything but YOLO
    python scripts/bench.py --input sample --model yolo11n.pt yolo11s.pt

Prints Markdown tables, ready for docs/benchmarks.md.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from collections.abc import Callable

import cv2
import numpy as np

from flowcount.analytics import (
    AnalyticsManager,
    FrameContext,
    HeatmapAccumulator,
    LineCrossingCounter,
    Zone,
)
from flowcount.detector import Detection, ObjectDetector
from flowcount.options import is_sample
from flowcount.pipeline import Pipeline
from flowcount.presets import PRESETS
from flowcount.sample import VIDEO
from flowcount.tracker import Tracker
from flowcount.visualization import Canvas


def milliseconds(work: Callable, inputs: list) -> float:
    """Median time of ``work`` over the inputs, without the first tenth."""
    times = []
    for item in inputs:
        start = time.perf_counter()
        work(item)
        times.append(time.perf_counter() - start)
    return float(np.median(times[len(times) // 10 :])) * 1000


def made_up_traffic(vehicles: int, frames: int, width: int, height: int) -> list[list[Detection]]:
    """Boxes that move at a steady speed and jitter by a pixel, like those of a real detector."""
    rng = np.random.default_rng(0)
    size = np.array([width, height]) / 14
    place = rng.uniform([0, 0], [width, height], (vehicles, 2))
    speed = rng.normal(0, width / 400, (vehicles, 2))
    traffic = []
    for _ in range(frames):
        place = (place + speed) % [width, height]
        corner = place + rng.normal(0, 1, place.shape)
        traffic.append(
            [Detection([*p, *(p + size)], "car", 0.8) for p in corner]  # x1, y1, x2, y2
        )
    return traffic


def time_the_parts(vehicles: int, width: int, height: int, frames: int = 200) -> dict[str, float]:
    traffic = made_up_traffic(vehicles, frames, width, height)
    tracker = Tracker()
    times = {"Following vehicles": milliseconds(tracker.update, traffic)}

    tracker, contexts = Tracker(), []
    picture = np.full((height, width, 3), 90, dtype=np.uint8)
    for i, detections in enumerate(traffic, 1):
        contexts.append(FrameContext(tracker.update(detections), i, i / 25, frame=picture))
    line = LineCrossingCounter((0, height / 2), (width, height / 2))
    box = [(0, 0), (width / 2, 0), (width / 2, height / 2), (0, height / 2)]
    counters = AnalyticsManager([line, Zone(box)])
    times["Counting (a line and a zone)"] = milliseconds(counters.update, contexts)
    times["Adding to the heatmap"] = milliseconds(HeatmapAccumulator().update, contexts)

    def draw(ctx: FrameContext) -> None:
        canvas = Canvas(picture.copy())
        canvas.boxes(ctx.tracks)
        counters.draw(canvas)
        canvas.names(ctx.tracks)

    times[f"Drawing, at {width}x{height}"] = milliseconds(draw, contexts)
    return times


def table_without_yolo() -> str:
    small, crowd = time_the_parts(10, 1280, 720), time_the_parts(40, 1280, 720)
    rows = [(part, small[part], crowd[part]) for part in small]
    big, big_crowd = time_the_parts(10, 1920, 1080), time_the_parts(40, 1920, 1080)
    rows.append(("Drawing, at 1920x1080", list(big.values())[-1], list(big_crowd.values())[-1]))
    lines = ["| Per frame | 10 vehicles | 40 vehicles |", "|---|---|---|"]
    return "\n".join(lines + [f"| {part} | {a:.2f} ms | {b:.2f} ms |" for part, a, b in rows])


def frames_per_second(detector: ObjectDetector, pictures: list, detect_every: int) -> float:
    """Speed of the whole pipeline: YOLO, tracking, counting and drawing."""
    height, width = pictures[0].shape[:2]
    line = LineCrossingCounter((0, height / 2), (width, height / 2))
    analytics = AnalyticsManager([line])
    pipeline = Pipeline(detector, Tracker(), analytics_manager=analytics, detect_every=detect_every)
    start = time.perf_counter()
    for picture in pictures:
        pipeline.process_frame(picture)
    return len(pictures) / (time.perf_counter() - start)


def table_with_yolo(models: list[str], video: str, sizes: list[int], frames: int) -> str:
    capture, pictures = cv2.VideoCapture(video), []
    for _ in range(frames):
        ok, picture = capture.read()
        if not ok:
            break
        pictures.append(picture)
    if not pictures:
        raise SystemExit(f"cannot read {video}")
    lines = [
        "| Model | Image size | YOLO alone | Every frame | Every 2nd | Every 3rd |",
        "|---|---|---|---|---|---|",
    ]
    for model in models:
        for size in sizes:
            detector = ObjectDetector(model, img_size=size, target_classes=set(PRESETS["traffic"]))
            detector.load()
            detector.detect(pictures[0])  # the first call is always slow
            row = f"| {os.path.basename(model)} | {size} "
            row += f"| {milliseconds(detector.detect, pictures):.0f} ms "
            for every in (1, 2, 3):
                row += f"| {frames_per_second(detector, pictures, every):.0f} fps "
            lines.append(row + "|")
    return "\n".join(lines)


def hardware(with_yolo: bool) -> str:
    text = f"{platform.processor() or platform.machine()}, {os.cpu_count()} cores"
    if with_yolo:
        import torch

        if torch.cuda.is_available():
            text += f", {torch.cuda.get_device_name(0)}"
    return f"{text}, Python {platform.python_version()}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Time every part of FlowCount.")
    parser.add_argument("--input", help="a video to time YOLO on, or the word sample")
    parser.add_argument("--model", nargs="+", default=["yolo11n.pt"], help="models to compare")
    parser.add_argument("--imgsz", nargs="+", type=int, default=[640], help="sizes to compare")
    parser.add_argument("--frames", type=int, default=100, help="how much of the video to use")
    args = parser.parse_args()

    print(f"Measured on: {hardware(bool(args.input))}\n")
    if args.input:
        video = str(VIDEO) if is_sample(args) else args.input
        print(table_with_yolo(args.model, video, args.imgsz, args.frames))
    else:
        print(table_without_yolo())


if __name__ == "__main__":
    main()
