"""Measure how accurate FlowCount's speeds are, on a road where the real ones are known.

    python scripts/evaluate_speed.py vehicle_speed_dataset
    python scripts/evaluate_speed.py vehicle_speed_dataset --detect-every 3

The videos show three lanes of a street in Curitiba, Brazil. Loop detectors in the asphalt
measured how fast the vehicles were (Luvizon, Nassu and Minetto, "A Video-Based System for
Vehicle Speed Measurement in Urban Roadways", 2017). Get them from
https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/ and put the first video of
each of the five sets into one folder (Set01_video01.h264 and so on), with its .xml file.
Together they are 7 GB. Only the first 100 seconds of each are used.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from flowcount import AnalyticsManager, ObjectDetector, Tracker, Zone
from flowcount.pipeline import Pipeline
from flowcount.presets import PRESETS

FPS = 30.15  # from the paper, because the video files say 25
SECONDS = 100  # of each video

# A stretch of 7 m in each lane, worked out from the road measurements in the dataset.
LENGTH_M = 7
LANES = {
    "1": [(239, 116), (577, 102), (545, 535), (41, 590)],
    "2": [(600, 106), (964, 95), (1096, 504), (581, 533)],
    "3": [(1011, 97), (1387, 102), (1680, 488), (1163, 495)],
}

# Every vehicle was labeled shortly before it gets to these zones. So it is the next one that
# enters the zone in its lane, if that is within this many seconds.
ENTERS_WITHIN_S = 1.5


def compare(video: Path, yolo, detect_every: int) -> list[tuple]:
    """(lane, km/h by FlowCount or None, real km/h) for the vehicles in one video."""
    zones = [Zone(corners, lane, length=LENGTH_M) for lane, corners in LANES.items()]
    pipeline = Pipeline(
        yolo, Tracker(), analytics_manager=AnalyticsManager(zones), detect_every=detect_every
    )
    entered: dict[str, list[tuple]] = {lane: [] for lane in LANES}  # (seconds, track id)
    speeds: dict[tuple, float] = {}  # (lane, track id) -> km/h
    capture, now = cv2.VideoCapture(str(video)), 0.0
    while now < SECONDS:
        ok, frame = capture.read()
        if not ok:
            break
        now += 1 / FPS
        for event in pipeline.process_frame(frame, annotate=False, timestamp=now).events:
            lane = event.data["zone"]
            if event.kind == "zone_enter":
                entered[lane].append((now, event.track_id))
            elif "speed_kmh" in event.data:
                speeds[lane, event.track_id] = event.data["speed_kmh"]

    pairs = []
    for labeled_at, lane, real in real_speeds(video.with_suffix(".xml")):
        if labeled_at > now - 2:
            continue  # the video ends before it has left the zone
        ids = [i for t, i in entered[lane] if labeled_at <= t <= labeled_at + ENTERS_WITHIN_S]
        kmh = speeds.get((lane, ids[0])) if ids else None
        pairs.append((lane, kmh, real))
    return pairs


def real_speeds(file: Path) -> list[tuple]:
    """(seconds, lane, km/h) of every car, truck and bus that the loops measured."""
    speeds = []
    for vehicle in ET.parse(file).iter("vehicle"):
        loops = vehicle.find("radar")
        if loops is not None and vehicle.attrib["moto"] == "False":
            seconds = int(vehicle.attrib["iframe"]) / FPS
            speeds.append((seconds, vehicle.attrib["lane"], float(loops.attrib["speed"])))
    return speeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="with the videos and their .xml files")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--detect-every", type=int, default=1, metavar="N")
    args = parser.parse_args()
    videos = sorted(args.folder.glob("Set0?_video01.h264"))
    if not videos:
        parser.error(f"{args.folder} has no Set01_video01.h264")

    yolo = ObjectDetector(args.model, target_classes=set(PRESETS["traffic"]))
    pairs = []
    for video in videos:
        pairs += compare(video, yolo, args.detect_every)
    print("lane      measured  on average       half within        90% within  -3 to +2 km/h")
    everything = []
    for lane in LANES:
        of_lane = [(kmh, real) for i, kmh, real in pairs if i == lane]
        measured = [pair for pair in of_lane if pair[0] is not None]
        if not measured:
            sys.exit(f"No vehicle got a speed in lane {lane}.")
        kmh, real = np.array(measured).T
        everything.append((kmh, real, kmh / np.mean(kmh / real)))
        show(lane, kmh, real, len(of_lane))
    kmh, real, corrected = np.hstack(everything)
    show("all", kmh, real, len(pairs))
    print("\nIf the length of each zone is corrected by the average error in its lane:")
    show("all", corrected, real, len(pairs))


def show(name: str, kmh: np.ndarray, real: np.ndarray, vehicles: int) -> None:
    errors, percent = kmh - real, 100 * (kmh / real - 1)
    measured = f"{len(kmh)} of {vehicles}"
    row = f"{name:<6}{measured:>12}{percent.mean():>+11.1f}%"
    for share in (50, 90):
        within_kmh = np.percentile(abs(errors), share)
        within_percent = np.percentile(abs(percent), share)
        row += f"{within_kmh:.1f} km/h ({within_percent:.0f}%)".rjust(18)
    accepted = 100 * np.mean((errors >= -3) & (errors <= 2))  # others count these, too
    print(f"{row}{accepted:>14.0f}%")


if __name__ == "__main__":
    main()
