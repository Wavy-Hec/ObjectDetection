"""Train YOLO11 with pictures from traffic cameras.

    python scripts/train.py ua_detrac --model yolo11m.pt --name yolo11m-traffic

The pictures are from the UA-DETRAC dataset (Wen et al., 2020). docs/training.md says how to get
them, how long it takes, and how to check the result.

In these pictures, people drew boxes around the vehicles. But this copy of the dataset doesn't say
what type they are, and some areas, people and bicycles have no labels. The largest YOLO11, the
teacher, adds what is missing.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from flowcount import Detection, ObjectDetector
from flowcount.boxes import iou, share_inside
from flowcount.presets import PRESETS

# None of these recordings shows a place that scripts/evaluate.py counts at. A model that has seen
# a place finds nearly every vehicle there, so the test would mean nothing.
TRAINING = """39031 39051 39211 39271 39311 39361 39371 39401 40701 40711 40712 40714 40732 40742
40743 40751 40771 40772 40773 40774 40775 40792 40793 40851 40852 40853 40854 40855 40863 40864
40891 40892 40901 40902 40903 40904 40905"""

# After every round through the pictures, YOLO checks itself on these. They show other places than
# the training and the test.
VALIDATION = "39501 39511 40752 40761 40762 40763 40871"

# Neighboring pictures are nearly the same, so only every 10th one is used.
EVERY = 10

TEACHER = "yolo11x.pt"

# The teacher's boxes are used from this confidence on. It is the one from which FlowCount starts
# to follow a vehicle.
SURE = 0.35

VEHICLES = {"car", "truck", "bus"}

# The chosen pictures and their labels are kept here for the next training. Delete the folder if
# you change something above.
PICTURES = Path("runs/traffic")

# The first 10 of the 24 layers stay as they are. When a small trial changed them, too, YOLO missed
# most vehicles in the dark.
FROZEN = 10


def find(dataset: Path, numbers: str) -> list[Path]:
    """The folders of these recordings."""
    folders = []
    for number in numbers.split():
        folder = next(dataset.glob(f"*MVI_{number}"), None)
        if folder is None:
            raise SystemExit(f"{dataset} has no recording {number}. Did you unpack both files?")
        folders.append(folder)
    return folders


def read_boxes(folder: Path) -> dict[str, list]:
    """{picture: the boxes that people drew in it}"""
    boxes = defaultdict(list)
    with open(folder / "annotations.csv", newline="") as file:
        for row in csv.DictReader(file):
            if row["class"] == "vehicle":
                box = [float(row[side]) for side in ("xmin", "ymin", "xmax", "ymax")]
                boxes[row["filename"]].append(box)
    return boxes


def is_hidden(box: list, boxes: list) -> bool:
    """True if a vehicle is mostly behind another one. The nearer one is lower in the picture."""
    return any(other[3] > box[3] and share_inside(box, other) > 0.8 for other in boxes)


def objects_in(boxes: list, seen: list[Detection]) -> list[tuple[str, list]]:
    """(type, box) of everything in a picture.

    Args:
        boxes: The vehicles, as people labeled them.
        seen: What the teacher found.
    """
    objects, matched = [], []
    for box in boxes:
        same = [d for d in seen if d.class_label in VEHICLES and iou(d.bbox, box) > 0.5]
        if same:
            objects.append((max(same, key=lambda d: d.confidence).class_label, box))
        elif not is_hidden(box, boxes):
            objects.append(("car", box))
        matched += same
    return objects + [(d.class_label, d.bbox) for d in seen if d not in matched]


def as_text(objects: list[tuple[str, list]], width: int, height: int, numbers: dict) -> str:
    """One line for each object, as YOLO wants it: number of the type, middle and size."""
    lines = ""
    for kind, (x1, y1, x2, y2) in objects:
        x1, x2 = max(0, x1) / width, min(width, x2) / width
        y1, y2 = max(0, y1) / height, min(height, y2) / height
        lines += f"{numbers[kind]} {(x1 + x2) / 2:.5f} {(y1 + y2) / 2:.5f}"
        lines += f" {x2 - x1:.5f} {y2 - y1:.5f}\n"
    return lines


def prepare(folders: dict[str, list[Path]], names: dict[int, str]) -> None:
    """Copy the chosen pictures, and write a file with the objects for each."""
    teacher = ObjectDetector(
        TEACHER,
        conf_threshold=SURE,
        img_size=1280,
        min_box_size=0,
        target_classes=set(PRESETS["traffic"]),
    )
    numbers = {name: number for number, name in names.items()}
    for part in folders:
        images, labels = PICTURES / "images" / part, PICTURES / "labels" / part
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for folder in folders[part]:
            print(f"Preparing {folder.name}", flush=True)
            boxes = read_boxes(folder)
            for path in sorted(folder.glob("*.jpg"))[::EVERY]:
                picture = cv2.imread(str(path))
                height, width = picture.shape[:2]
                objects = objects_in(boxes[path.name], teacher.detect(picture))
                name = f"{folder.name}_{path.stem}"
                shutil.copy(path, images / f"{name}.jpg")
                (labels / f"{name}.txt").write_text(as_text(objects, width, height, numbers))
    # Written at the end, so that it is only there if everything else is.
    data = {"train": "images/train", "val": "images/val", "names": names}
    (PICTURES / "data.yaml").write_text(yaml.safe_dump(data))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path, help="with one folder for each recording")
    parser.add_argument("--model", default="yolo11n.pt", help="where to start (yolo11n.pt)")
    parser.add_argument("--name", required=True, help="of the new model, without .pt")
    parser.add_argument("--epochs", type=int, default=50, help="rounds through all pictures (50)")
    args = parser.parse_args()
    result = Path(f"{args.name}.pt")
    if result.exists():  # evaluate.py keeps the boxes of a model by its name
        parser.error(f"{result} exists already. Choose another --name")

    model = YOLO(args.model)
    if not (PICTURES / "data.yaml").exists():
        folders = {"train": find(args.dataset, TRAINING), "val": find(args.dataset, VALIDATION)}
        prepare(folders, model.names)
    model.train(data=str(PICTURES.resolve() / "data.yaml"), epochs=args.epochs, freeze=FROZEN)
    shutil.copy(model.trainer.best, result)
    print(f"Saved {result}")


if __name__ == "__main__":  # on Windows, the processes that load the pictures read this file again
    main()
