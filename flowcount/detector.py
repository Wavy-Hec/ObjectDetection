"""Finds vehicles in a frame with YOLO.

Three kinds of model work:

* YOLO11 (or YOLOv8, YOLO26) knows 80 things: car, truck, person and so on. The
  list is called COCO, after the pictures the models were trained on.
* YOLO-World looks for anything you name, such as "forklift". It is much slower,
  and used only when you ask for something that is not on that list.
* A model you trained yourself knows whatever you taught it.

YOLO can also export these to other formats, which are faster on some computers:
OpenVINO, ONNX (.onnx) and TensorRT (.engine). docs/jetson.md is about the last one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .boxes import iou

logger = logging.getLogger(__name__)

# torch and ultralytics take seconds to import, so ObjectDetector loads them only
# when it is first used. Everything else here works without them installed.

_COCO = (
    "person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, "
    "fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, "
    "elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, "
    "skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, "
    "surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, "
    "apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, "
    "couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, "
    "cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, "
    "scissors, teddy bear, hair drier, toothbrush"
)
COCO_CLASSES: set[str] = set(_COCO.split(", "))

# How the name of a model ends: as published, and after an export. OpenVINO makes a folder.
_ENDING = r"(\.pt|\.onnx|\.engine|_openvino_model/?)"


@dataclass(eq=False)
class Detection:
    """One object YOLO found in one frame."""

    bbox: list[float]  # [x1, y1, x2, y2] in pixels
    class_label: str
    confidence: float  # 0 to 1
    class_id: int = -1
    mask: np.ndarray | None = None  # its exact outline, with --segmentation


def needs_yolo_world(target_classes: set[str] | None) -> bool:
    """True if any requested class is not one of COCO's 80."""
    return target_classes is not None and not target_classes <= COCO_CLASSES


def is_official(model_name: str) -> bool:
    """True for the models Ultralytics publishes, such as yolo11n.pt: they all know COCO's 80.

    An export of one, such as yolo11n.onnx, knows the same.
    """
    return bool(re.fullmatch(rf"yolov?\d+[a-z]?u?(-seg)?{_ENDING}", Path(model_name).name.lower()))


def keep_most_confident(detections: list[Detection], max_iou: float = 0.5) -> list[Detection]:
    """If boxes overlap by more than this, keep only the most confident one of any class."""
    kept: list[Detection] = []
    for found in sorted(detections, key=lambda d: -d.confidence):
        if all(iou(found.bbox, other.bbox) <= max_iou for other in kept):
            kept.append(found)
    return kept


# YOLO-World reads its class names as text, and a single word like "pen" is
# ambiguous. A longer description gives far fewer false alarms.
WORLD_CLASS_PROMPTS = {
    # Tools
    "screwdriver": "screwdriver tool with handle",
    "hammer": "hammer tool with handle",
    "wrench": "metal wrench tool",
    "pliers": "pliers hand tool",
    "drill": "power drill tool",
    "saw": "hand saw tool",
    "tape": "roll of tape",
    "ruler": "ruler measuring tool",
    # Stationery
    "pen": "pen for writing",
    "pencil": "pencil for writing",
    "marker": "marker pen",
    "stapler": "stapler on desk",
    "notebook": "paper notebook",
    "eraser": "eraser for pencil",
    # Accessories
    "glasses": "eyeglasses on face",
    "watch": "wristwatch on wrist",
    "hat": "hat on head",
    "glove": "glove on hand",
    "shoe": "shoe on foot",
    "key": "metal key",
    "badge": "name badge or ID badge",
    "lanyard": "lanyard around neck",
    "headphones": "headphones or earbuds",
    "cable": "cable or wire",
    "mug": "coffee mug",
}


class ObjectDetector:
    """YOLO. The model is loaded by ``load()``, or else on the first frame."""

    DEFAULT_WORLD_MODEL = "yolov8x-worldv2.pt"

    # YOLO-World is often sure of boxes that are wrong, so ask for more confidence.
    DEFAULT_WORLD_CONFIDENCE = 0.35

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        conf_threshold: float = 0.20,
        img_size: int = 640,
        use_segmentation: bool = False,
        target_classes: set[str] | None = None,
        use_half: bool = True,
        device: str = "auto",
        min_box_size: int = 20,
        nms_iou: float = 0.5,
        strict_classes: bool = True,
    ):
        """
        Args:
            model_name: Weights file, e.g. yolo11n.pt (fastest) to yolo11x.pt
                (most accurate), or one you trained. The official ones are
                downloaded on first use. Or a model exported by YOLO.
            conf_threshold: Drop boxes YOLO is less sure of than this. Raised to
                0.35 for YOLO-World.
            img_size: The picture is shrunk to this size for YOLO. Bigger finds
                smaller vehicles, and is slower. Most exports have one fixed size.
            use_segmentation: Also find the exact shape of each object (not with
                YOLO-World).
            target_classes: Classes to look for; None means all the model knows.
                With an official model, any name outside COCO switches to YOLO-World.
            use_half: Half precision on a GPU: about as accurate, and faster. An
                exported model keeps the precision it was exported with.
            device: "auto" (a GPU if there is one), "cpu", "cuda" or "cuda:1".
            min_box_size: Drop boxes narrower or lower than this; they are mostly
                noise. In pixels of a 1280x720 picture, and in proportion for
                other sizes.
            nms_iou: If two boxes of one class overlap more than this, keep only
                the more confident one.
            strict_classes: What to do if a model you trained doesn't know one of
                the ``target_classes``: raise an error, or (False) look for
                everything it does know.
        """
        self.target_classes = target_classes
        self.img_size = img_size
        self.min_box_size = min_box_size
        self.nms_iou = nms_iou
        self.strict_classes = strict_classes
        self.is_world_model = "world" in Path(model_name).name.lower()
        if needs_yolo_world(target_classes) and is_official(model_name):
            unknown = (target_classes or set()) - COCO_CLASSES
            logger.info("YOLO doesn't know %s, so using YOLO-World", ", ".join(sorted(unknown)))
            model_name = self.DEFAULT_WORLD_MODEL
            self.is_world_model = True

        self.conf_threshold = conf_threshold
        if self.is_world_model and conf_threshold < self.DEFAULT_WORLD_CONFIDENCE:
            self.conf_threshold = self.DEFAULT_WORLD_CONFIDENCE
            logger.info("Confidence raised to %s for YOLO-World", self.conf_threshold)

        if use_segmentation and self.is_world_model:
            logger.warning("YOLO-World can't find exact shapes, so --segmentation does nothing")
        self.use_segmentation = use_segmentation and not self.is_world_model
        if self.use_segmentation and "-seg" not in Path(model_name).name:
            model_name = re.sub(rf"{_ENDING}$", r"-seg\1", model_name)

        self.model_name = model_name
        self.model: Any = None
        self.device = device
        self._use_half = use_half
        self._options: dict = {}  # passed to every YOLO call
        self._label_of_prompt: dict[str, str] = {}  # YOLO-World description -> short name

    def load(self) -> None:
        """Load YOLO now rather than on the first frame. It may have to download the weights."""
        if self.model is not None:
            return
        try:
            import torch
            from ultralytics import YOLO
            from ultralytics.cfg import DEFAULT_CFG_DICT
        except ImportError as missing:
            raise RuntimeError(
                'real video needs YOLO, which is not installed: pip install -e ".[yolo]"'
            ) from missing

        model = YOLO(self.model_name)
        exported = isinstance(model.model, str | Path)  # not loaded yet, only its name is known
        if exported and self.is_world_model:
            raise ValueError("YOLO-World only works as a .pt file, not as an exported one")
        if self.is_world_model and self.target_classes:
            prompts = {WORLD_CLASS_PROMPTS.get(c, c): c for c in sorted(self.target_classes)}
            self._label_of_prompt = prompts
            model.set_classes(list(prompts))

        elif self.target_classes:
            known = {name.lower() for name in model.names.values()}
            unknown = self.target_classes - known
            if unknown and self.strict_classes:
                raise ValueError(
                    f"{self.model_name} doesn't know {', '.join(sorted(unknown))}. "
                    f"It knows {', '.join(sorted(model.names.values()))}"
                )
            if known != COCO_CLASSES and not self.strict_classes:
                self.target_classes = None  # trained for something else: look for all of it

        if self.device in (None, "", "auto"):
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "PyTorch can't use an NVIDIA GPU here. See https://pytorch.org/get-started/locally/"
            )
        if self.device == "cpu" and self.model_name.endswith(".engine"):
            raise RuntimeError(f"{self.model_name} only runs on an NVIDIA GPU")
        if not exported:
            model.to(self.device)
        if self.device == "cpu" and re.search(rf"\d[lx]u?(-seg)?{_ENDING}$", self.model_name):
            logger.warning("%s will be slow without a GPU; try yolo11n.pt", self.model_name)

        self._options = {
            "imgsz": self.img_size,
            "conf": self.conf_threshold,
            "iou": self.nms_iou,
            "retina_masks": self.use_segmentation,  # outlines that line up with the picture
            "verbose": False,
        }
        if self.target_classes is not None and not self.is_world_model:
            self._options["classes"] = [
                i for i, name in model.names.items() if name.lower() in self.target_classes
            ]
        if exported:
            self._options["device"] = self.device  # there is no to() for these
            self._try_out(model)
        elif self._use_half and self.device.startswith("cuda"):
            # Newer ultralytics versions renamed half=True to quantize=16.
            half = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
            self._options.update(half)

        self.model = model
        logger.info(
            "Loaded %s on %s, looking for %s",
            self.model_name,
            self.device,
            ", ".join(sorted(self.target_classes or model.names.values())),
        )

    def _try_out(self, model: Any) -> None:
        """Run an exported model once. YOLO only opens it now, so a bad file is noticed here."""
        try:
            model(np.zeros((self.img_size, self.img_size, 3), np.uint8), **self._options)
        except Exception as problem:  # each kind of file fails in its own way
            raise RuntimeError(
                f"{self.model_name} can't be used here ({problem}). Try exporting it again"
            ) from problem
        size = max(model.predictor.imgsz)
        if size != self.img_size:
            logger.warning(
                "%s was exported for a picture size of %d, so %d is not used",
                self.model_name,
                size,
                self.img_size,
            )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Find everything of interest in one BGR frame."""
        self.load()
        result = self.model(frame, **self._options)[0]
        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        height, width = frame.shape[:2]
        smallest = self.min_box_size * min(width / 1280, height / 720)

        detections = []
        # Each row: x1, y1, x2, y2, confidence, class.
        for i, (*bbox, confidence, class_id) in enumerate(result.boxes.data.cpu().numpy().tolist()):
            x1, y1, x2, y2 = bbox
            if min(x2 - x1, y2 - y1) < smallest:
                continue
            name = result.names[int(class_id)]
            detections.append(
                Detection(
                    bbox,
                    self._label_of_prompt.get(name, name).lower(),  # some models say "Car"
                    confidence,
                    int(class_id),
                    mask=None if masks is None else masks[i],
                )
            )
        # YOLO-World often finds one object under several names.
        return keep_most_confident(detections) if self.is_world_model else detections
