"""Finds vehicles in a frame with YOLO.

Three kinds of model work:

* YOLO11 (or YOLOv8, YOLO26) knows the 80 classes of the COCO dataset: car, truck,
  person and so on.
* YOLO-World looks for anything you name, such as "forklift". It is a larger and slower
  model, so it is used only for classes that are not in COCO.
* A model you trained yourself knows the classes it was trained on.

These can also be exported to OpenVINO, ONNX (.onnx) and TensorRT (.engine), which are
faster on some computers. docs/jetson.md is about TensorRT.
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

# torch and ultralytics are only imported when a model is loaded, because that takes seconds and
# the sample clip works without them.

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

# YOLO-World can find one object under several names. Boxes that overlap by more than this
# are one object.
WORLD_IOU = 0.5

# YOLO-World reads its class names as text. Words that can mean several things are sent as a
# longer description.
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

# How the name of a model ends: as published, or after an export. OpenVINO makes a folder.
_ENDING = r"(\.pt|\.onnx|\.engine|_openvino_model/?)"


@dataclass(eq=False)
class Detection:
    """One object YOLO found in one frame."""

    bbox: list[float]  # [x1, y1, x2, y2] in pixels
    class_label: str
    confidence: float  # 0 to 1
    mask: np.ndarray | None = None  # its exact shape, with --segmentation


def is_official(model_name: str) -> bool:
    """True for a model published by Ultralytics, such as yolo11n.pt, or an export of one.

    These know exactly the COCO classes.
    """
    return bool(re.fullmatch(rf"yolov?\d+[a-z]?u?(-seg)?{_ENDING}", Path(model_name).name.lower()))


def keep_most_confident(detections: list[Detection]) -> list[Detection]:
    """Of boxes that overlap by more than WORLD_IOU, keep the most confident, of any class."""
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: -d.confidence):
        if all(iou(det.bbox, other.bbox) <= WORLD_IOU for other in kept):
            kept.append(det)
    return kept


def _half_precision() -> dict:
    """The option for half precision. Newer versions of ultralytics renamed half to quantize."""
    from ultralytics.cfg import DEFAULT_CFG_DICT

    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


class ObjectDetector:
    """YOLO. The model is loaded by ``load()``, or else on the first frame."""

    DEFAULT_WORLD_MODEL = "yolov8x-worldv2.pt"

    # The lowest confidence used with YOLO-World.
    LOWEST_WORLD_CONFIDENCE = 0.35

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
            model_name: From yolo11n.pt (fastest) to yolo11x.pt (most accurate), a
                model you trained, or an exported one. Official models are
                downloaded on first use.
            conf_threshold: Drop boxes with a lower confidence than this. For
                YOLO-World it is at least LOWEST_WORLD_CONFIDENCE.
            img_size: Frames are shrunk to this size for YOLO. A larger size finds
                smaller vehicles but is slower. Most exports have one fixed size.
            use_segmentation: Also find the exact shape of each object (not with
                YOLO-World).
            target_classes: Classes to look for. None means all the model knows.
                With an official model, any name outside COCO switches to YOLO-World.
            use_half: Half precision, only on a GPU. An exported model keeps the
                precision it was exported with.
            device: "auto" (a GPU if there is one), "cpu", "cuda" or "cuda:1".
            min_box_size: Drop boxes narrower or lower than this, in pixels of a
                1280x720 frame. It is scaled for other sizes.
            nms_iou: If two boxes of one class overlap more than this, keep the
                more confident one.
            strict_classes: Raise an error if a model you trained doesn't know all
                ``target_classes``. If False, look for everything it knows instead.
        """
        self.target_classes = target_classes
        self.img_size = img_size
        self.min_box_size = min_box_size
        self.nms_iou = nms_iou
        self.strict_classes = strict_classes
        self.is_world_model = "world" in Path(model_name).name.lower()
        unknown = (target_classes or set()) - COCO_CLASSES
        if unknown and is_official(model_name):
            logger.info("YOLO doesn't know %s, so using YOLO-World", ", ".join(sorted(unknown)))
            model_name = self.DEFAULT_WORLD_MODEL
            self.is_world_model = True

        self.conf_threshold = conf_threshold
        if self.is_world_model and conf_threshold < self.LOWEST_WORLD_CONFIDENCE:
            self.conf_threshold = self.LOWEST_WORLD_CONFIDENCE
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
        """Load the model, and download it first if necessary."""
        if self.model is not None:
            return
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as missing:
            raise RuntimeError(
                'YOLO is not installed. Install it with: pip install -e ".[yolo]"'
            ) from missing

        try:
            model = YOLO(self.model_name)
        except FileNotFoundError:
            raise ValueError(f"no such model: {self.model_name}") from None
        except TypeError as problem:  # an interrupted download, for example
            raise ValueError(
                f"{self.model_name} is damaged. If YOLO downloaded it, delete it and try again"
            ) from problem
        # YOLO opens an exported model later. Until then, model.model is only its path.
        is_exported = isinstance(model.model, str | Path)

        self.device = self._choose_device(torch.cuda.is_available())
        self._options = {
            "imgsz": self.img_size,
            "conf": self.conf_threshold,
            "iou": self.nms_iou,
            "retina_masks": self.use_segmentation,  # masks as large as the frame
            "verbose": False,
        }
        if is_exported:
            if self.is_world_model:
                raise ValueError("YOLO-World only works as a .pt file, not as an exported one")
            self._options["device"] = self.device  # to() only works with .pt files
            self._try_out(model)
        else:
            model.to(self.device)
            if self._use_half and self.device.startswith("cuda"):
                self._options.update(_half_precision())
        if self.is_world_model:
            self._set_prompts(model)
        else:
            self._choose_classes(model.names)

        self.model = model
        classes = ", ".join(sorted(self.target_classes or model.names.values()))
        logger.info("Loaded %s on %s, looking for %s", self.model_name, self.device, classes)

    def _choose_device(self, has_gpu: bool) -> str:
        device = self.device
        if device == "auto":
            device = "cuda" if has_gpu else "cpu"
        if device.startswith("cuda") and not has_gpu:
            raise RuntimeError(
                "PyTorch can't use an NVIDIA GPU here. See https://pytorch.org/get-started/locally/"
            )
        if device == "cpu" and self.model_name.endswith(".engine"):
            raise RuntimeError(f"{self.model_name} only runs on an NVIDIA GPU")
        # The two largest sizes, such as yolo11l.pt and yolo11x-seg.onnx.
        if device == "cpu" and re.search(rf"\d[lx]u?(-seg)?{_ENDING}$", self.model_name):
            logger.warning("%s will be slow without a GPU; try yolo11n.pt", self.model_name)
        return device

    def _set_prompts(self, model: Any) -> None:
        """Tell YOLO-World what to look for. Without target classes it uses its own list."""
        if self.target_classes:
            names = sorted(self.target_classes)
            self._label_of_prompt = {WORLD_CLASS_PROMPTS.get(name, name): name for name in names}
            model.set_classes(list(self._label_of_prompt))

    def _choose_classes(self, names: dict[int, str]) -> None:
        """Look only for the target classes. ``names`` are those the model knows."""
        if not self.target_classes:
            return
        known = {name.lower() for name in names.values()}
        if not self.strict_classes and known != COCO_CLASSES:
            self.target_classes = None  # a model you trained: look for everything it knows
            return
        unknown = self.target_classes - known
        if unknown:
            raise ValueError(
                f"{self.model_name} doesn't know {', '.join(sorted(unknown))}. "
                f"It knows {', '.join(sorted(names.values()))}"
            )
        self._options["classes"] = [
            class_id for class_id, name in names.items() if name.lower() in self.target_classes
        ]

    def _try_out(self, model: Any) -> None:
        """Run an exported model once, because YOLO only opens the file then."""
        try:
            model(np.zeros((self.img_size, self.img_size, 3), np.uint8), **self._options)
        except Exception as problem:  # every file format raises its own type of error
            raise RuntimeError(
                f"{self.model_name} can't be used here ({problem}). Try exporting it again"
            ) from problem
        size = max(model.predictor.imgsz)
        if size != self.img_size:
            logger.warning(
                "%s was exported for an image size of %d, so %d is not used",
                self.model_name,
                size,
                self.img_size,
            )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Find all target classes in one BGR frame."""
        self.load()
        result = self.model(frame, **self._options)[0]
        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        height, width = frame.shape[:2]
        smallest = self.min_box_size * min(width / 1280, height / 720)

        detections = []
        for i, row in enumerate(result.boxes.data.cpu().numpy().tolist()):
            x1, y1, x2, y2, confidence, class_id = row
            if min(x2 - x1, y2 - y1) < smallest:
                continue
            name = result.names[int(class_id)]
            label = self._label_of_prompt.get(name, name).lower()  # some models say "Car"
            mask = masks[i] if masks is not None else None
            detections.append(Detection([x1, y1, x2, y2], label, confidence, mask))
        return keep_most_confident(detections) if self.is_world_model else detections
