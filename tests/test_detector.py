"""The detector, with a fake YOLO so that the real one isn't needed."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from flowcount.detector import Detection, ObjectDetector, is_official, keep_most_confident

FRAME = np.zeros((100, 100, 3), dtype=np.uint8)
EXPORTED = ["yolo11n.onnx", "yolo11n.engine", "yolo11n_openvino_model"]


class Numbers:
    """Has the methods of a tensor that the detector uses."""

    def __init__(self, rows):
        self.rows = np.array(rows, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.rows


@pytest.fixture
def yolo(monkeypatch):
    """Installs a fake ultralytics. Returns what it answers and what it was called with."""
    fake = SimpleNamespace(
        calls=[],
        gpu=False,
        device=None,
        prompts=None,
        settings={"half": None, "quantize": None},
        boxes=[[10, 10, 90, 70, 0.8, 2]],
        masks=None,
        names={0: "person", 2: "car", 7: "truck"},
        exported_size=640,  # for a model that isn't a .pt file
        error=None,  # raised when an exported model is opened
    )

    class Model:
        def __init__(self, name):
            if "missing" in name:
                raise FileNotFoundError(2, "No such file or directory", name)
            fake.name = name
            self.model = object() if name.endswith(".pt") else name
            self.predictor = SimpleNamespace(imgsz=[384, fake.exported_size])

        @property
        def names(self):
            if fake.error:
                raise fake.error
            return fake.names

        def to(self, device):
            if isinstance(self.model, str):
                raise TypeError("should be a *.pt PyTorch model to run this method")
            fake.device = device

        def set_classes(self, prompts):
            fake.prompts = prompts
            fake.names = dict(enumerate(prompts))

        def __call__(self, frame, **options):
            if fake.error:
                raise fake.error
            fake.calls.append(options)
            boxes = SimpleNamespace(data=Numbers(fake.boxes))
            return [SimpleNamespace(boxes=boxes, masks=fake.masks, names=fake.names)]

    cuda = SimpleNamespace(is_available=lambda: fake.gpu)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model))
    settings = SimpleNamespace(DEFAULT_CFG_DICT=fake.settings)
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", settings)
    return fake


# Results


def test_detection(yolo):
    (found,) = ObjectDetector().detect(FRAME)
    assert (found.class_label, found.bbox) == ("car", [10, 10, 90, 70])
    assert found.confidence == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("width", "height", "smallest"),
    [(1280, 720, 20), (640, 360, 10), (640, 720, 10), (1280, 360, 10)],
)
def test_min_box_size_is_scaled(yolo, width, height, smallest):
    large_enough = [30, 40, 30 + smallest, 40 + smallest, 0.9, 2]
    too_small = [30, 40, 29 + smallest, 90, 0.9, 2]
    yolo.boxes = [large_enough, too_small]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    (found,) = ObjectDetector(min_box_size=20).detect(frame)
    assert found.bbox == large_enough[:4]


def test_segmentation(yolo):
    yolo.masks = SimpleNamespace(data=Numbers([[[0, 1], [1, 1]]]))
    (found,) = ObjectDetector(use_segmentation=True).detect(FRAME)
    assert yolo.name == "yolo11n-seg.pt" and yolo.calls[0]["retina_masks"]
    assert found.mask.tolist() == [[0, 1], [1, 1]]


def test_keep_most_confident():
    person = Detection([0, 0, 100, 100], "person", 0.9)
    badge = Detection([5, 5, 105, 105], "badge", 0.6)
    car = Detection([200, 200, 260, 260], "car", 0.5)
    assert keep_most_confident([badge, car, person]) == [person, car]
    assert keep_most_confident([]) == []


# Settings


def test_settings_reach_yolo(yolo):
    ObjectDetector(
        "yolo11m.pt", conf_threshold=0.3, img_size=960, nms_iou=0.6, target_classes={"car"}
    ).detect(FRAME)
    (options,) = yolo.calls
    assert yolo.name == "yolo11m.pt"
    assert (options["conf"], options["imgsz"], options["iou"]) == (0.3, 960, 0.6)
    assert options["classes"] == [2]


@pytest.mark.parametrize(
    ("gpu", "device", "used"),
    [
        (False, "auto", "cpu"),
        (True, "auto", "cuda"),
        (True, "cpu", "cpu"),
        (True, "cuda:1", "cuda:1"),
    ],
)
def test_device(yolo, gpu, device, used):
    yolo.gpu = gpu
    ObjectDetector(device=device).load()
    assert yolo.device == used


@pytest.mark.parametrize(
    ("gpu", "device", "knows_quantize", "expected"),
    [
        (False, "auto", True, {}),  # YOLO warns on every frame if told half=False
        (True, "auto", True, {"quantize": 16}),
        (True, "cuda:1", True, {"quantize": 16}),
        (True, "auto", False, {"half": True}),  # older versions
        (True, "cpu", True, {}),
    ],
)
def test_half_precision_only_on_a_gpu(yolo, gpu, device, knows_quantize, expected):
    yolo.gpu = gpu
    if not knows_quantize:
        del yolo.settings["quantize"]
    ObjectDetector(device=device).detect(FRAME)
    (options,) = yolo.calls
    assert {k: v for k, v in options.items() if k in ("half", "quantize")} == expected


@pytest.mark.parametrize(
    ("name", "slow"),
    [
        ("my_model.pt", False),
        ("yolo11n.pt", False),
        ("yolo11l.pt", True),
        ("yolo11x-seg.pt", True),
        ("yolo11x.onnx", True),
    ],
)
def test_warning_about_large_models(yolo, caplog, name, slow):
    ObjectDetector(name).load()
    assert ("will be slow" in caplog.text) == slow


# YOLO-World


def test_yolo_world(yolo):
    yolo.boxes = [[10, 10, 90, 70, 0.8, 1], [12, 11, 91, 72, 0.5, 0]]  # one object, two names
    (found,) = ObjectDetector(target_classes={"pen", "forklift"}).detect(FRAME)
    assert yolo.name == ObjectDetector.DEFAULT_WORLD_MODEL
    assert yolo.prompts == ["forklift", "pen for writing"]
    assert found.class_label == "pen"
    assert yolo.calls[0]["conf"] == ObjectDetector.LOWEST_WORLD_CONFIDENCE


@pytest.mark.parametrize(
    ("name", "asked", "used"), [("forklift", 0.2, 0.35), ("forklift", 0.6, 0.6), ("car", 0.2, 0.2)]
)
def test_lowest_confidence_for_yolo_world(name, asked, used):
    assert ObjectDetector(target_classes={name}, conf_threshold=asked).conf_threshold == used


def test_folder_named_world():
    detector = ObjectDetector("/home/me/hello-world/yolo11n.pt")
    assert not detector.is_world_model
    assert detector.conf_threshold == 0.20


# Your own models


def test_classes_of_your_own_model(yolo):
    yolo.names = {0: "Vehicle", 1: "Cyclist"}
    yolo.boxes = [[10, 10, 90, 70, 0.8, 1]]
    (found,) = ObjectDetector("mytraffic.pt", target_classes={"cyclist"}).detect(FRAME)
    assert yolo.name == "mytraffic.pt"  # and not YOLO-World
    assert yolo.calls[0]["classes"] == [1]
    assert found.class_label == "cyclist"


@pytest.mark.parametrize(
    ("names", "strict", "classes"),
    [
        ({0: "vehicle", 1: "cyclist"}, False, None),
        ({0: "car", 1: "bus", 2: "van"}, False, None),
        ({0: "car", 1: "bus", 2: "van"}, True, [0, 1]),
    ],
)
def test_strict_classes(yolo, names, strict, classes):
    yolo.names, yolo.boxes = names, []
    ObjectDetector("best.pt", target_classes={"car", "bus"}, strict_classes=strict).detect(FRAME)
    assert yolo.calls[0].get("classes") == classes


def test_class_the_model_does_not_know(yolo):
    yolo.names = {0: "vehicle", 1: "cyclist"}
    detector = ObjectDetector("mytraffic.pt", target_classes={"tram"})
    with pytest.raises(ValueError, match="mytraffic.pt doesn't know tram. It knows cyclist, veh"):
        detector.load()


# Exported models


@pytest.mark.parametrize("name", [*EXPORTED, "models/yolo11n_openvino_model/", "yolo11s-seg.onnx"])
def test_official_exports(name):
    assert is_official(name)
    assert not is_official(name.replace("yolo11", "best"))


@pytest.mark.parametrize("name", EXPORTED)
def test_options_for_an_exported_model(yolo, name):
    yolo.gpu = True
    (found,) = ObjectDetector(name, device="cuda:1", target_classes={"car"}).detect(FRAME)
    options = yolo.calls[-1]
    assert found.class_label == "car"
    assert options["device"] == "cuda:1" and options["classes"] == [2]
    assert not {"half", "quantize"} & set(options)


@pytest.mark.parametrize(("asked", "warned"), [(640, False), (960, True)])
def test_image_size_of_an_exported_model(yolo, caplog, asked, warned):
    ObjectDetector("yolo11n.onnx", img_size=asked).load()
    assert ("exported for an image size of 640, so 960 is not used" in caplog.text) == warned


@pytest.mark.parametrize(
    ("name", "used"),
    [
        ("yolo11n.onnx", "yolo11n-seg.onnx"),
        ("yolo11n-seg.onnx", "yolo11n-seg.onnx"),
        ("yolo11n_openvino_model", "yolo11n-seg_openvino_model"),
    ],
)
def test_segmentation_with_an_exported_model(name, used):
    assert ObjectDetector(name, use_segmentation=True).model_name == used


# Errors


@pytest.mark.parametrize("name", ["missing.pt", "missing.onnx"])
def test_missing_model(yolo, name):
    with pytest.raises(ValueError, match=f"^no such model: {name}$"):
        ObjectDetector(name).load()


def test_interrupted_download(yolo, monkeypatch):
    def damaged(name):
        raise TypeError("not a loadable checkpoint")

    monkeypatch.setattr("ultralytics.YOLO", damaged)
    with pytest.raises(ValueError, match="yolo11n.pt is damaged"):
        ObjectDetector().load()


def test_damaged_export(yolo):
    yolo.error = TypeError("the file is truncated")
    with pytest.raises(RuntimeError, match=r"can't be used here \(the file is truncated\)"):
        ObjectDetector("yolo11n.onnx", target_classes={"car"}).load()


def test_exported_yolo_world(yolo):
    with pytest.raises(ValueError, match="only works as a .pt file"):
        ObjectDetector("yolov8x-worldv2.onnx", target_classes={"forklift"}).load()


@pytest.mark.parametrize(("gpu", "device"), [(True, "cpu"), (False, "auto")])
def test_engine_without_a_gpu(yolo, gpu, device):
    yolo.gpu = gpu
    with pytest.raises(RuntimeError, match=r"yolo11n\.engine only runs on an NVIDIA GPU"):
        ObjectDetector("yolo11n.engine", device=device).load()


def test_cuda_without_a_gpu(yolo):
    with pytest.raises(RuntimeError, match="PyTorch can't use an NVIDIA GPU here"):
        ObjectDetector(device="cuda").load()


def test_yolo_is_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # makes the import fail
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(RuntimeError, match=r'pip install -e "\.\[yolo\]"'):
        ObjectDetector().load()
