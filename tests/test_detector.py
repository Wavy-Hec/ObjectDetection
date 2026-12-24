"""Finding vehicles. YOLO itself is replaced by a stand-in, so it isn't needed."""

import sys
import types

import numpy as np
import pytest

from flowcount.detector import (
    COCO_CLASSES,
    Detection,
    ObjectDetector,
    is_official,
    keep_most_confident,
    needs_yolo_world,
)


def test_needs_yolo_world_none():
    assert needs_yolo_world(None) is False


def test_needs_yolo_world_coco_subset():
    assert needs_yolo_world({"person", "car", "cell phone"}) is False


def test_needs_yolo_world_custom_class():
    assert needs_yolo_world({"person", "screwdriver"}) is True


def test_coco_classes_sane():
    assert "person" in COCO_CLASSES
    assert len(COCO_CLASSES) == 80


def test_of_two_boxes_on_one_object_the_more_confident_one_stays():
    sure = Detection([0, 0, 100, 100], "person", 0.9)
    unsure = Detection([5, 5, 105, 105], "badge", 0.6)
    assert keep_most_confident([unsure, sure]) == [sure]


def test_boxes_that_are_apart_both_stay():
    person = Detection([0, 0, 50, 50], "person", 0.9)
    car = Detection([200, 200, 260, 260], "car", 0.8)
    assert keep_most_confident([person, car]) == [person, car]
    assert keep_most_confident([]) == []


class Numbers:
    """A tensor, as far as the detector can tell."""

    def __init__(self, rows):
        self.rows = np.array(rows, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.rows


@pytest.fixture
def yolo(monkeypatch):
    """Installs a fake ultralytics; returns what it was called with and what it answers."""
    fake = types.SimpleNamespace(
        calls=[],
        gpu=False,
        device=None,
        prompts=None,
        settings={"half": None, "quantize": None},
        boxes=[[10, 10, 90, 70, 0.8, 2]],
        masks=None,
        names=None,
        exported_size=640,  # for a model that isn't a .pt file
        broken=None,
    )

    class Model:
        names = {0: "person", 2: "car", 7: "truck"}

        def __init__(self, name):
            fake.name = name
            self.names = fake.names or self.names
            self.model = object() if name.endswith(".pt") else name
            self.predictor = types.SimpleNamespace(imgsz=[384, fake.exported_size])

        def to(self, device):
            if isinstance(self.model, str):
                raise TypeError("should be a *.pt PyTorch model to run this method")
            fake.device = device

        def set_classes(self, prompts):
            fake.prompts = prompts
            self.names = dict(enumerate(prompts))

        def __call__(self, frame, **options):
            if fake.broken:
                raise fake.broken
            fake.calls.append(options)
            boxes = types.SimpleNamespace(data=Numbers(fake.boxes))
            return [types.SimpleNamespace(boxes=boxes, masks=fake.masks, names=self.names)]

    cuda = types.SimpleNamespace(is_available=lambda: fake.gpu)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Model))
    settings = types.SimpleNamespace(DEFAULT_CFG_DICT=fake.settings)
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", settings)
    return fake


FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


def test_reads_yolos_answer(yolo):
    (found,) = ObjectDetector().detect(FRAME)
    assert (found.class_label, found.class_id, found.bbox) == ("car", 2, [10, 10, 90, 70])
    assert found.confidence == pytest.approx(0.8)


def test_every_setting_reaches_yolo(yolo):
    ObjectDetector(
        "yolo11m.pt", conf_threshold=0.3, img_size=960, nms_iou=0.6, target_classes={"car"}
    ).detect(FRAME)
    (options,) = yolo.calls
    assert yolo.name == "yolo11m.pt"
    assert (options["conf"], options["imgsz"], options["iou"]) == (0.3, 960, 0.6)
    assert options["classes"] == [2]


@pytest.mark.parametrize(
    ("width", "height", "smallest"),
    [(1280, 720, 20), (640, 360, 10), (640, 720, 10), (1280, 360, 10)],
)
def test_tiny_boxes_are_dropped_in_proportion_to_the_picture(yolo, width, height, smallest):
    just_right = [30, 40, 30 + smallest, 40 + smallest, 0.9, 2]
    too_small = [30, 40, 29 + smallest, 90, 0.9, 2]
    yolo.boxes = [just_right, too_small]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    (found,) = ObjectDetector(min_box_size=20).detect(frame)
    assert found.bbox == just_right[:4]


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
    ("gpu", "asked", "used"),
    [
        (False, "auto", "cpu"),
        (True, "auto", "cuda"),
        (True, "cpu", "cpu"),
        (True, "cuda:1", "cuda:1"),
    ],
)
def test_yolo_runs_where_it_was_told_to(yolo, gpu, asked, used):
    yolo.gpu = gpu
    ObjectDetector(device=asked).load()
    assert yolo.device == used


def test_segmentation_gives_every_vehicle_its_outline(yolo):
    yolo.masks = types.SimpleNamespace(data=Numbers([[[0, 1], [1, 1]]]))
    (found,) = ObjectDetector(use_segmentation=True).detect(FRAME)
    assert yolo.name == "yolo11n-seg.pt" and yolo.calls[0]["retina_masks"]
    assert found.mask.tolist() == [[0, 1], [1, 1]]


def test_yolo_world_answers_with_the_names_that_were_asked_for(yolo):
    yolo.boxes = [[10, 10, 90, 70, 0.8, 1], [12, 11, 91, 72, 0.5, 0]]  # one thing, two names
    detector = ObjectDetector(target_classes={"pen", "forklift"})
    (found,) = detector.detect(FRAME)
    assert yolo.name == ObjectDetector.DEFAULT_WORLD_MODEL
    assert yolo.prompts == ["forklift", "pen for writing"]
    assert found.class_label == "pen"
    assert yolo.calls[0]["conf"] == ObjectDetector.DEFAULT_WORLD_CONFIDENCE


def test_a_model_you_trained_is_asked_for_everything_it_knows(yolo):
    yolo.names = {0: "vehicle", 1: "cyclist"}
    yolo.boxes = [[10, 10, 90, 70, 0.8, 0]]
    detector = ObjectDetector("mytraffic.pt", target_classes={"car", "bus"}, strict_classes=False)
    (found,) = detector.detect(FRAME)
    assert yolo.name == "mytraffic.pt"
    assert found.class_label == "vehicle"
    assert "classes" not in yolo.calls[0]


def test_a_class_of_a_model_you_trained_can_be_picked(yolo):
    yolo.names = {0: "Vehicle", 1: "Cyclist"}
    yolo.boxes = [[10, 10, 90, 70, 0.8, 1]]
    (found,) = ObjectDetector("mytraffic.pt", target_classes={"cyclist"}).detect(FRAME)
    assert yolo.name == "mytraffic.pt"  # and not YOLO-World
    assert yolo.calls[0]["classes"] == [1]
    assert found.class_label == "cyclist"  # in small letters, like everywhere else


def test_a_class_your_model_does_not_know_is_an_error(yolo):
    yolo.names = {0: "vehicle", 1: "cyclist"}
    detector = ObjectDetector("mytraffic.pt", target_classes={"tram"})
    with pytest.raises(ValueError, match="mytraffic.pt doesn't know tram. It knows cyclist, veh"):
        detector.load()


def test_a_folder_called_world_changes_nothing(yolo):
    detector = ObjectDetector("/home/me/hello-world/yolo11n.pt")
    assert not detector.is_world_model
    assert detector.conf_threshold == 0.20


def test_asking_for_a_gpu_that_is_not_there(yolo):
    with pytest.raises(RuntimeError, match="PyTorch can't use an NVIDIA GPU here"):
        ObjectDetector(device="cuda").load()


def test_missing_yolo_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # makes the import fail
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match=r'pip install -e "\.\[yolo\]"'):
        ObjectDetector().load()


@pytest.mark.parametrize(
    ("name", "asked", "used"), [("forklift", 0.2, 0.35), ("forklift", 0.6, 0.6), ("car", 0.2, 0.2)]
)
def test_yolo_world_gets_a_higher_bar(name, asked, used):
    assert ObjectDetector(target_classes={name}, conf_threshold=asked).conf_threshold == used


@pytest.mark.parametrize("asked", [True, False])
def test_a_model_you_trained_may_know_the_usual_types_and_more(yolo, asked):
    yolo.names = {0: "car", 1: "bus", 2: "van"}
    ObjectDetector("best.pt", target_classes={"car", "bus"}, strict_classes=asked).detect(FRAME)
    assert yolo.calls[0].get("classes") == ([0, 1] if asked else None)


@pytest.mark.parametrize(
    ("name", "slow"),
    [
        ("my_model.pt", 0),
        ("yolo11n.pt", 0),
        ("yolo11l.pt", 1),
        ("yolo11x-seg.pt", 1),
        ("yolo11x.onnx", 1),
    ],
)
def test_only_large_models_are_called_slow(yolo, caplog, name, slow):
    ObjectDetector(name).load()
    assert ("will be slow" in caplog.text) == bool(slow)


EXPORTED = ["yolo11n.onnx", "yolo11n.engine", "yolo11n_openvino_model"]


@pytest.mark.parametrize("name", [*EXPORTED, "models/yolo11n_openvino_model/", "yolo11s-seg.onnx"])
def test_an_export_of_an_official_model_is_official(name):
    assert is_official(name)
    assert not is_official(name.replace("yolo11", "best"))


@pytest.mark.parametrize("name", EXPORTED)
def test_an_exported_model_is_told_the_device_and_no_precision(yolo, name):
    yolo.gpu = True
    (found,) = ObjectDetector(name, device="cuda:1", target_classes={"car"}).detect(FRAME)
    options = yolo.calls[-1]
    assert found.class_label == "car"
    assert options["device"] == "cuda:1" and options["classes"] == [2]
    assert not {"half", "quantize"} & set(options)


def test_an_exported_model_is_opened_by_load(yolo):
    yolo.broken = TypeError("the file is truncated")
    with pytest.raises(RuntimeError, match=r"can't be used here \(the file is truncated\)"):
        ObjectDetector("yolo11n.onnx").load()


@pytest.mark.parametrize(("asked", "warned"), [(640, False), (960, True)])
def test_a_picture_size_that_an_exported_model_ignores(yolo, caplog, asked, warned):
    ObjectDetector("yolo11n.onnx", img_size=asked).load()
    assert ("exported for a picture size of 640, so 960 is not used" in caplog.text) == warned


@pytest.mark.parametrize("gpu", [True, False])
def test_an_engine_does_not_run_on_a_cpu(yolo, gpu):
    yolo.gpu = gpu
    with pytest.raises(RuntimeError, match=r"yolo11n\.engine only runs on an NVIDIA GPU"):
        ObjectDetector("yolo11n.engine", device="cpu" if gpu else "auto").load()


@pytest.mark.parametrize(
    ("name", "used"),
    [
        ("yolo11n.onnx", "yolo11n-seg.onnx"),
        ("yolo11n-seg.onnx", "yolo11n-seg.onnx"),
        ("yolo11n_openvino_model", "yolo11n-seg_openvino_model"),
    ],
)
def test_segmentation_uses_the_exported_model_for_shapes(name, used):
    assert ObjectDetector(name, use_segmentation=True).model_name == used


def test_an_exported_yolo_world_is_refused(yolo):
    with pytest.raises(ValueError, match="only works as a .pt file"):
        ObjectDetector("yolov8x-worldv2.onnx", target_classes={"forklift"}).load()
