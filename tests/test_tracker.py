"""Matching boxes to tracks, and one number per vehicle."""

import pytest
from helpers import track

from flowcount.detector import Detection
from flowcount.tracker import Tracker


def car(x, conf=0.9, label="car", width=100):
    return Detection([x, 100, x + width, 160], label, conf)


def ids_and_labels(tracks):
    return [(t.id, t.class_label) for t in tracks]


def test_center_and_speed():
    moving = track(7, [0, 0, 10, 20], velocity=(3.0, 4.0))
    assert moving.get_center() == (5.0, 10.0)
    assert moving.get_speed() == 5.0


def test_history_and_velocity():
    tracker = Tracker(min_hits=1)
    for i in range(10):
        (moving,) = tracker.update([car(100 + 5 * i, conf=0.5 + i / 100)])
    assert moving.history == [(150 + 5 * i, 130) for i in range(10)]
    assert (moving.age, moving.hits, moving.confidence) == (9, 10, 0.59)
    assert moving.velocity == pytest.approx((5, 0), abs=0.1)


def test_new_track_is_shown_after_min_hits():
    tracker = Tracker(min_hits=3)
    assert [len(tracker.update([car(5 * i)])) for i in range(4)] == [0, 0, 1, 1]
    assert len(tracker.update([])) == 1  # a missed detection doesn't start this again


def test_max_age():
    tracker = Tracker(max_age=3)
    tracker.update([car(100)])
    followed = []
    for _ in range(4):
        tracker.update([])
        followed.append(len(tracker.followed))
    assert followed == [1, 1, 1, 0]


@pytest.mark.parametrize(
    ("conf", "time_since_update"),
    [
        (0.3, 0),  # too low to start a track, but enough to continue one
        (0.05, 1),  # below track_low_thresh, so it is ignored
    ],
)
def test_low_confidence(conf, time_since_update):
    tracker = Tracker(min_hits=1)
    assert tracker.update([car(100, conf)]) == []
    tracker.update([car(100)])
    (found,) = tracker.update([car(105, conf)])
    assert (found.id, found.time_since_update) == (1, time_since_update)


def test_skipped_frames_are_predicted():
    tracker = Tracker(min_hits=1)
    tracker.update([car(100)])
    shown = [*tracker.update([car(110)]), *tracker.predict_only(), *tracker.predict_only()]
    centers = [t.get_center()[0] for t in shown]
    assert centers == pytest.approx([160, 170, 180], abs=1)


@pytest.mark.parametrize("skipped", [0, 1, 2])
def test_one_missed_detection_is_bridged_and_two_are_not(skipped):
    """However many frames lie between two detections."""
    tracker = Tracker(min_hits=1, output_coast=1)

    def detect(boxes):
        shown = [len(tracker.predict_only()) for _ in range(skipped)]
        return [*shown, len(tracker.update(boxes))]

    assert detect([car(100)])[-1] == 1
    assert detect([]) == [1] * skipped + [1]
    assert detect([]) == [1] * skipped + [0]
    assert detect([car(100)])[-1] == 1  # not forgotten, only not shown
    assert tracker.followed[0].id == 1


@pytest.mark.parametrize("skipped", [0, 1, 2])
def test_fast_vehicle(skipped):
    """It moves 0.4 of its own length per frame, so up to 1.2 between two detections."""
    tracker, ids = Tracker(min_hits=1), set()
    for i in range(8):
        ids |= {t.id for t in tracker.update([car(40 * i * (skipped + 1))])}
        for _ in range(skipped):
            tracker.predict_only()
    assert ids == {1}


def test_label_changes_keep_the_id():
    tracker, seen = Tracker(min_hits=1), set()
    for i, label in enumerate(["car"] * 10 + ["truck"] * 4 + ["bus"] * 2 + ["car"] * 5):
        seen |= set(ids_and_labels(tracker.update([car(100 + 5 * i, label=label)])))
    assert seen == {(1, "car")}


def test_one_confident_mistake_does_not_change_the_label():
    tracker = Tracker(min_hits=1)
    for label, conf in [("car", 0.6)] * 5 + [("truck", 0.9)]:
        tracks = tracker.update([car(100, conf, label)])
    assert ids_and_labels(tracks) == [(1, "car")]


def test_two_boxes_on_one_vehicle():
    tracker = Tracker(min_hits=1)
    for i in range(5):
        x = 100 + 5 * i
        tracks = tracker.update([car(x, 0.55, "truck"), car(x + 2, 0.8)])
    assert ids_and_labels(tracks) == [(1, "car")]


@pytest.mark.parametrize("iou_threshold", [0.1, 0.3, 0.6])
@pytest.mark.parametrize("labels", [("car", "car"), ("car", "truck"), ("motorcycle", "bicycle")])
def test_vehicle_and_its_long_shadow(labels, iou_threshold):
    """What YOLO drew in one frame with a low sun: the car alone, and the car with its shadow."""
    tracker = Tracker(min_hits=1, iou_threshold=iou_threshold)
    for _ in range(5):
        alone = Detection([439, 253, 474, 280], labels[0], 0.70)
        with_shadow = Detection([436, 256, 503, 281], labels[1], 0.40)
        tracks = tracker.update([alone, with_shadow])
    assert [t.id for t in tracks] == [1]
    assert tracks[0].bbox == pytest.approx(alone.bbox)


@pytest.mark.parametrize(
    "other",
    [
        [130, 100, 230, 160],  # overlaps by more than half, but a third of it is outside
        [110, 125, 150, 155],  # inside, but far too small to be the same vehicle
    ],
)
def test_vehicle_in_front_of_another(other):
    tracks = Tracker(min_hits=1).update([car(100, 0.9, "truck"), Detection(other, "car", 0.8)])
    assert ids_and_labels(tracks) == [(1, "truck"), (2, "car")]


def test_half_hidden_car_that_is_not_matched():
    """Its old number has no box in this frame, so the car isn't a second box and gets a new one."""
    tracker = Tracker(min_hits=1, iou_threshold=0.6)
    for _ in range(3):
        tracker.update([car(100)])
    tracks = tracker.update([car(100, width=50)])
    assert [(t.id, t.time_since_update) for t in tracks] == [(1, 1), (2, 0)]


def test_car_drives_past_another():
    """Both have a number before one box lies inside the other, and both keep it."""
    tracker = Tracker(min_hits=1)
    for x in range(0, 200, 5):
        passing = Detection([x, 105, x + 80, 155], "car", 0.6)
        tracks = tracker.update([car(100, 0.9), passing])
        assert [(t.id, t.time_since_update) for t in tracks] == [(1, 0), (2, 0)]


def test_person_in_front_of_a_car():
    tracks = Tracker(min_hits=1).update([car(104, 0.9, "person"), car(100, 0.6)])
    assert ids_and_labels(tracks) == [(1, "person"), (2, "car")]


@pytest.mark.parametrize(("class_aware", "ids"), [(True, [1, 2]), (False, [1])])
@pytest.mark.parametrize("other", ["car", "dog"])
def test_class_aware(class_aware, ids, other):
    tracker = Tracker(min_hits=1, class_aware=class_aware)
    tracker.update([car(100, label=other)])
    assert [t.id for t in tracker.update([car(100, label="person")])] == ids


def test_too_little_overlap_is_a_new_track():
    tracker = Tracker(min_hits=1, iou_threshold=0.3)
    for _ in range(3):
        tracker.update([car(0)])
    assert [t.id for t in tracker.update([car(80)])] == [1, 2]  # an IOU of 1/9


def test_each_box_gets_its_own_track():
    """The second box overlaps the track of its neighbor more than its own."""
    tracker = Tracker(min_hits=1)
    for _ in range(3):
        tracker.update([car(0), car(95)])
    tracks = tracker.update([car(0), car(45)])
    assert [(t.id, t.time_since_update) for t in tracks] == [(1, 0), (2, 0)]


def test_occluded_vehicle_keeps_its_size():
    """Its visible part shrinks by 8 pixels a frame until it is fully hidden."""
    tracker = Tracker(min_hits=1)
    for width in [100] * 6 + [100, 92, 84, 76, 68, 60]:
        tracker.update([car(100, width=width)])
    for _ in range(10):
        tracker.update([])
    left, _, right, _ = tracker.followed[0].motion.bbox
    assert right - left > 40


def rider(x, found="both", bike="bicycle"):
    """YOLO's boxes for a person on a bike: the person, the bike, or both."""
    person = Detection([x + 10, 80, x + 40, 150], "person", 0.6)
    two_wheeler = Detection([x, 110, x + 50, 170], bike, 0.5)
    boxes = {"both": [person, two_wheeler], "person": [person], "bike": [two_wheeler]}
    return boxes[found]


def test_rider_and_bike_are_one():
    tracker = Tracker()
    for i in range(10):
        tracks = tracker.update(rider(100 + 5 * i))
    assert ids_and_labels(tracks) == [(1, "bicycle")]
    assert tracks[0].bbox == pytest.approx([145, 80, 195, 170], abs=3)  # around both


def test_rider_or_bike_is_sometimes_missed():
    """From far away YOLO finds only the person. Later it misses one or the other."""
    tracker = Tracker()
    for i, found in enumerate(["person"] * 8 + ["both", "person", "bike", "both", "person"] * 3):
        tracks = tracker.update(rider(100 + 5 * i, found, "motorcycle"))
    assert ids_and_labels(tracks) == [(1, "motorcycle")]


def test_yolo_is_unsure_about_a_cyclist():
    """It finds the person at first, and later only the bike, with a low confidence."""
    tracker = Tracker()
    for i, (found, confidence) in enumerate([("person", 0.6)] * 5 + [("bike", 0.2)] * 15):
        (box,) = rider(100 + 5 * i, found)
        box.confidence = confidence
        tracks = tracker.update([box])
    assert [(t.id, t.time_since_update) for t in tracks] == [(1, 0)]


def test_bike_is_missed_for_a_while():
    """Seen from the side, the person covers less than a third of the box around both."""
    tracker, seen = Tracker(), set()
    for i in range(60):
        x = 100 + 7 * i
        boxes = [Detection([x + 28, 80, x + 56, 130], "person", 0.9)]
        if i % 10 < 6:
            boxes.append(Detection([x, 115, x + 75, 165], "bicycle", 0.9))
        seen |= set(ids_and_labels(tracker.update(boxes)))
    assert seen == {(1, "bicycle")}
    assert tracker.followed[0].time_since_update == 0  # the person was found in every frame


def test_rider_with_a_foot_below_the_wheels():
    bike = Detection([100, 110, 150, 170], "bicycle", 0.9)
    person = Detection([110, 80, 140, 175], "person", 0.9)
    assert ids_and_labels(Tracker(min_hits=1).update([bike, person])) == [(1, "bicycle")]


def test_one_wrong_bike_box_on_a_pedestrian():
    tracker = Tracker()
    for i, found in enumerate(["person"] * 8 + ["bike", "person"]):
        tracks = tracker.update(rider(100 + 5 * i, found))
    assert ids_and_labels(tracks) == [(1, "person")]


def test_confident_person_on_an_uncertain_bike():
    person, bike = rider(100)
    bike.confidence = 0.2  # too low to start a track on its own
    assert ids_and_labels(Tracker(min_hits=1).update([person, bike])) == [(1, "bicycle")]


@pytest.mark.parametrize(
    "person",
    [
        [110, 100, 140, 190],  # in front of it: the feet are lower than the wheels
        [165, 80, 195, 150],  # next to it, on the right
        [55, 80, 85, 150],  # and on the left
        [110, 20, 140, 100],  # behind it, farther away
        [110, 120, 140, 165],  # a child behind it, lower than the handlebars
    ],
)
def test_person_near_a_bike_is_not_its_rider(person):
    bike = Detection([100, 110, 150, 170], "bicycle", 0.8)
    tracks = Tracker(min_hits=1).update([bike, Detection(person, "person", 0.8)])
    assert ids_and_labels(tracks) == [(1, "bicycle"), (2, "person")]


@pytest.mark.parametrize("step", [2, 4])
def test_person_walks_behind_parked_bikes(step):
    tracker, seen = Tracker(), set()
    bikes = [Detection([x, 110, x + 30, 170], "bicycle", 0.8) for x in range(300, 470, 34)]
    for x in range(0, 600, step):
        person = Detection([x, 50, x + 40, 165], "person", 0.8)
        seen |= set(ids_and_labels(tracker.update([*bikes, person])))
    assert sorted(label for _, label in seen) == ["bicycle"] * 5 + ["person"]


def test_person_walks_past_a_hidden_cyclist():
    tracker = Tracker()
    for i in range(10):
        tracker.update(rider(100 + 5 * i))
    for _ in range(3):
        tracks = tracker.update([Detection([190, 60, 215, 150], "person", 0.9)])
    assert ids_and_labels(tracks) == [(2, "person")]


def test_cyclist_waits_at_a_red_light():
    """A bike that stands still isn't parked while there is a rider on it."""
    tracker = Tracker()
    for i in range(100):
        tracks = tracker.update(rider(100 + 5 * min(i, 20)))
    assert ids_and_labels(tracks) == [(1, "bicycle")]
