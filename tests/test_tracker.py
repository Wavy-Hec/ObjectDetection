"""Following vehicles: matching boxes, trusting new ones, and one number per vehicle."""

import pytest

from flowcount.detector import Detection
from flowcount.tracker import Track, Tracker


def make_det(bbox, label="person", conf=0.9):
    return Detection(bbox=list(bbox), class_label=label, confidence=conf)


def test_single_object_gets_stable_id():
    tracker = Tracker(min_hits=1, iou_threshold=0.3)

    tracks = tracker.update([make_det([100, 100, 200, 200])])
    assert len(tracks) == 1
    first_id = tracks[0].id
    assert first_id == 1  # every Tracker numbers its own vehicles from 1

    moved = tracker.update([make_det([108, 106, 208, 206])])
    assert len(moved) == 1
    assert moved[0].id == first_id  # same object keeps its ID


def test_class_aware_matching_keeps_classes_separate():
    tracker = Tracker(min_hits=1)
    tracks = tracker.update(
        [
            make_det([100, 100, 200, 200], "person"),
            make_det([300, 300, 400, 400], "car"),
        ]
    )
    assert sorted(t.class_label for t in tracks) == ["car", "person"]
    assert len({t.id for t in tracks}) == 2


def test_track_expires_after_max_age():
    tracker = Tracker(min_hits=1, max_age=3)
    tracker.update([make_det([100, 100, 200, 200])])

    out = None
    for _ in range(6):
        out = tracker.update([])  # no detections -> track ages out

    assert out == []
    assert len(tracker.followed) == 0


def test_track_center_and_speed():
    track = Track(
        id=7,
        bbox=[0, 0, 10, 20],
        class_label="person",
        confidence=0.9,
        age=1,
        hits=1,
        time_since_update=0,
        velocity=(3.0, 4.0),
    )
    assert track.get_center() == (5.0, 10.0)
    assert track.get_speed() == 5.0  # 3-4-5 triangle


def test_a_track_says_where_the_vehicle_came_from_and_how_fast_it_is():
    """Lines look back to where a vehicle was first detected, and the exports have its speed."""
    tracker = Tracker(min_hits=1)
    for i in range(10):
        box = [100 + 5 * i, 100, 180 + 5 * i, 160]
        (track,) = tracker.update([make_det(box, "car", 0.5 + i / 100)])
    assert track.history == [(140 + 5 * i, 130) for i in range(10)]
    assert (track.age, track.hits, track.confidence) == (9, 10, 0.59)
    assert track.velocity == pytest.approx((5, 0), abs=0.1)


def test_low_confidence_detection_recovers_existing_track():
    tracker = Tracker(min_hits=1)
    first = tracker.update([make_det([100, 100, 200, 200], conf=0.9)])
    assert len(first) == 1

    # Next frame the object is half-occluded: only a low-confidence detection.
    recovered = tracker.update([make_det([105, 102, 205, 202], conf=0.3)])
    assert len(recovered) == 1
    assert recovered[0].id == first[0].id
    assert recovered[0].time_since_update == 0  # stage 2 matched it


def test_low_confidence_detection_never_spawns_a_track():
    tracker = Tracker(min_hits=1, track_high_thresh=0.35)
    out = tracker.update([make_det([100, 100, 200, 200], conf=0.3)])
    assert out == []
    assert tracker.followed == []


def test_detection_below_low_threshold_is_ignored():
    tracker = Tracker(min_hits=1)
    tracker.update([make_det([100, 100, 200, 200], conf=0.9)])

    # conf < track_low_thresh (0.1) belongs to neither pool: the track coasts.
    out = tracker.update([make_det([100, 100, 200, 200], conf=0.05)])
    assert len(out) == 1
    assert out[0].time_since_update == 1  # coasting, not updated
    assert len(tracker.followed) == 1  # the track itself survives


def test_confirmed_track_survives_a_single_missed_frame():
    tracker = Tracker(min_hits=1)  # output_coast defaults to 1
    first = tracker.update([make_det([100, 100, 200, 200], conf=0.9)])

    # One dropped detection frame: track is emitted at its predicted position.
    coasted = tracker.update([])
    assert len(coasted) == 1
    assert coasted[0].id == first[0].id
    assert coasted[0].time_since_update == 1

    # Reappears and re-attaches to the same ID.
    back = tracker.update([make_det([102, 101, 202, 201], conf=0.9)])
    assert len(back) == 1
    assert back[0].id == first[0].id
    assert back[0].time_since_update == 0


def test_a_vehicle_is_trusted_from_its_third_detection():
    """From the first frame of the video on: one false box there must not count either."""
    tracker = Tracker(min_hits=3)
    frames = [make_det([100 + 5 * i, 100, 200 + 5 * i, 200]) for i in range(4)]
    assert [len(tracker.update([box])) for box in frames] == [0, 0, 1, 1]

    # Once trusted it stays trusted, also right after a missed detection.
    assert len(tracker.update([])) == 1
    (track,) = tracker.update([make_det([125, 100, 225, 200])])
    assert track.time_since_update == 0


def test_between_detections_a_vehicle_moves_on_at_its_last_speed():
    tracker = Tracker(min_hits=1)
    tracker.update([make_det([100, 100, 200, 200])])
    (track,) = tracker.update([make_det([110, 100, 210, 200])])
    before = track.get_center()[0]
    for _ in range(2):
        (track,) = tracker.predict_only()
        assert track.get_center()[0] > before
        before = track.get_center()[0]


@pytest.mark.parametrize("skipped", [0, 1, 2])
def test_one_missed_detection_is_bridged_and_two_are_not(skipped):
    """However many frames lie between two detections."""
    tracker = Tracker(min_hits=1, output_coast=1)

    def detect(boxes):
        shown = [len(tracker.predict_only()) for _ in range(skipped)]
        return [*shown, len(tracker.update(boxes))]

    box = make_det([100, 100, 200, 200])
    assert detect([box])[-1] == 1
    assert detect([]) == [1] * skipped + [1]
    assert detect([]) == [1] * skipped + [0]
    assert detect([box])[-1] == 1  # not forgotten, only not shown
    assert tracker.followed[0].id == 1


@pytest.mark.parametrize("skipped", [0, 1, 2])
def test_a_fast_vehicle_is_followed_from_its_first_detection(skipped):
    """It moves 0.4 of its own length per frame, so up to 1.2 between two detections."""
    tracker, ids = Tracker(min_hits=1), set()
    for i in range(8):
        for _ in range(skipped if i else 0):
            tracker.predict_only()
        x = 32 * i * (skipped + 1)
        ids |= {t.id for t in tracker.update([make_det([x, 100, x + 80, 160], "car")])}
    assert ids == {1}


def _drive(tracker, labels, step=5.0, width=80, conf=0.8):
    """One vehicle moving right by ``step`` px a frame, labeled as YOLO would each frame."""
    out = []
    for i, label in enumerate(labels):
        x = 100 + step * i
        out.append(tracker.update([make_det([x, 100, x + width, 160], label, conf)]))
    return out


def test_yolo_changing_its_mind_does_not_start_a_new_track():
    labels = ["car"] * 10 + ["truck"] * 4 + ["bus"] * 2 + ["car"] * 5
    frames = _drive(Tracker(min_hits=3), labels)
    assert {t.id for tracks in frames for t in tracks} == {1}
    # The label is what YOLO said most of the time, not what it said last.
    assert {t.class_label for tracks in frames for t in tracks} == {"car"}


def test_two_boxes_on_one_vehicle_make_one_track():
    tracker = Tracker(min_hits=1)
    for i in range(5):
        x = 100 + 5 * i
        tracks = tracker.update(
            [
                make_det([x, 100, x + 80, 160], "truck", 0.55),
                make_det([x + 2, 101, x + 81, 161], "car", 0.80),
            ]
        )
    assert [(t.id, t.class_label) for t in tracks] == [(1, "car")]


def test_person_in_front_of_a_car_stays_a_separate_track():
    tracker = Tracker(min_hits=1)
    boxes = [make_det([100, 100, 180, 200], "car"), make_det([104, 100, 184, 200], "person")]
    assert sorted(t.class_label for t in tracker.update(boxes)) == ["car", "person"]


def test_fast_vehicle_keeps_its_id_from_the_first_frame():
    """It moves 0.8 of its own length per frame: too far for the boxes to overlap by 0.3."""
    frames = _drive(Tracker(min_hits=1), ["car"] * 8, step=64, width=80)
    assert {t.id for tracks in frames for t in tracks} == {1}


def test_each_tracker_numbers_its_own_vehicles():
    first, second = Tracker(min_hits=1), Tracker(min_hits=1)
    box = [make_det([100, 100, 200, 200])]
    assert first.update(box)[0].id == second.update(box)[0].id == 1


def test_a_vehicle_sliding_behind_something_keeps_its_size():
    """Its visible part shrinks by 8 px a frame. Hidden, it must not go on shrinking to nothing."""
    tracker = Tracker(min_hits=1)
    for _ in range(6):
        tracker.update([make_det([100, 100, 200, 160], "car")])
    for i in range(6):
        tracker.update([make_det([100, 100, 200 - 8 * i, 160], "car")])
    for _ in range(10):
        tracker.update([])
    (hidden,) = tracker.followed
    x1, _, x2, _ = hidden.motion.bbox
    assert x2 - x1 > 40


def test_one_sure_mistake_does_not_change_the_label():
    tracker = Tracker(min_hits=1)
    for label, conf in [("car", 0.6)] * 5 + [("truck", 0.9)]:
        (track,) = tracker.update([make_det([100, 100, 200, 160], label, conf)])
    assert track.class_label == "car"


@pytest.mark.parametrize(("class_aware", "ids"), [(True, [1, 2]), (False, [1])])
@pytest.mark.parametrize("other", ["car", "dog"])
def test_a_person_takes_over_another_things_id_only_if_that_is_allowed(class_aware, ids, other):
    tracker = Tracker(min_hits=1, class_aware=class_aware)
    tracker.update([make_det([100, 100, 200, 160], other)])
    tracks = tracker.update([make_det([100, 100, 200, 160], "person")])
    assert [t.id for t in tracks] == ids


def test_a_surer_person_box_does_not_remove_the_car_behind_it():
    person = make_det([104, 100, 184, 200], "person", 0.9)
    car = make_det([100, 100, 180, 200], "car", 0.6)
    tracks = Tracker(min_hits=1).update([person, car])
    assert sorted(t.class_label for t in tracks) == ["car", "person"]


def test_a_box_that_hardly_overlaps_is_another_vehicle():
    tracker = Tracker(min_hits=1, iou_threshold=0.3)
    for _ in range(3):
        tracker.update([make_det([0, 0, 100, 60], "car")])
    tracks = tracker.update([make_det([80, 0, 180, 60], "car")])  # they share a ninth
    assert [t.id for t in tracks] == [1, 2]


def test_two_boxes_never_share_a_track():
    """In dense traffic a box can overlap its neighbor's track more than its own."""
    tracker = Tracker(min_hits=1)
    for _ in range(3):
        tracker.update([make_det([0, 0, 100, 60], "car"), make_det([95, 0, 195, 60], "car")])
    tracks = tracker.update([make_det([0, 0, 100, 60], "car"), make_det([45, 0, 145, 60], "car")])
    assert [(t.id, t.time_since_update) for t in tracks] == [(1, 0), (2, 0)]


def rider(x, seen="both", bike="bicycle"):
    """YOLO's boxes for somebody on a bike: the person, the bike, or both."""
    person = make_det([x + 10, 80, x + 40, 150], "person", 0.6)
    two_wheeler = make_det([x, 110, x + 50, 170], bike, 0.5)
    return {"both": [person, two_wheeler], "person": [person], "bike": [two_wheeler]}[seen]


def test_a_rider_and_the_bike_are_one():
    tracker = Tracker()
    for i in range(10):
        tracks = tracker.update(rider(100 + 5 * i))
    assert [(t.id, t.class_label) for t in tracks] == [(1, "bicycle")]
    assert tracks[0].bbox == pytest.approx([145, 80, 195, 170], abs=3)  # around both


def test_a_rider_keeps_one_number_whatever_yolo_sees():
    """From far away it often sees only the person, and later on it misses one or the other."""
    tracker = Tracker()
    for i, seen in enumerate(["person"] * 8 + ["both", "person", "bike", "both", "person"] * 3):
        tracks = tracker.update(rider(100 + 5 * i, seen, "motorcycle"))
    assert [(t.id, t.class_label) for t in tracks] == [(1, "motorcycle")]


def test_a_riders_foot_may_be_a_little_below_the_wheels():
    bike, person = make_det([100, 110, 150, 170], "bicycle"), make_det([110, 80, 140, 175])
    (track,) = Tracker(min_hits=1).update([bike, person])
    assert track.class_label == "bicycle"


def test_one_bike_box_does_not_put_somebody_on_a_bike():
    tracker = Tracker()
    for i in range(10):
        person, bike = rider(100 + 5 * i)
        tracks = tracker.update([bike if i == 8 else person])
    assert [(t.id, t.class_label) for t in tracks] == [(1, "person")]


def test_one_mistake_does_not_change_the_kind_of_bike():
    tracker = Tracker()
    for i in range(10):
        tracks = tracker.update(rider(100 + 5 * i, bike="motorcycle" if i == 9 else "bicycle"))
    assert [(t.id, t.class_label) for t in tracks] == [(1, "bicycle")]


def test_a_sure_person_on_an_unsure_bike_is_still_followed():
    person, bike = rider(100)
    bike.confidence = 0.2  # too weak to start a track on its own
    assert len(Tracker(min_hits=1).update([person, bike])) == 1


@pytest.mark.parametrize(
    "person",
    [
        [110, 100, 140, 190],  # stands in front of it: feet lower than the wheels
        [165, 80, 195, 150],  # next to it, on one side
        [55, 80, 85, 150],  # and on the other
        [110, 20, 140, 100],  # behind it, further away
        [110, 120, 140, 165],  # a child behind it, lower than the handlebars
    ],
)
def test_somebody_near_a_parked_bike_is_not_its_rider(person):
    parked = make_det([100, 110, 150, 170], "bicycle", 0.8)
    tracks = Tracker(min_hits=1).update([parked, make_det(person, "person", 0.8)])
    assert sorted(t.class_label for t in tracks) == ["bicycle", "person"]


def test_walking_past_a_parked_bike_changes_nothing():
    tracker, parked = Tracker(), make_det([300, 110, 350, 170], "bicycle", 0.8)
    for x in range(0, 600, 10):
        tracks = tracker.update([parked, make_det([x, 100, x + 30, 190], "person", 0.8)])
    bike, person = sorted(tracks, key=lambda t: t.id)
    assert (bike.class_label, person.class_label) == ("bicycle", "person")
    assert bike.bbox == pytest.approx([300, 110, 350, 170], abs=1)


def test_only_a_person_can_be_a_rider():
    bike, car = [100, 110, 150, 170], [60, 60, 190, 172]
    tracks = Tracker(min_hits=1).update([make_det(bike, "bicycle"), make_det(car, "car")])
    assert {t.class_label: t.bbox for t in tracks} == {"bicycle": bike, "car": car}


def test_a_cyclist_keeps_one_number_while_yolo_overlooks_the_bike():
    """Seen from the side, the person covers less than a third of the box around both."""
    tracker, seen = Tracker(), set()
    for i in range(60):
        x = 100 + 7 * i
        boxes = [make_det([x + 28, 80, x + 56, 130], "person")]
        if i % 10 < 6:
            boxes.append(make_det([x, 115, x + 75, 165], "bicycle"))
        seen |= {(t.id, t.class_label) for t in tracker.update(boxes)}
    assert seen == {(1, "bicycle")}


def test_a_cyclist_keeps_one_number_while_yolo_overlooks_the_rider():
    tracker, seen = Tracker(), set()
    for i in range(60):
        x = 100 + 7 * i
        boxes = [make_det([x, 115, x + 45, 165], "bicycle")]
        if i % 10 < 6:
            boxes.append(make_det([x + 8, 20, x + 36, 130], "person"))
        seen |= {(t.id, t.class_label) for t in tracker.update(boxes)}
    assert seen == {(1, "bicycle")}


def test_somebody_who_walks_past_a_cyclist_is_not_a_part_of_them():
    """The cyclist is hidden for a moment, and the other person is next to where they were."""
    tracker = Tracker()
    for i in range(10):
        tracker.update(rider(100 + 5 * i))
    walker = make_det([190, 60, 215, 150], "person")
    for _ in range(3):
        tracks = tracker.update([walker])
    assert [(t.id, t.class_label) for t in tracks] == [(2, "person")]


@pytest.mark.parametrize("step", [2, 4])
def test_somebody_who_walks_behind_parked_bikes_is_not_a_rider(step):
    tracker, seen = Tracker(), {}
    bikes = [make_det([300 + 34 * i, 110, 330 + 34 * i, 170], "bicycle", 0.8) for i in range(5)]
    for x in range(0, 600, step):
        for t in tracker.update([*bikes, make_det([x, 50, x + 40, 165], "person", 0.8)]):
            seen.setdefault(t.id, set()).add(t.class_label)
    assert sorted(map(sorted, seen.values())) == [["bicycle"]] * 5 + [["person"]]


def test_a_cyclist_at_a_red_light_is_still_one():
    tracker = Tracker()
    for i in range(100):
        tracks = tracker.update(rider(100 + 5 * min(i, 20)))
    assert [(t.id, t.class_label) for t in tracks] == [(1, "bicycle")]
