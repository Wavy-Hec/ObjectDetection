"""People on bicycles and motorcycles.

YOLO draws one box around a bike and another one around the person on it. They are one
vehicle, so they become one box with the name of the bike.
"""

from __future__ import annotations

from collections.abc import Callable

from .detector import Detection

# YOLO mixes these two up, so the tracker treats them as one kind.
BIKES = ("bicycle", "motorcycle")

# How far below the bike's box a rider's feet may be, as a fraction of its height. Somebody
# whose feet are lower than that is standing in front of it.
FEET_BELOW_BIKE = 0.1


class BikeWithRider(Detection):
    """One box around a bike and the person on it."""

    def __init__(self, bike: Detection, person: Detection):
        (x1, y1, x2, y2), (left, top, right, bottom) = bike.bbox, person.bbox
        around_both = [min(x1, left), min(y1, top), max(x2, right), max(y2, bottom)]
        confidence = max(bike.confidence, person.confidence)
        super().__init__(around_both, bike.class_label, confidence, bike.class_id)


def is_on(person: Detection, bike: Detection) -> bool:
    """Is this person on this bike, going by where the two boxes are?"""
    (x1, y1, x2, y2), (left, top, right, bottom) = bike.bbox, person.bbox
    feet_are_on_it = y1 <= bottom <= y2 + FEET_BELOW_BIKE * (y2 - y1)
    return x1 <= (left + right) / 2 <= x2 and top <= y1 and feet_are_on_it


def join_riders(
    detections: list[Detection], is_parked: Callable[[Detection], bool]
) -> list[Detection]:
    """Make one box of each bike and the person on it. People near a parked bike walk past it."""
    people = [d for d in detections if d.class_label == "person"]
    bikes = [d for d in detections if d.class_label in BIKES and not is_parked(d)]
    joined: list[Detection] = []
    for det in detections:
        if det in bikes:
            rider = next((person for person in people if is_on(person, det)), None)
            joined.append(BikeWithRider(det, rider) if rider else det)
        elif det.class_label != "person" or not any(is_on(det, bike) for bike in bikes):
            joined.append(det)
    return joined
