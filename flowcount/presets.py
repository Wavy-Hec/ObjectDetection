"""Ready-made sets of classes for ``--preset``.

Names outside COCO's 80 classes (most tools, for example) make FlowCount switch
from YOLO11 to the slower YOLO-World, which can look for anything you name.
"""

_LISTS = {
    "traffic": "car, truck, bus, motorcycle, bicycle, person",
    "office": (
        "person, tie, glasses, watch, hat, badge, lanyard, pen, pencil, marker, scissors, "
        "stapler, ruler, eraser, laptop, cell phone, keyboard, mouse, remote, tv, "
        "headphones, cable, book, notebook, cup, mug, bottle, backpack, handbag, chair, "
        "clock"
    ),
    "tools": (
        "person, screwdriver, hammer, wrench, pliers, drill, saw, tape, ruler, knife, "
        "scissors, key, cable, wire, glove, glasses, backpack"
    ),
    "lab": (
        "person, tie, glasses, glove, hat, badge, lanyard, watch, shoe, wallet, "
        "screwdriver, hammer, wrench, pliers, drill, saw, tape, ruler, key, pen, pencil, "
        "marker, scissors, stapler, eraser, notebook, book, laptop, cell phone, keyboard, "
        "mouse, remote, tv, headphones, cable, wire, bottle, cup, mug, bowl, vase, clock, "
        "backpack, handbag, umbrella, chair, car, bicycle, motorcycle, bus, truck, dog, "
        "cat, bird"
    ),
    "general": (
        "person, tie, glasses, watch, hat, glove, shoe, badge, lanyard, wallet, pen, "
        "pencil, marker, scissors, stapler, ruler, screwdriver, hammer, wrench, pliers, "
        "tape, laptop, cell phone, keyboard, mouse, remote, tv, headphones, cable, book, "
        "notebook, cup, mug, bottle, backpack, handbag, umbrella, chair, clock, vase, "
        "key, car, bicycle, motorcycle, bus, truck, dog, cat, bird"
    ),
}

PRESETS: dict[str, list[str]] = {name: text.split(", ") for name, text in _LISTS.items()}
