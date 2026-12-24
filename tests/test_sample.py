"""The clip that comes with FlowCount: real traffic, counted by eye."""

from flowcount import sample
from flowcount.analytics import AnalyticsManager
from flowcount.layout import Layout
from flowcount.pipeline import Pipeline
from flowcount.tracker import Tracker
from flowcount.video_source import create_video_source


def test_it_counts_what_a_person_counts():
    shoulder, eastbound, westbound = Layout.load(sample.LAYOUT).analyzers()
    pipeline = Pipeline(
        sample.RecordedBoxes(),
        Tracker(),
        analytics_manager=AnalyticsManager([shoulder, eastbound, westbound]),
    )
    events = []
    with create_video_source(str(sample.VIDEO)) as video:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            result = pipeline.process_frame(frame, annotate=False, timestamp=video.timestamp)
            events += result.events

    assert (eastbound.total_in, eastbound.total_out) == (35, 0)
    assert (westbound.total_in, westbound.total_out) == (34, 0)
    # One pickup is parked on the shoulder all the time, though trucks pass in front of it.
    assert (shoulder.visits, shoulder.inside) == (1, 1)
    assert [e.kind for e in events if "zone" in e.data] == ["zone_enter", "stalled"]
    assert shoulder.longest_stay > 44


def test_clip_and_boxes_belong_together():
    boxes = sample.RecordedBoxes()
    with create_video_source(str(sample.VIDEO)) as video:
        assert (video.width, video.height) == Layout.load(sample.LAYOUT).frame
        assert video.total_frames == max(boxes.frames)
    assert boxes.detect(None) == boxes.frames[1]
    boxes.rewind()
    assert boxes.detect(None) == boxes.frames[1]
