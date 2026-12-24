# More examples

The [README](../README.md#examples) has the most common ones. Most of the numbers here come from the
same clips. On Windows, write each command on one line, without the `\`.

- [Count many videos](#count-many-videos)
- [Vehicles per hour](#vehicles-per-hour)
- [How long does each car stop?](#how-long-does-each-car-stop)
- [Crossings over time, with pandas](#crossings-over-time-with-pandas)
- [Send alerts to another program](#send-alerts-to-another-program)
- [Find things that lie on the road](#find-things-that-lie-on-the-road)
- [A camera that sways in the wind](#a-camera-that-sways-in-the-wind)
- [Save video](#save-video)
- [Count something else](#count-something-else)
- [Make it faster without a GPU](#make-it-faster-without-a-gpu)
- [Use it from Python](#use-it-from-python)

## Count many videos

```bash
for video in videos/*; do
    flowcount --input "$video" --no-display --export-db runs/all.db
done
```

All results go into one database, where each video is a run of its own. If you have drawn lines
for a video, they are used. Open the database with `sqlite3 runs/all.db`, or with `python -m
sqlite3 runs/all.db` if you have Python 3.12 or newer. This query gives the totals:

```sql
SELECT source, json_extract(data, '$.line') AS line, count(*) AS vehicles
FROM events JOIN runs USING (run_id)
WHERE kind = 'line_cross'
GROUP BY run_id, line;
```

| source | line | vehicles |
|---|---|---|
| a1.ogv | leaving | 20 |
| a1.ogv | oncoming | 39 |
| a42.ogv | to Dortmund | 16 |
| a42.ogv | to Duisburg | 20 |
| i580.mp4 | eastbound | 35 |
| i580.mp4 | westbound | 33 |

## Vehicles per hour

You can read the database while a camera is still writing to it:

```sql
SELECT strftime('%Y-%m-%d %H:00', timestamp, 'unixepoch', 'localtime') AS hour,
       count(*) AS vehicles
FROM events
WHERE kind = 'line_cross'
GROUP BY hour;
```

It also gets the position of every vehicle in every frame. On a highway that is about 2 GB a day.

## How long does each car stop?

This is the west entrance of Joshua Tree National Park. The zone covers the place in front of the window:

```bash
flowcount --input https://www.nps.gov/nps-audiovideo/audiovideo/517946df-fcb5-457c-a706-344564cd04771080p.mp4 \
    --zone 34%,45%,60%,45%,70%,70%,36%,70% --export-csv runs/entrance.csv
```

![A blue car stands at the window of a small building, in a blue zone that says 12 seconds. Four more cars wait behind it.](../assets/booth.jpg)

`runs/entrance_events.csv` has a row for every car that leaves the zone:

```python
import pandas as pd

events = pd.read_csv("runs/entrance_events.csv")
stops = events[(events.kind == "zone_exit") & (events.dwell_s > 5)].sort_values("timestamp")
print(stops[["timestamp", "class_label", "dwell_s"]].to_string(index=False))
```

```text
 timestamp class_label  dwell_s
    18.418         car    16.55
    33.700         car    14.35
    50.450         car    15.38
    59.927         car     9.01
```

Each car stands still for a second or two less, because the zone also covers a bit of the way in and
out. Cars that pass in the other lane touch the zone for a fraction of a second, so the code leaves out
everything below 5 seconds.

## Crossings over time, with pandas

Install it with `pip install pandas`. This counts the crossings in every 10 seconds of the sample
clip:

```bash
flowcount --input sample --no-display --export-csv runs/i580.csv
```

```python
import pandas as pd

events = pd.read_csv("runs/i580_events.csv")
crossings = events[events.kind == "line_cross"]
print(pd.crosstab(crossings.timestamp // 10 * 10, crossings["where"]))
```

```text
where      eastbound  westbound
timestamp
0.0                5          8
10.0              10          7
20.0              16         11
30.0               1          4
40.0               3          3
```

## Send alerts to another program

```bash
flowcount --input sample --alert-webhook https://example.com/alerts
```

The address gets a POST request with JSON for every alert, and another one when it is over. This
is the one for the pickup on the shoulder:

```json
{
  "text": "truck 13 has stood still in shoulder for 20 s",
  "kind": "stalled",
  "where": "shoulder",
  "source": "i580.mp4",
  "timestamp": 20.153,
  "frame_index": 303,
  "track_id": 13,
  "class_label": "truck",
  "dwell_s": 20.02
}
```

`kind` is `wrong_way`, `dwell`, `stalled`, `intrusion`, `congestion` or `debris`, and the end of an
alert has `_clear` after it. For a camera, `timestamp` is in seconds since 1970. If the address
needs a password, write it as `https://name:password@example.com/alerts`. FlowCount writes only the
name of the server to its log, so passwords and tokens stay out of it.

## Find things that lie on the road

```bash
flowcount --input rtsp://192.168.1.20/stream --live --no-display \
    --zone 10%,40%,90%,40%,90%,100%,10%,100% --debris
```

`--debris` reports a box, a tire or a lost load after it has been lying in the zone for 30 seconds,
and again when it is gone. YOLO doesn't have to know the thing, because this compares what the road
looks like with what it looked like a minute before.

- Draw the zone around the road only. Trees and clouds look different all the time.
- Nothing is reported in the first minute, because FlowCount first has to learn what the road looks
  like. What lies there in the first 30 seconds belongs to the road.
- It misses small things and gray things. In a video 1920 pixels wide, they should be at least 15
  pixels wide and high.
- With a shorter time, such as `--debris 10`, there are more false alerts. A dark shadow that falls
  on the road and stays can cause one, too.

There were only a few recordings to [test it](benchmarks.md#things-on-the-road) with.

## A camera that sways in the wind

```bash
flowcount --input rtsp://192.168.1.20/stream --live --stabilize --no-display \
    --export-db runs/camera.db
```

`--stabilize` keeps the picture still, so that lines and zones stay on the road. That also helps
after somebody has knocked the camera. Every frame is moved to match the first one of this run. So
draw your lines again if the camera was moved while FlowCount wasn't running.

## Save video

```bash
flowcount --input sample --output runs/i580.mp4
```

This is the whole video with everything drawn on it. To save only the moments when something
happens, use `--record-events`. `--record-alerts` does that for alerts only:

```bash
flowcount --input 0 --live --count-line 0,60%,100%,60% --expect-direction in \
    --record-alerts runs/alerts
```

Each clip starts two seconds before the event and ends three seconds after it. Events that are
close together share one clip.

## Count something else

By default FlowCount looks for cars, trucks, buses, motorcycles, bicycles and people. You can ask
for any of the [80 things YOLO11 knows](https://docs.ultralytics.com/datasets/detect/coco/#dataset-yaml),
or for something else:

```bash
flowcount --input park.mp4 --classes person dog
flowcount --input warehouse.mp4 --classes forklift
```

YOLO11 doesn't know forklifts, so the second command switches to YOLO-World. That model needs
another 500 MB, and a GPU to be fast.

These count a landing plane and a boat, in videos by Joel Holland from
[Dareful](https://dareful.com) (CC BY 4.0):

```bash
flowcount --input https://stream.mux.com/PF5RThQQFoCRwBAqVzsChc2gOWgBFEBhQeJWYgrwaKI.m3u8 \
    --classes airplane --count-line 15%,25%,95%,25%
flowcount --input https://stream.mux.com/5kAEdFxyTT2co7GizX3JhHD8ujFoDJQK8EQW9e202U01c.m3u8 \
    --classes boat --count-line 30%,55%,85%,55%
```

This is the `--strip` of the [bison in the README](../README.md#count-a-herd-of-bison). Each of the 14
has a tick:

![14 bison side by side, with a yellow tick over each one.](../assets/bison_strip.jpg)

You can also use a model you trained yourself. FlowCount then counts everything it knows, unless
you add `--classes`:

```bash
flowcount --input traffic.mp4 --model my_model.pt
```

If your model knows types that look alike, such as car and van, add them to `lookalikes` in
`config.yaml`. Otherwise a vehicle that is a car in one frame and a van in the next is counted
twice.

## Make it faster without a GPU

Export the model to OpenVINO, which is made for processors from Intel:

```bash
pip install openvino
yolo export model=yolo11n.pt format=openvino dynamic=True
flowcount --input traffic.mp4 --model yolo11n_openvino_model
```

On one core of an Intel Xeon, YOLO11n then needs 43 ms for an image instead of 107 ms. The counts
for the sample clip and the A1 are the same. Without `dynamic=True` the model takes only images of
one size.

## Use it from Python

This counts a video and prints each vehicle as it crosses:

```python
from flowcount import (
    AnalyticsManager,
    LineCrossingCounter,
    ObjectDetector,
    Pipeline,
    Tracker,
    create_video_source,
)

detector = ObjectDetector("yolo11n.pt", target_classes={"car", "truck", "bus"})

with create_video_source("traffic.mp4") as video:
    middle = video.height / 2
    line = LineCrossingCounter((0, middle), (video.width, middle), name="main road")
    analytics = AnalyticsManager([line])
    pipeline = Pipeline(detector, Tracker(), analytics_manager=analytics)
    while True:
        ok, frame = video.read()
        if not ok:
            break
        result = pipeline.process_frame(frame, timestamp=video.timestamp)
        for event in result.events:
            print(f"{event.timestamp:.1f} s: {event.summary()}")

analytics.finish()  # closes files, clips and zone visits
print(analytics.report())
```

You can use your own detector. Anything with a `detect` method will do. Give it to the `Pipeline`
instead of `detector`:

```python
from flowcount import Detection


class MyDetector:
    def detect(self, frame):
        # Find things in the frame here. A box is x1, y1, x2, y2 in pixels.
        return [Detection([100, 200, 180, 260], "car", confidence=0.9)]
```

To measure something new, write an analyzer. It gets every vehicle in every frame:

```python
from flowcount import Analyzer


class BusiestMoment(Analyzer):
    """Remembers when the most vehicles were in view."""

    most, when = 0, 0.0

    def update(self, ctx):
        if len(ctx.tracks) > self.most:
            self.most, self.when = len(ctx.tracks), ctx.timestamp
        return []

    def report(self):
        return f"Busiest at {self.when:.1f} s, with {self.most} vehicles in view"
```

Put `BusiestMoment()` in the list next to `line`, and the report at the end includes it.
