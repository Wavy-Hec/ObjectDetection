# More examples

The [README](../README.md#examples) has the most common ones. Most of the numbers here come from the
same clips. On Windows, write each command on one line, without the `\`.

- [Count both directions of a highway](#count-both-directions-of-a-highway)
- [Count many videos](#count-many-videos)
- [Traffic reports](#traffic-reports)
- [How long does each car stop?](#how-long-does-each-car-stop)
- [Crossings over time, with pandas](#crossings-over-time-with-pandas)
- [Speeds in both directions](#speeds-in-both-directions)
- [How long is the zone?](#how-long-is-the-zone)
- [Send alerts to another program](#send-alerts-to-another-program)
- [Find things that lie on the road](#find-things-that-lie-on-the-road)
- [A camera that sways in the wind](#a-camera-that-sways-in-the-wind)
- [Save video](#save-video)
- [Count something else](#count-something-else)
- [Make it faster without a GPU](#make-it-faster-without-a-gpu)
- [Use it from Python](#use-it-from-python)

## Count both directions of a highway

[This clip](https://commons.wikimedia.org/wiki/File:Gevelsberg_-_A1_(Br%C3%BCcke_Eichholzstra%C3%9Fe)_(0)_02_ies.ogv)
shows the A1 near Gevelsberg in Germany. Save it as `a1.ogv`. The lines for it are in
[examples/a1.yaml](../examples/a1.yaml).

```bash
flowcount --input a1.ogv --layout examples/a1.yaml --model yolo11s.pt
```

![The A1 from a bridge. A truck and a car have just been counted, with 37 oncoming and 19 leaving so far.](../assets/a1.jpg)

In 28 seconds, FlowCount counts 41 oncoming and 22 leaving vehicles.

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

## Traffic reports

The [README](../README.md#get-a-traffic-report) shows the page that `flowcount-report` makes. You also get the
same numbers in the terminal, even while the count is still running:

```bash
flowcount-report runs/sr57.db
```

```text
https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8
Sunday, December 27, 2026

       northbound  northbound  southbound                             northbound  southbound  minutes
               in         out          in     car  truck/bus   total        km/h        km/h     seen
10:30         656           0         832   1,452         36   1,488         115         117      8.7
10:45       1,108           1       1,399   2,467         41   2,508         117         118     15.0
11:00       1,122           1       1,341   2,419         45   2,464         115         119     15.0
11:15       1,221           0       1,353   2,524         50   2,574         115         117     15.0
11:30       1,223           0       1,506   2,691         38   2,729         115         115     15.0
total       5,330           2       6,431  11,553        210  11,763         116         117     68.7

Busiest hour: 10:45 to 11:45 with 10,275 crossings, peak hour factor 0.94
```

- `km/h` is the average of the vehicles that left the zone in these 15 minutes and got a speed. Each counts
  once. Traffic engineers call this the time mean speed.
- The two vehicles in `northbound out` didn't really drive against the traffic. The tracker had jumped from one
  car to another.
- `minutes seen` is how long there was a picture. If it is less than 15, vehicles are missing.
- The peak hour factor compares the busiest hour with four times its busiest 15 minutes. 1 means that all four
  quarters of this hour had the same traffic. [Usually](https://www.oregon.gov/odot/Planning/Documents/APMv2_Ch5.pdf) it is
  between 0.80 and 0.98.
- The times are those of your computer. For a camera far away, you can set another time zone on Linux and Mac:
  `TZ=America/Los_Angeles flowcount-report runs/sr57.db`.

If a camera runs for several days, each gets a table. `--day 2026-12-27` picks one. If several cameras or videos
are in the database, `--only` picks those with a text in their name, for example `--only "run 2"`. `--minutes 60`
gives a row for every hour.

`--csv runs/sr57.csv` saves the table for Excel. It has more columns than the page: the cars and the trucks and
buses for each line.

A video has no time of day. With `--start`, you say when it was filmed:

```bash
flowcount --input traffic.mp4 --no-display --export-db runs/traffic.db
flowcount-report runs/traffic.db --start "2026-12-24 07:00" --html runs/traffic.html
```

If there are several videos in the database, choose one with `--only` first.

For everything else, you can ask the database yourself. This gives the trucks on each line:

```sql
SELECT json_extract(data, '$.line') AS line, count(*) AS trucks
FROM events
WHERE kind = 'line_cross' AND class_label = 'truck'
GROUP BY line;
```

The table `watched` has a row for each stretch of time with a picture, with the columns `since` and `until`. So
it also shows when a camera was lost. The table `tracks` has the position of every vehicle in every frame. On a highway that is about 2 GB a day.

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

## Speeds in both directions

On the A42 in Oberhausen, traffic flows in one direction and is jammed in the other. Save
[this clip](https://commons.wikimedia.org/wiki/File:Oberhausen_-_A42_(Fu%C3%9Fg%C3%A4ngerbr%C3%BCcken_OLGA-Park-NeueMitte)_(0)_01_ies.ogv)
as `a42.ogv`. It is the one from the README, now with a zone on each side that has a known length:

```bash
flowcount --input a42.ogv --layout examples/a42_speeds.yaml --model yolo11s.pt \
    --export-csv runs/a42.csv
```

![A highway with a blue zone on each side. Oncoming traffic is at 90 km/h on average, and the traffic jam on the other side at 40 km/h.](../assets/a42_speeds.webp)

```python
import pandas as pd

events = pd.read_csv("runs/a42_events.csv")
speeds = events.dropna(subset="speed_kmh").groupby("where").speed_kmh
print(speeds.describe(percentiles=[0.5, 0.85]).round(1).to_string())
```

```text
             count  mean   std   min   50%    85%    max
where
to Dortmund   18.0  45.1   9.4  30.9  42.4   57.4   60.7
to Duisburg   20.0  88.9  15.2  55.2  92.6  105.1  107.9
```

85 of 100 vehicles don't drive faster than the speed in the column `85%`. Traffic engineers use it to
judge speed limits.

If a camera runs for hours, a [traffic report](#traffic-reports) shows the average for every 15 minutes.

## How long is the zone?

The dashes between the lanes are a good ruler, because they repeat at a fixed distance. This is the
distance from the start of one dash to the start of the next, on highways:

| Where | Distance |
|---|---|
| United States, [most states](https://mdl.mndot.gov/_flysystem/fedora/2025-03/2024-34.pdf) | 40 feet (12.2 m) |
| [California](https://dot.ca.gov/-/media/dot-media/programs/safety-programs/documents/ca-mutcd/2026/2026-camutcd-2026-3a-a11y.pdf) | 48 feet (14.6 m) |
| Idaho, Michigan, Minnesota, Wisconsin | 50 feet (15.2 m) |
| Oklahoma | 45 feet (13.7 m) |
| Kansas | 32 feet (9.8 m) |
| [Germany](https://epflicht.ulb.uni-bonn.de/download/pdf/511975), [Austria](https://www.ris.bka.gv.at/Dokumente/Bundesnormen/NOR12156334/NOR12156334.pdf) | 18 m |
| [France](https://equipementsdelaroute.cerema.fr/IMG/pdf/iisr_7epartie_vc_20250404.pdf) | 13 m |
| [United Kingdom](https://assets.publishing.service.gov.uk/media/5c4ace6ded915d38a0611abc/traffic-signs-manual-chapter-05.pdf) | 9 m |

The American distances were checked on aerial pictures of highways in 17 states. 15 of them keep to their
official distance. In Oklahoma it should be 48 feet and in Connecticut 24, but the dashes there were 45 and
40 feet apart. At exits and intersections, and on city streets, they are closer together.

- Put both ends of the zone at the start of a dash, and take at least three or four dashes. If you are off by
  one foot, that is 2.5% over a single dash of 40 feet, but only 0.6% over four.
- If you can, measure the same dashes on a map with aerial pictures, such as Google Earth. In a video, 40 feet
  look just like 48. But if you enter 40 where it is 48, a car at 100 km/h shows as 83.
- Where there are no dashes, measure the length on such a map, or
  [drive through the zone](benchmarks.md#speeds-in-kmh) at a steady speed.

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
