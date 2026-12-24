# FlowCount

Counts traffic in a video, from a webcam or from an IP camera. It finds vehicles with YOLO11, follows each one, and counts it when it crosses a line. It can also report wrong-way drivers, time how long vehicles stay in an area, and show where they spend their time.

![A highway with cars in white boxes. Two yellow lines count them as they cross.](assets/i580.webp)

This is Interstate 580 in Richmond, California, filmed by a Caltrans traffic camera. A vehicle turns yellow when it is counted. The pickup on the left is parked on the shoulder, and after 20 seconds its zone turns red.

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/Wavy-Hec/ObjectDetection.git
cd ObjectDetection
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
```

If you use Linux and have no NVIDIA card, install the small version of PyTorch now. Otherwise the next step downloads about 3 GB, because PyTorch brings everything for NVIDIA cards with it:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then install FlowCount:

```bash
pip install -e ".[yolo,web]"
```

In a new terminal, run the `activate` line again before you use FlowCount.

## Try it

The clip above comes with FlowCount. Its name is `sample`:

```bash
flowcount --input sample
```

The video plays in a window while it is counted. At the end you get the totals:

```text
shoulder                  1 visit, longest 45 s

eastbound                in    out
  car                    33      0
  truck                   2      0
  total                  35      0
  wrong way               0

westbound                in    out
  car                    32      0
  truck                   1      0
  total                  33      0
  wrong way               0

675 frames in 30 s, 22.6 a second
```

In the window, `q` quits, `p` pauses and `s` saves the picture. The first run downloads the YOLO11n model (5 MB).

To see the same clip in the browser, run this and open <http://localhost:8000>. It works without YOLO, because the vehicles in this clip were found beforehand:

```bash
flowcount-web
```

## Examples

### Count your own video

```bash
flowcount --input traffic.mp4
```

This counts what crosses the middle of the picture. Downwards is "in", upwards is "out".

### Choose where to count

A line goes from one point to another: `x1,y1,x2,y2`, in percent of the picture or in pixels from its top left corner. You can add several, for example one for each side of the road:

```bash
flowcount --input traffic.mp4 --count-line 0,60%,45%,60% --count-line 55%,60%,100%,60%
```

The arrows next to the counts show which way is "in". To swap in and out, swap the two points of the line.

Drawing lines with the mouse is easier. Open the video in the [dashboard](#the-dashboard), draw them there and save. They are kept in `traffic.layout.yaml`, and both commands use them for `traffic.mp4` from then on.

### Count both directions of a highway

[This clip](https://commons.wikimedia.org/wiki/File:Gevelsberg_-_A1_(Br%C3%BCcke_Eichholzstra%C3%9Fe)_(0)_02_ies.ogv) shows the A1 near Gevelsberg in Germany. Save it as `a1.ogv`. The two lines are in [examples/a1.yaml](examples/a1.yaml).

```bash
flowcount --input a1.ogv --layout examples/a1.yaml --model yolo11s.pt
```

![The A1 from a bridge. A truck and a car have just been counted, with 37 oncoming and 19 leaving so far.](assets/a1.jpg)

```text
oncoming                 in    out
  car                    38      0
  truck                   3      0
  total                  41      0
  wrong way               0

leaving                  in    out
  bus                     1      0
  car                    16      0
  truck                   5      0
  total                  22      0
  wrong way               0

697 frames in 70 s, 9.9 a second
```

### Time how long vehicles stay

A zone is an area with three or more corners. In [this clip](https://commons.wikimedia.org/wiki/File:Oberhausen_-_A42_(Fu%C3%9Fg%C3%A4ngerbr%C3%BCcken_OLGA-Park-NeueMitte)_(0)_01_ies.ogv) of the A42 in Oberhausen, drivers are waiting on the shoulder. The zone in [examples/a42.yaml](examples/a42.yaml) reports everybody who stands there for 10 seconds.

```bash
flowcount --input a42.ogv --layout examples/a42.yaml --model yolo11s.pt
```

![Nine vehicles stand on the shoulder, in a zone that has turned red.](assets/a42.jpg)

```text
shoulder                 10 visits, longest 15 s

to Duisburg              in    out
  car                    18      0
  motorcycle              1      0
  truck                   1      0
  total                  20      0
  wrong way               0

to Dortmund              in    out
  car                    15      0
  truck                   1      0
  total                  16      0
  wrong way               0

378 frames in 39 s, 9.6 a second
```

On the command line, a zone is a list of corners:

```bash
flowcount --input loading-bay.mp4 --zone 10%,50%,40%,50%,40%,95%,10%,95% --dwell 60
```

### Report wrong-way drivers

```bash
flowcount --input ramp.mp4 --count-line 0,60%,100%,60% --expect-direction in \
    --record-alerts runs/alerts
```

Whoever crosses the line the other way turns red and gets a `wrong_way` event in the exports. `--record-alerts` saves a clip of it, from two seconds before to three seconds after. It does the same for vehicles that stay in a zone for too long.

`--expect-direction` goes for every `--count-line`. If your lines have different directions, set each one in the dashboard.

### Check the count by eye

```bash
flowcount --input sample --strip runs/strip.jpg
```

![Rows of vehicles seen from above, with a yellow tick over nearly every one.](assets/strip.jpg)

Time runs from left to right, and everything that drove over a line is in the picture. Each yellow tick is a vehicle that was counted. A vehicle without a tick was missed, and a tick without a vehicle is a mistake.

Here, one is missing. The dark car with orange lights in the third row, at about 22 seconds, has no tick. With `--model yolo11s.pt` it is counted as well. The vehicle at the very start of that row has no tick either, but it was already on the line when the clip began, so it isn't counted.

### Save the numbers

```bash
flowcount --input sample --no-display --export-csv runs/i580.csv --export-db runs/i580.db
```

`runs/i580_events.csv` has a row for everything that happened:

```text
timestamp,frame_index,kind,track_id,class_label,where,direction,dwell_s
0.133,3,zone_enter,13,car,shoulder,,
0.601,10,line_cross,6,car,eastbound,in,
2.269,35,line_cross,1,car,eastbound,in,
2.669,41,line_cross,3,car,westbound,in,
2.736,42,line_cross,17,car,eastbound,in,
...
20.153,303,dwell,13,truck,shoulder,,20.02
```

`kind` is `line_cross`, `wrong_way`, `zone_enter`, `zone_exit`, or `dwell` for a vehicle that stays too long. Vehicle 13 is the parked pickup. Its type changes because YOLO took it for a car at first.

`runs/i580.csv` has the position and speed of every vehicle in every frame. `predicted` is 1 if YOLO didn't see the vehicle in that frame, so the position is a guess. Times are in seconds from the start of the video. For a camera they are seconds since 1970. The next run with the same name replaces both files. A database keeps every run.

With pandas (`pip install pandas`), this gives the crossings in every 10 seconds:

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

### Count many videos

```bash
for video in videos/*; do
    flowcount --input "$video" --no-display --export-db runs/all.db
done
```

All results go into one database, where each video is a run of its own. If you have drawn lines for a video, they are used. Open the database with `sqlite3 runs/all.db`, or with `python -m sqlite3 runs/all.db` if you have Python 3.12 or newer. This query gives the totals:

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

### Count with a camera

```bash
flowcount --input 0 --live
flowcount --input rtsp://user:password@192.168.1.20/stream --live \
    --no-display --export-db runs/camera.db
```

`0` is the first webcam. `--live` always works on the newest frame, so the picture doesn't fall behind, and runs YOLO as often as your computer can manage. If the camera drops out, FlowCount waits until it is back.

The database also gets the position of every vehicle in every frame. On a highway like the one above that is about 2 GB a day.

You can read it while it is being written. This gives the vehicles per hour:

```sql
SELECT strftime('%Y-%m-%d %H:00', timestamp, 'unixepoch', 'localtime') AS hour,
       count(*) AS vehicles
FROM events
WHERE kind = 'line_cross'
GROUP BY hour;
```

### See where vehicles spend their time

```bash
flowcount --input sample --heatmap runs/heatmap.jpg
```

![The highway in gray with glowing lanes. The parked pickup is the brightest spot.](assets/heatmap.jpg)

### Save the video with everything drawn on it

```bash
flowcount --input sample --output runs/i580.mp4
```

### Count something else

By default FlowCount looks for cars, trucks, buses, motorcycles, bicycles and people. You can ask for any of the [80 things YOLO11 knows](https://docs.ultralytics.com/datasets/detect/coco/#dataset-yaml), or for something else:

```bash
flowcount --input park.mp4 --classes person dog
flowcount --input warehouse.mp4 --classes forklift
```

YOLO11 doesn't know forklifts, so the second command switches to YOLO-World. That model needs another 500 MB, and a GPU to be fast.

You can also use a model you trained yourself. FlowCount then counts everything it knows, unless you add `--classes` or `--preset`:

```bash
flowcount --input traffic.mp4 --model my_model.pt
```

If your model knows types that look alike, such as car and van, add them to `lookalikes` in `config.yaml`. Otherwise a vehicle that is a car in one frame and a van in the next is counted twice.

### Make it more accurate, or faster

| | Add | Frames per second |
|---|---|---|
| The default | | 25 |
| Misses fewer vehicles | `--model yolo11s.pt` | 14 |
| Misses even fewer | `--model yolo11m.pt` | 6 |
| Finds smaller ones | `--imgsz 960` | 15 |
| Faster, but misses more fast vehicles | `--detect-every 2` | 49 |

This was measured on 4 CPU cores without a GPU. There are more [measurements](docs/benchmarks.md). It also helps to put the line where vehicles are large and nothing hides them.

## How well it counts

These are the three clips above, counted by eye and by FlowCount:

| Clip | Direction | By eye | YOLO11n | YOLO11s |
|---|---|---|---|---|
| I-580, 45 seconds | eastbound | 35 | 35 | 35 |
| | westbound | 34 | 33 | 34 |
| A1, 28 seconds | oncoming | 41 | 39 | 41 |
| | leaving | 21 | 20 | 22 |
| A42, 15 seconds | to Duisburg | 20 | 20 | 20 |
| | to Dortmund | 16 | 16 | 16 |

YOLO11n missed 4 of the 167 vehicles. YOLO11s made three mistakes, all on the A1: it saw a truck with a trailer as two trucks, took the load of another truck for a car, and missed the car behind that load. The last two cancel each other out in the table.

These clips were filmed in daylight, from above, by a camera that stands still. Expect more mistakes at night, in the rain, or where vehicles hide each other. Save a `--strip` to see how well it works on your road.

## The dashboard

```bash
flowcount-web --input traffic.mp4
flowcount-web --input 0 --live
```

![The dashboard, with the video on the left and the counts on green and red road signs on the right.](assets/dashboard.webp)

With "Edit lines and zones" you can draw on the picture. Drag the round handles, name each line and zone, and choose which way traffic is allowed to go. When you save, a video is counted again from the beginning. A camera goes on counting, and lines you didn't move keep their count.

Lines and zones are saved in a small file that you can also write by hand. For `traffic.mp4` it is `traffic.layout.yaml`, in the folder you start the command from. Videos with the same file name share it, even if they are in different folders:

```yaml
frame: [1280, 720]      # the size of the picture the points are on
lines:
  - name: northbound
    points: [[640, 400], [1200, 400]]
    expect: in          # report anything going the other way
zones:
  - name: bus stop
    points: [[90, 215], [430, 215], [430, 505], [90, 505]]
    dwell: 60           # report whatever stays this many seconds
```

Only your own computer can open the page. With `--host 0.0.0.0` others in your network can open it too, at `http://<address of your computer>:8000`. With `--read-only` nobody can change your lines there. There is no password, so don't put it on the internet like this.

Other programs can get the numbers from `/api/stats`:

```bash
curl http://localhost:8000/api/stats
```

### In Docker

```bash
docker build -t flowcount .
docker run --rm -p 127.0.0.1:7860:7860 flowcount
```

This shows the sample clip at <http://localhost:7860>.

To count your own camera, build it with YOLO. The image then takes 10 GB.

```bash
docker build --build-arg EXTRAS=web,yolo -t flowcount .
docker run --rm -p 127.0.0.1:7860:7860 -v "$PWD:/data" flowcount \
    --input rtsp://192.168.1.20/stream --live --layout /data/camera.yaml
```

Lines you draw are saved in the current folder, as `camera.yaml`. To let others in your network open the page, leave out `127.0.0.1:` and add `--read-only`.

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

You can use your own detector. Anything with a `detect` method will do:

```python
from flowcount import Detection


class MyDetector:
    def detect(self, frame):
        # Find things in the frame here. A box is x1, y1, x2, y2 in pixels.
        return [Detection([100, 200, 180, 260], "car", confidence=0.9)]
```

Give `MyDetector()` to the `Pipeline` instead of `detector`.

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

## How it works

YOLO11 finds the vehicles in each frame. The tracker was written for this project and follows the ideas of SORT. It predicts where each vehicle should be by now, and matches the new boxes with those predictions. It does this in two rounds, like ByteTrack: first with the boxes YOLO is sure of, then with the rest. That way a car keeps its number when something hides it for a moment. A vehicle is counted when its middle has clearly left the line behind, so a bus that waits on the line counts once.

The command line and the dashboard run the same [pipeline](flowcount/pipeline.py). Tracking and counting take one or two milliseconds per frame, so the speed you get mostly depends on YOLO.

[docs/DESIGN.md](docs/DESIGN.md) explains this in more detail, and lists every number and rule that is built in.

## All options

`flowcount --help` and `flowcount-web --help` explain each one. Defaults come from the `config.yaml` in the folder you start the command from, and an option wins over the file. This repository has [one with all settings](config.yaml).

| Option | What it does |
|---|---|
| `--input`, `-i` | A video file, `0` for a webcam, an `rtsp://` address, or `sample` |
| **What to count** | |
| `--count-line X1,Y1,X2,Y2` | Counts what crosses this line. Can be repeated |
| `--expect-direction in` or `out` | Reports anything that crosses a `--count-line` the other way |
| `--zone X1,Y1,X2,Y2,...` | Watches an area. Can be repeated |
| `--dwell SECONDS` | Reports anything that stays in a `--zone` this long |
| `--layout FILE` | Lines and zones from a file |
| **What to save** | |
| `--output FILE` | The video with everything drawn on it |
| `--export-csv FILE` | Every vehicle and event, as CSV |
| `--export-db FILE` | The same, in a SQLite database |
| `--heatmap FILE` | Where vehicles spend their time |
| `--strip FILE` | Everything that crossed the lines, to check the count by eye |
| `--record-events DIR` | Clips of everything that happens. Events close together share one |
| `--record-alerts DIR` | Clips of wrong-way drivers and long stays only |
| **What to look for** | |
| `--model`, `--imgsz`, `--device` | The YOLO model, its picture size, and `cpu` or `cuda` |
| `--confidence` | Ignores boxes YOLO is less sure of, from 0 to 1 |
| `--classes`, `--preset` | What to look for: a list, or a ready-made set (`traffic`, `office`, `tools`, `lab`, `general`, or `none` for everything the model knows) |
| `--segmentation` | Colors in the exact shape of each vehicle |
| **Speed** | |
| `--live` | For cameras: works on the newest frame |
| `--detect-every N` | Runs YOLO on every Nth frame only |
| **Tracking** | |
| `--max-age`, `--min-hits`, `--iou-threshold` | See [the list of settings](docs/DESIGN.md#settings) |
| **Picture** | |
| `--no-display`, `--trails`, `--show-speed` | No window, the path of each vehicle, its speed in pixels per frame |
| **Dashboard only** | |
| `--host`, `--port`, `--read-only` | Who can open the page, where, and whether they can change the lines |
| **Other** | |
| `--config FILE`, `--log-level` | Another settings file, and how much to report |

The dashboard also takes `--input`, `--layout`, `--config`, the two exports, and everything under what to look for (except `--segmentation`), speed and tracking.

## If something looks wrong

| What you see | What to do |
|---|---|
| The count is too low | Save a `--strip` to see what was missed. Then try a larger model, or a line where vehicles look larger |
| A parked vehicle is counted again and again | Don't draw the line through parked vehicles. Their boxes jump when something drives past in front |
| One vehicle is counted twice | Move the line to where the vehicle has only one box. A truck and its trailer can look like two vehicles for a moment |
| Nothing is counted | The middle of each box has to cross the line. Look for the yellow line in the picture |
| Very fast vehicles are missed | Don't use `--detect-every`, and film along the road rather than from the side |
| It is slow | Check that it says `on cuda` when it starts. If not, [install PyTorch for your GPU](https://pytorch.org/get-started/locally/) |
| `libGL.so.1: cannot open shared object file` | `sudo apt install libgl1 libglib2.0-0` |
| There is no window | That is normal over SSH. Use `--output`, or the dashboard |

## Development

```bash
pip install -e ".[web,dev]"
pytest
ruff check . && ruff format --check .
mypy flowcount
```

The tests take about half a minute and don't need YOLO. `python scripts/bench.py` measures how long each part takes.

Next I'd like to add real speeds in km/h using camera calibration, and to fine-tune YOLO11 on a traffic dataset.

## Credits and license

FlowCount is under the [MIT license](LICENSE). Some parts come from others:

- The I-580 clip is from the [SLICE dataset](https://www.nes.uni-due.de/wp-content/data/slice/) by Peter Roch, Lukas Laaser, Bijan Shahbaz Nejad, Marcus Handte and Pedro José Marrón, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [what was changed](flowcount/sample/README.md).
- The pictures of the A1 and the A42 are from videos by Frank Vincentz, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See [how they were made](assets/README.md).
- The lettering is [Overpass](https://github.com/RedHatOfficial/Overpass), under the [SIL Open Font License](flowcount/fonts/OFL.txt).
- The tracker builds on the ideas of [SORT](https://arxiv.org/abs/1602.00763) and [ByteTrack](https://arxiv.org/abs/2110.06864).
- `[yolo]` installs Ultralytics YOLO. The program and its models are under AGPL-3.0. Read [the terms](https://www.ultralytics.com/license) before you build a product or an online service on them.
