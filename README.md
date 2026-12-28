# FlowCount

[![CI](https://github.com/Wavy-Hec/ObjectDetection/actions/workflows/ci.yml/badge.svg)](https://github.com/Wavy-Hec/ObjectDetection/actions/workflows/ci.yml)

FlowCount counts traffic in a video, or live from a webcam, an IP camera or a public camera on the web. It finds vehicles with YOLO11, follows them from frame to frame, and counts each one that crosses a line you draw. It also measures speeds, makes traffic reports, and tells you when a vehicle stops where it shouldn't, when a person walks into an area, when something lies on the road, or when a driver goes the wrong way.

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

On Linux without an NVIDIA card, install the small version of PyTorch first. It saves a download of about 3 GB:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

On Windows with an NVIDIA card, install PyTorch for that card first, because the standard version for Windows runs only on the processor. [The PyTorch website](https://pytorch.org/get-started/locally/) gives you the command.

Then install FlowCount:

```bash
pip install -e ".[yolo,web]"
```

If you use conda, `conda env create -f environment.yml` installs all of this into an environment called `flowcount`. It also runs [in Docker](docs/docker.md), and there are untested notes for an [NVIDIA Jetson](docs/jetson.md).

## Try it

The clip above comes with FlowCount. Its name is `sample`:

```bash
flowcount --input sample
```

It plays in a window while it is counted. `q` quits, `p` pauses and `s` saves a picture. At the end you get the totals:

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
```

To see the same clip in your browser, run this and open <http://localhost:8000>:

```bash
flowcount-web
```

## Examples

- Count [your own video](#count-your-own-video), [with a camera](#count-with-a-camera), [a live highway](#count-a-live-highway), [in the dark](#count-in-the-dark), [at a roundabout](#count-at-a-roundabout), or [a herd of bison](#count-a-herd-of-bison)
- Measure [speeds](#measure-speeds) and [how long a red light lasts](#see-how-long-a-red-light-lasts)
- Get an alert when [a vehicle stops](#get-an-alert-when-a-vehicle-stops) or [a driver goes the wrong way](#report-wrong-way-drivers)
- [Check the count by eye](#check-the-count-by-eye), [save the numbers](#save-the-numbers), [get a traffic report](#get-a-traffic-report), and [see where vehicles spend their time](#see-where-vehicles-spend-their-time)

On Windows, write each command on one line, without the `\`.

### Count your own video

```bash
flowcount --input traffic.mp4
```

This counts what crosses the middle of the picture. Downwards is "in", upwards is "out".

To count somewhere else, add a line. It goes from one point to another, `x1,y1,x2,y2`, in percent of the picture or in pixels. You can add several, for example one for each side of the road:

```bash
flowcount --input traffic.mp4 --count-line 0,60%,45%,60% --count-line 55%,60%,100%,60%
```

The arrows next to the counts show which way is "in". To swap in and out, swap the two points.

It is easier to draw lines with the mouse. Open the video in the [dashboard](#the-dashboard), draw them there and save. From then on, `flowcount` uses them for this video, too.

### Count with a camera

```bash
flowcount --input 0 --live
flowcount --input rtsp://user:password@192.168.1.20/stream --live \
    --no-display --export-db runs/camera.db
```

`0` is the first webcam. `--live` always works on the newest frame, so the picture doesn't fall behind. If the camera drops out, FlowCount waits until it is back. If it sways in the wind, add `--stabilize`. With `--stop-after 600` it stops after ten minutes.

### Count a live highway

Many road agencies show their cameras on the web. This one is at State Route 57 near Los Angeles:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --stop-after 60 --learn-layout runs/sr57.yaml
```

For a minute, FlowCount only watches where the vehicles drive. Then it proposes a line for each direction, and names it after the way the vehicles drive in the picture. That works with a video, too. Now count with these lines:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --layout runs/sr57.yaml
```

![A highway with four lanes on each side. Two yellow lines count the vehicles in each direction as they cross.](assets/live.webp)

There are [more live cameras](docs/live-cameras.md), such as city traffic in Seattle, a bridge over the Mississippi and a mountain road.

### Count in the dark

This is the same highway, 40 minutes after sunset. In the dark, YOLO is less sure of what it sees. [examples/night.yaml](examples/night.yaml) tells FlowCount to trust weaker detections. Use it with the lines from above:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --layout runs/sr57.yaml --config examples/night.yaml
```

![The highway under an orange sky. Only the lights of the cars can be seen, and most of the near ones have a box. Two yellow lines count them.](assets/night.webp)

On two dark roads with 341 vehicles, FlowCount missed 93 with these settings and 165 without them. Leave them out where there is enough light, because FlowCount then also counts more [things that aren't vehicles](docs/benchmarks.md#in-the-dark), and some vehicles twice.

### Count at a roundabout

This clip is in the project. Three of the four arms have a line (a tree hides the fourth), and "in" is into the roundabout:

```bash
flowcount --input examples/roundabout.mp4 --layout examples/roundabout.yaml --model yolo11s.pt \
    --classes car truck bus motorcycle bicycle
```

![A small roundabout with a green island. Cars, motorcycles and bicycles have boxes, and a yellow line across each of three arms counts them.](assets/roundabout.webp)

```text
main road                in    out
  car                     7      6
  motorcycle              0      2
  total                   7      8

hill                     in    out
  car                     5      2
  total                   5      2

parking lot              in    out
  car                     1      5
  total                   1      5
```

All 26 crossings by cars are right. The motorcycles and bicycles on the road are tiny, and 6 of their 8 crossings are missed. The default model, YOLO11n, takes two of them for cars, and counts one car twice because a pole hides its middle.

### Count a herd of bison

```bash
flowcount --input https://www.nps.gov/nps-audiovideo/legacy/yell/F997403B-155D-451F-673AEB08BAA08E7A/yell-AA100701MXF_1280x720.mp4 \
    --classes cow sheep bear horse --config examples/herd.yaml --count-line 62%,92%,62%,58%
```

![Bison walk out of a stone arch, one close behind the other, with boxes around them. A yellow line counts them.](assets/bison.webp)

14 bison leave Yellowstone, and FlowCount counts 14. YOLO doesn't know bison and calls them cows or sheep, which is what [herd.yaml](examples/herd.yaml) is for. The video is played directly from the website of the National Park Service.

### Measure speeds

FlowCount can measure how fast vehicles drive if it knows how long a piece of the road is. Put a zone with four corners there, with its ends straight across the road, and give its length in meters:

```bash
flowcount --input sample --zone 401,474,735,465,837,324,585,333 --length 58.5
```

![A blue zone covers three lanes of the highway. When a vehicle leaves it, its speed appears above it.](assets/speeds.webp)

```text
truck 38 left zone1 after 3 s at 95 km/h
...
zone1                    38 visits, longest 3 s, 114 km/h on average
```

The dashes between the lanes are a good ruler. On highways in California, they repeat every 48 feet. This zone goes from one dash to the fourth one after it, so it is 192 feet or 58.5 m long. In other places, the dashes have [other distances](docs/examples.md#how-long-is-the-zone).

It is easier in the [dashboard](#the-dashboard). Drag the corners of the zone to the dashes, type the length and save:

![In the dashboard, someone adds a zone, drags its corners to the dashes on the road and enters 58.5 meters. Then the speeds of the vehicles appear.](assets/draw_zone.webp)

If you have several zones, give each its own `--length`, or one for all of them. With a zone on each side of a highway, you can see [a traffic jam in one direction](docs/examples.md#speeds-in-both-directions). With `--export-csv`, the speeds are in the events file, as `speed_kmh`. They are always in km/h. Multiply them by 0.62 to get mph.

### Get an alert when a vehicle stops

A zone can also watch a place, and it can have any shape with three or more corners. This one is on the shoulder of the road in the sample clip:

```bash
flowcount --input sample --zone 26%,64%,39%,44%,45%,47%,33%,64% --stalled
```

```text
truck 13 has stood still in zone1 for 10 s
```

`--stalled` reports vehicles that stand still. `--intrusion` reports people, `--dwell 60` anything that stays for 60 seconds, and `--debris` [things that lie on the road](docs/examples.md#find-things-that-lie-on-the-road).

If three or more vehicles stand still, that is a queue, and it gets one alert. In [this clip](https://commons.wikimedia.org/wiki/File:Oberhausen_-_A42_(Fu%C3%9Fg%C3%A4ngerbr%C3%BCcken_OLGA-Park-NeueMitte)_(0)_01_ies.ogv) of the A42 in Oberhausen, drivers are waiting on the shoulder. Save it as `a42.ogv`:

```bash
flowcount --input a42.ogv --layout examples/a42.yaml --model yolo11s.pt
```

![Traffic passes nine vehicles that stand on the shoulder. Their zone turns from blue to red.](assets/a42.webp)

With `--record-alerts runs/alerts` you also get a video clip of each alert. `--alert-webhook` [sends them to another program](docs/examples.md#send-alerts-to-another-program).

### See how long a red light lasts

This is an intersection in California, live again. The zone covers the lanes in front of the light:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/EB90StateCollege.stream/playlist.m3u8 --live \
    --zone 18%,42%,49%,40%,35%,24%,17%,24% --stalled 5
```

![A large intersection. The light has turned green, and the vehicles that waited drive off. Their zone turns from red to blue.](assets/red_light.webp)

```text
3 vehicles stand still in zone1
the queue in zone1 is gone after 92 s
```

### Report wrong-way drivers

```bash
flowcount --input ramp.mp4 --count-line 0,60%,100%,60% --expect-direction in
```

A vehicle that crosses the line the other way turns red and is reported. `--expect-direction` applies to every `--count-line`. If your lines have different directions, set each one in the dashboard.

### Check the count by eye

```bash
flowcount --input sample --strip runs/strip.jpg
```

![Rows of vehicles seen from above, with a yellow tick over nearly every one.](assets/strip.jpg)

Time runs from left to right, and everything that drove over a line is in the picture. Each yellow tick is a counted vehicle, so a vehicle without a tick was missed. Here that happened once, in the third row at 22 seconds. The vehicle at the very left of that row was already on the line when the clip began.

### Save the numbers

```bash
flowcount --input sample --no-display --export-csv runs/i580.csv --export-db runs/i580.db
```

`runs/i580_events.csv` has a row for everything that happened:

```text
timestamp,frame_index,kind,track_id,class_label,where,direction,dwell_s,speed_kmh
0.133,3,zone_enter,13,car,shoulder,,,
0.601,10,line_cross,6,car,eastbound,in,,
2.269,35,line_cross,1,car,eastbound,in,,
2.669,41,line_cross,3,car,westbound,in,,
2.736,42,line_cross,17,car,eastbound,in,,
...
20.153,303,stalled,13,truck,shoulder,,20.02,
```

`runs/i580.csv` has the position of every vehicle in every frame, and its speed in pixels per frame. The next run with the same name replaces both files. The database keeps every run. There are [examples for SQL and pandas](docs/examples.md#count-many-videos).

### Get a traffic report

This counts [the same live highway](#count-a-live-highway) again and measures speeds, until you stop it with Ctrl+C:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --layout examples/sr57.yaml --no-display --export-db runs/sr57.db
```

While it runs, or afterwards, `flowcount-report` makes a table with a row for every 15 minutes, and a page that you can print or send:

```bash
flowcount-report runs/sr57.db --title "State Route 57 in Brea, California" --html runs/sr57.html
```

![A road sign with the name of the highway above a table. It has a row for every 15 minutes with the vehicles, their speeds and a green bar. The busiest hour is yellow.](assets/report.webp)

This is the morning of December 27, 2026, counted with the default model. In the busiest hour, from 10:45 to 11:45, 10,275 vehicles passed. Northbound, they drove 116 km/h on average, and southbound 117. In 72 seconds that were checked by eye, FlowCount missed 8 of 213 vehicles and counted 2 twice.

Caltrans can turn and zoom this camera at any time. One day after this report, the lines still crossed all lanes, but the zones no longer fit the dashes, and the speeds came out about half as high. So look at the picture first. If the zones don't fit, move them in the dashboard and save:

```bash
flowcount-web --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --layout examples/sr57.yaml
```

"Minutes seen" says how long there was a picture, so that a lost camera doesn't look like less traffic. The times are those of your computer. On Linux and Mac, you get those of California with `TZ=America/Los_Angeles` in front of the command. With `--csv`, you get the numbers for Excel. There are [more examples](docs/examples.md#traffic-reports), also for videos.

### See where vehicles spend their time

```bash
flowcount --input sample --heatmap runs/heatmap.jpg
```

![The highway in gray with glowing lanes. The parked pickup is the brightest spot.](assets/heatmap.jpg)

### More

[docs/examples.md](docs/examples.md) shows how to count many videos at once, measure how long each car stops, save video, count planes and boats, and use FlowCount from Python.

`flowcount --help`, `flowcount-web --help` and `flowcount-report --help` list all options. To change a default, put a [config.yaml](config.yaml) in the folder you start the command from. An option wins over the file.

## How accurate it is

These three highway clips were counted by eye and by FlowCount. The I-580 is the clip that comes with FlowCount, the A42 is the one with the [queue on the shoulder](#get-an-alert-when-a-vehicle-stops), and the A1 is [another one from Germany](docs/examples.md#count-both-directions-of-a-highway):

| Clip | Direction | By eye | YOLO11n | YOLO11s | YOLO11m |
|---|---|---|---|---|---|
| I-580, 45 seconds | eastbound | 35 | 35 | 35 | 35 |
| | westbound | 34 | 33 | 34 | 34 |
| A1, 28 seconds | oncoming | 41 | 39 | 41 | 40 |
| | leaving | 21 | 20 | 22 | 21 |
| A42, 15 seconds | to Duisburg | 20 | 20 | 20 | 20 |
| | to Dortmund | 16 | 16 | 16 | 16 |

YOLO11n is the default and the fastest model. It missed 4 of the 167 vehicles. YOLO11s made three mistakes, all on the A1, and YOLO11m one. [What went wrong](docs/benchmarks.md#counts) is in the measurements.

These clips were filmed in daylight, from above, by a camera that stands still. On [11 labeled recordings](docs/benchmarks.md#on-labeled-traffic) of city traffic with 2,589 crossings, YOLO11n missed 186 and counted 23 too many. 174 of the missed ones are in four recordings in which a hedge or a fence hides part of the road. So put the line where nothing stands in front of the vehicles, and save a `--strip` to see how well it works.

A larger model finds more, also of the hidden vehicles: YOLO11m missed 56 instead of 186. If you have an NVIDIA graphics card, use `--model yolo11m.pt`. Without one, `--model yolo11s.pt --detect-every 2` is about as fast as the default, and missed 121.

On 4 CPU cores without a GPU, YOLO11n runs at 25 frames a second and YOLO11s at 14. With `--detect-every 2` it is about twice as fast, but misses more fast vehicles. On an Intel processor it also helps to [export the model to OpenVINO](docs/examples.md#make-it-faster-without-a-gpu).

The speeds were compared with loop detectors in the asphalt of a street in Brazil, where vehicles drove 14 to 65 km/h. They were 4% too low on average, and 90% of them were at most 9% off. That is good enough to compare directions or hours, but not for fines. The [measurements](docs/benchmarks.md#speeds-in-kmh) show where the error comes from.

## The dashboard

```bash
flowcount-web --input traffic.mp4
flowcount-web --input 0 --live
```

![The dashboard, with the video on the left and the counts on green and red road signs on the right.](assets/dashboard.webp)

With "Edit lines and zones" you can draw on the picture. Drag the white points, name each line and zone, and choose what gets an alert. A zone with four corners and a length measures speeds. When you save, a video is counted again from the beginning. A camera goes on counting, and lines you didn't move keep their count.

Lines and zones are saved in a small file. For `traffic.mp4` it is `traffic.layout.yaml`, in the folder you start the command from. You can also write it by hand:

```yaml
frame: [1280, 720]      # the size of the picture the points are on
lines:
  - name: northbound
    points: [[640, 400], [1200, 400]]
    expect: in          # report anything going the other way
zones:
  - name: shoulder
    points: [[350, 452], [505, 325], [566, 342], [414, 450]]
    stalled: 20         # report a vehicle that stands still for 20 seconds
    intrusion: 2        # report a person who is there for 2 seconds
    debris: 30          # report a thing that lies there for 30 seconds
  - name: right lanes
    points: [[401, 474], [735, 465], [837, 324], [585, 333]]
    length: 58.5        # its real length in meters, to measure speeds
```

Only your own computer can open the page. With `--host 0.0.0.0` others in your network can open it too, at `http://<address of your computer>:8000`. With `--read-only` nobody can change your lines there. There is no password, so don't put it on the internet like this.

Other programs can get the numbers from `/api/stats`:

```bash
curl http://localhost:8000/api/stats
```

## How it works

YOLO11 finds the vehicles in each frame. A tracker written for this project, based on the ideas of SORT and ByteTrack, matches them from frame to frame, so each vehicle keeps its number. With the same YOLO model, it [missed fewer vehicles](docs/benchmarks.md#compared-with-other-trackers) than ByteTrack, BoT-SORT and the default tracker of Ultralytics. A vehicle is counted when the middle of its box has crossed the line. Tracking and counting take one or two milliseconds per frame. Most of the time goes to YOLO.

- [One vehicle, from the video to the count](docs/one-vehicle.md) follows a car through the code, and another one through the part that measures [its speed](docs/one-vehicle.md#its-speed). Start here.
- [How FlowCount works](docs/DESIGN.md) explains each part and what it can't do.
- [Every number and rule](docs/rules.md) lists everything that is built in.
- [Measurements](docs/benchmarks.md) shows how accurate the counts and the speeds are, and how long the computing takes.
- [Train YOLO11 for traffic cameras](docs/training.md) says how to do that with an NVIDIA card, and what a small trial brought.
- [If something looks wrong](docs/troubleshooting.md) helps with the usual problems.

## Development

```bash
pip install -e ".[web,dev]"
pytest
ruff check . && ruff format --check .
mypy flowcount
```

The tests take about half a minute and don't need YOLO.

Next I'd like to [train YOLO11 with pictures from traffic cameras](docs/training.md). In a small trial, it then missed fewer vehicles, but counted a few more by mistake.

## Credits and license

FlowCount is under the [MIT license](LICENSE). Some parts come from others:

- The I-580 clip is from the [SLICE dataset](https://www.nes.uni-due.de/wp-content/data/slice/) by Peter Roch, Lukas Laaser, Bijan Shahbaz Nejad, Marcus Handte and Pedro José Marrón, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [what was changed](flowcount/sample/README.md).
- The pictures of the A1 and the A42 are from videos by Frank Vincentz, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See [how they were made](assets/README.md).
- The roundabout is from [Surveillance Camera View of Crosswalk](https://zenodo.org/records/24149113) (SCVC) by Sarah Alves, Júlia Matos, Caio Cândido, Thiago Gomes and Michel Silva, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [what was changed](examples/README.md).
- The live pictures from California are from cameras of [Caltrans](https://dot.ca.gov/conditions-of-use). The MIT license doesn't cover them.
- The bison were filmed by Neal Herbert, and the west entrance of Joshua Tree by Casey Kiernan, both for the National Park Service. See [the sources](assets/README.md).
- The lettering is [Overpass](https://github.com/RedHatOfficial/Overpass), under the [SIL Open Font License](flowcount/fonts/OFL.txt).
- The tracker builds on the ideas of [SORT](https://arxiv.org/abs/1602.00763) and [ByteTrack](https://arxiv.org/abs/2110.06864).
- `[yolo]` installs Ultralytics YOLO. The program and its models are under AGPL-3.0. Read [the terms](https://www.ultralytics.com/license) before you build a product or an online service on them.
