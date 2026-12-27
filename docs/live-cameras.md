# Live cameras

Many road agencies show their cameras on the web, and FlowCount can count the traffic in them. The
cameras on this page were on the air on December 24, 2026, when all of this was tried. On Windows, write
each command on one line, without the `\`.

- [A highway near Los Angeles](#a-highway-near-los-angeles)
- [How long is the red light?](#how-long-is-the-red-light)
- [The Mississippi](#the-mississippi)
- [Seattle](#seattle)
- [A mountain road in winter](#a-mountain-road-in-winter)
- [In the dashboard](#in-the-dashboard)
- [More cameras](#more-cameras)
- [Find other cameras](#find-other-cameras)
- [Good to know](#good-to-know)

## A highway near Los Angeles

This is State Route 57 in Brea, California. Let FlowCount watch it for a minute:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --stop-after 60 --learn-layout runs/sr57.yaml
```

![A highway with the paths of all vehicles in white, and a yellow line across each side of the road.](../assets/live.jpg)

It proposes a line for each direction, and names it after the way in which the vehicles drive in the picture.
Now count with them for ten minutes. Leave out `--stop-after` to
keep going:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --layout runs/sr57.yaml --stop-after 600
```

On the afternoon of December 24, this counted 904 vehicles that drove to the left, which is south here, and
1,193 that drove to the right. None went the wrong way. That was on 4 processor cores without a graphics card, where YOLO can keep up with
every second frame.

One minute of this camera was also recorded and counted by eye. With YOLO on every second frame, FlowCount
got these numbers:

| | By eye | YOLO11n | YOLO11s | YOLO11m |
|---|---|---|---|---|
| southbound (`left`) | 87 | 81 (6 missed) | 84 (3 missed) | 87 |
| northbound (`right`) | 71 | 70 (2 missed, 1 too many) | 71 | 71 |

The missed cars were dark, far away or behind another one. YOLO11m found them all, but it needs a graphics
card to keep up with the camera.

To see how fast they drive, too, use [examples/sr57.yaml](../examples/sr57.yaml). On each side of the road,
it has a line and a zone with a [known length](examples.md#how-long-is-the-zone):

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/NB57NOTonnerCyn.stream/playlist.m3u8 --live \
    --layout examples/sr57.yaml --export-db runs/sr57.db
```

![Both sides of the highway from above, each with a blue zone. The labels say 118 km/h on average northbound and 114 km/h southbound.](../assets/live_speeds.jpg)

On the morning of December 27, 2026, 4,674 vehicles drove north and 5,599 south between 10:45 and 11:45. On
average, they drove 116 and 117 km/h. The [traffic report](examples.md#traffic-reports) shows this for every
15 minutes.

The camera can be turned at any time, and then the zones are no longer on these lanes. So compare your picture
with this one first.

After dark, add `--config examples/night.yaml`. There is a
[picture of this road after sunset](../README.md#count-in-the-dark).

## How long is the red light?

This is an intersection on State Route 90, two miles from the first camera. The zone covers the lanes in
front of the light:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D12/EB90StateCollege.stream/playlist.m3u8 --live \
    --zone 18%,42%,49%,40%,35%,24%,17%,24% --stalled 5 \
    --stop-after 480 --export-csv runs/light.csv
```

![A large intersection. The light has turned green, and the vehicles that waited drive off. Their zone turns from red to blue.](../assets/red_light.webp)

FlowCount reports when three vehicles stand still, and when they are gone again. In these eight minutes,
three queues came and went:

```text
the queue in zone1 is gone after 1:41 min
the queue in zone1 is gone after 93 s
the queue in zone1 is gone after 87 s
```

`runs/light_events.csv` has the time that each vehicle spent in the zone:

```python
import pandas as pd

events = pd.read_csv("runs/light_events.csv")
stays = events[events.kind == "zone_exit"].dwell_s
waited = stays[stays > 10]
print(len(waited), "vehicles waited")
print(f"{waited.mean():.0f} s on average, {waited.max():.0f} s at most")
```

```text
45 vehicles waited
58 s on average, 104 s at most
```

Eight of them were still waiting at the end, so the real average is a little higher.

These are only the vehicles that YOLO found. When they stand close together, the default model misses
many of them: with about 15 in the zone, it found 2 to 5. YOLO11s with `--imgsz 1280` found 11 to 15,
but only a graphics card is fast enough for that.

## The Mississippi

This is the bridge of Interstate 74 between Iowa and Illinois:

```bash
flowcount --input https://video.iowadot.gov/hls/quadcities/qctv34lb/playlist.m3u8 --live \
    --count-line 12%,60%,75%,60%
```

In two and a half minutes, 117 vehicles crossed the line, counted by eye. FlowCount counted 117, too,
although the picture is only 480 pixels wide. At night it is harder: FlowCount missed 58 of 103
vehicles there, and 34 with `--config examples/night.yaml`.

## Seattle

A wide street at the waterfront, with a line for each direction:

```bash
flowcount --input https://61e0c5d388c2e.streamlock.net:443/live/Alaskan_Marion_NS.stream/playlist.m3u8 \
    --live --count-line 12%,72%,56%,72% --count-line 58%,72%,88%,72%
```

People on the crosswalk at 1st Avenue and Stewart Street. They are small, so this needs the larger model
and a larger image size:

```bash
flowcount --input https://61e0c5d388c2e.streamlock.net:443/live/1_Stewart_NS.stream/playlist.m3u8 \
    --live --classes person --model yolo11s.pt --imgsz 960 --count-line 50%,72%,50%,100%
```

In two and a half rainy minutes, 12 people crossed, many of them with umbrellas. FlowCount missed two of
them and counted two others twice.

## A mountain road in winter

Interstate 80 at Floriston, in the Sierra Nevada:

```bash
flowcount --input https://wzmedia.dot.ca.gov/D3/80_Floriston_Way_NEV80_EB.stream/playlist.m3u8 --live \
    --stop-after 150 --learn-layout runs/winter.yaml
```

![A road through snowy mountains, with the paths of all vehicles in white and a line for each direction.](../assets/winter.jpg)

## In the dashboard

The [dashboard](../README.md#the-dashboard) shows these cameras, too. There you can draw lines and zones
with the mouse, and FlowCount remembers them for each camera:

```bash
flowcount-web --input https://wzmedia.dot.ca.gov/D12/EB90StateCollege.stream/playlist.m3u8 --live
```

Then open <http://localhost:8000>.

## More cameras

Use these addresses with `--input`, and add `--live`.

Cars and people in the center of Seattle, at 5th Avenue and Pine Street:

```text
https://61e0c5d388c2e.streamlock.net:443/live/5_Pine_EW.stream/playlist.m3u8
```

An intersection on US-50 in Placerville, California:

```text
https://wzmedia.dot.ca.gov/D3/50_Canal_St_JWO_ED50_WB.stream/playlist.m3u8
```

An intersection in Dubuque, Iowa:

```text
https://video.iowadot.gov/hls/cedarrapids/dqtv26lb/playlist.m3u8
```

A ring road in Oslo, Norway. In the dark, about half of the cars that drive toward this camera are missed:

```text
https://kamera.vegvesen.no/public/0329034_1/manifest.m3u8
```

## Find other cameras

- California: Caltrans has about 2,200 cameras with live video. There is a
  [map](https://quickmap.dot.ca.gov), and a list for each of its 12 districts, such as
  <https://cwwp2.dot.ca.gov/data/d12/cctv/cctvStatusD12.json>. The address is in `streamingVideoURL`.
- Seattle: the [map of the city](https://web.seattle.gov/Travelers/) has about 400 cameras.
- Iowa: the state has published a [list](https://public-iowadot.opendata.arcgis.com/datasets/c4063f200a7b4da5826e2ac86c677cf5)
  with about 670 live cameras. The address is in `VideoURL`.
- On other websites with a live camera, press F12, open "Network", start the video and search for
  `m3u8`. If the page doesn't say that others may use the video, ask its owner.

## Good to know

- The picture is 10 to 40 seconds old, because these cameras send their video in pieces.
- The operators can turn a camera at any time. Look at the picture before you use old lines, or let
  FlowCount propose new ones.
- Cameras are sometimes off the air. FlowCount then says that it can't open the address.
- Your computer has to keep up. If FlowCount says that it runs YOLO on 1 frame in 3, it mixes up fast
  cars. On the highway above, 39 of 1,425 were then counted in the wrong direction. Use a smaller model,
  or [make it faster](examples.md#make-it-faster-without-a-gpu).
- The cameras belong to somebody else. Read the owner's conditions, for example those of
  [Caltrans](https://dot.ca.gov/conditions-of-use), and watch only the ones that you need.
