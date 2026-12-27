# Measurements

## Counts

### By eye

This compares FlowCount with counting by eye, on three clips. A vehicle counts by eye when
its middle crosses the line during the clip. Every tick was compared with the vehicle
below it on the `--strip`, and the doubtful ones with the video.

| Clip | Direction | By eye | YOLO11n | YOLO11s | YOLO11m |
|---|---|---|---|---|---|
| I-580, 45 seconds | eastbound | 35 | 35 | 35 | 35 |
| | westbound | 34 | 33 (1 missed) | 34 | 34 |
| A1, 28 seconds | oncoming | 41 | 39 (2 missed) | 41 (1 missed, 1 too many) | 40 (1 missed) |
| | leaving | 21 | 20 (1 missed) | 22 (1 too many) | 21 |
| A42, 15 seconds | to Duisburg | 20 | 20 | 20 | 20 |
| | to Dortmund | 16 | 16 | 16 | 16 |

The first clip comes with FlowCount. The [A1](examples.md#count-both-directions-of-a-highway) and the
[A42](examples.md#speeds-in-both-directions) are linked in more examples, and their lines are in
[examples](../examples). To make the strips yourself:

```bash
flowcount --input sample --strip runs/i580_strip.jpg
flowcount --input a1.ogv --layout examples/a1.yaml --strip runs/a1_strip.jpg
flowcount --input a42.ogv --layout examples/a42.yaml --strip runs/a42_strip.jpg
```

What went wrong with YOLO11s on the A1:

- A truck with a trailer looked like two trucks for a moment, right on the line. It was
  counted twice.
- The white load of another truck was taken for a car and counted. It also hid the red car
  behind it, which was missed. YOLO11m missed only this one.

### On labeled traffic

In the [UA-DETRAC](https://arxiv.org/abs/1511.04136) dataset, every vehicle was labeled by hand.
`scripts/evaluate.py` draws three lines across the road in 11 of its recordings and compares every
crossing with the labels. FlowCount has found a crossing if it counts something in the same
direction, at most 25 frames earlier or later and at most 50 pixels away from the labeled vehicle.
Each count can be used for one crossing only, and what is left over is extra. (32 counts are left out,
because they are in areas where the dataset has no labels.)

Seven of the recordings were used while the counting was written. The other four (`MVI_20062`,
`MVI_40244`, `MVI_41063` and `MVI_63563`) were only used to check it. All tables below are for the 11
together, except where it says otherwise.

```bash
python scripts/evaluate.py ua_detrac_training_set
```

| YOLO11n | Crossings | Missed | Extra |
|---|---|---|---|
| on every frame | 2,589 | 186 | 23 |
| only the seven that were used | 1,224 | 69 | 17 |
| only the four for checking | 1,365 | 117 | 6 |
| on every 3rd frame | 2,589 | 220 | 44 |

Most vehicles cross all three lines. The 2,589 crossings are 943 vehicles, and the 186 missed ones are 98
vehicles. The result depends a little on what counts as found: with half of the 25 frames and 50 pixels,
201 are missed and 38 are extra, and with twice as much 179 and 18.

Most mistakes are vehicles that were missed, and that is mostly up to YOLO: four out of five of them
were detected in fewer than half of the frames around the line. 174 of the 186 are in four recordings
(`MVI_40181`, `MVI_41063`, `MVI_63552` and `MVI_63563`). In the other seven, one of them at night and
two at dusk, 12 of 1,058 are missed.

In those four recordings, a hedge or a fence stands between the camera and some of the lanes. The
original labels of the dataset say how much of each vehicle is hidden:

| In the four recordings | Crossings | Missed |
|---|---|---|
| A quarter or more is hidden by a hedge or a fence | 344 | 137 (40%) |
| Less than that | 1,187 | 37 (3%) |

So put the line where nothing stands in front of the vehicles.

### Larger models

| | Missed | Extra | Missed, every 3rd frame | Extra, every 3rd frame |
|---|---|---|---|---|
| YOLO11n | 186 | 23 | 220 | 44 |
| YOLO11s | 112 | 40 | 139 | 58 |
| YOLO11m | 56 | 35 | 57 | 53 |
| YOLO11x | not measured | | 48 | 60 |

YOLO11m also finds most of the vehicles behind the hedge and the fence. It missed 40 of those 344, and
YOLO11n 137. YOLO11x is hardly better. Without a graphics card, YOLO11m runs at
[about 6 frames a second](#with-yolo).

There, YOLO11s on every 2nd frame is a good choice. It is about as fast as YOLO11n on every frame, and
makes fewer mistakes: 121 are missed and 47 are extra.

### Compared with other trackers

Ultralytics, the package that YOLO11 comes with, has trackers of its own, and its `ObjectCounter` counts
with them. This is what they count with YOLO11n, the same three lines, the rule of `ObjectCounter` and the
default settings of `yolo track`. (`ObjectCounter` itself leaves out boxes with a confidence below 0.25
instead of 0.10. That changes little.)

```bash
python scripts/evaluate.py ua_detrac_training_set --tracker ultralytics-tracker
```

| | Missed | Extra | Missed, every 3rd frame | Extra, every 3rd frame |
|---|---|---|---|---|
| FlowCount | 186 | 23 | 220 | 44 |
| BoT-SORT | 238 | 45 | 983 | 45 |
| ByteTrack | 252 | 49 | 1,032 | 32 |
| Ultralytics Tracker, the default there | 402 | 23 | 384 | 30 |

On the four recordings that were only used for checking, FlowCount missed 117 crossings, BoT-SORT 161,
ByteTrack 168 and the Ultralytics Tracker 272.

The other trackers use boxes with a confidence of 0.10 or more, and FlowCount those with 0.20 or more.
With the limits of ByteTrack and BoT-SORT (0.10, and 0.25 to start a vehicle), FlowCount misses even
fewer: 140, with 46 extra (`--confidence 0.1 --set track_high_thresh=0.25`).

Part of the difference is the rule for counting. With the rule of `ObjectCounter`, FlowCount's tracker
misses 202 crossings. On every 3rd frame it misses 358, about as many as the Ultralytics Tracker.

ByteTrack and BoT-SORT have a problem with every 3rd frame. The vehicles move so far in between that
their boxes overlap little, and these two also multiply the overlap by YOLO's confidence (`fuse_score`).
If the result is below 0.3, they give up a new vehicle. Without that, ByteTrack misses 502.

### In the dark

This compares the default settings with [night.yaml](../examples/night.yaml), which has the lower limits
of ByteTrack and BoT-SORT. Two roads were recorded from [live cameras](live-cameras.md) on December 24, 2026,
and every vehicle there was marked by eye. The last row is one of the labeled recordings, in which 30
vehicles cross the three lines. YOLO ran on every 2nd frame:

| | Crossings | Missed | Extra | Missed with `night.yaml` | Extra with `night.yaml` |
|---|---|---|---|---|---|
| SR-57 after sunset, 72 seconds | 238 | 107 | 10 | 59 | 10 |
| The same with YOLO11m | 238 | 67 | 2 | 38 | 3 |
| I-74 at night, 150 seconds | 103 | 58 | 0 | 34 | 0 |
| The same with YOLO11m | 103 | 47 | 0 | 29 | 0 |
| `MVI_39851`, a street with streetlights | 89 | 1 | 1 | 1 | 10 |

On SR-57, FlowCount missed 73 of the 128 cars that drive away, but only 34 of the 110 that come toward
the camera. Most of the extra ones there are cars counted twice, because YOLO also drew a box around
their taillights.

These limits aren't the default, because they also let in more extra counts: 46 instead of 23 on the 11
labeled recordings. The last row is the worst case. FlowCount had missed almost nothing on that street,
and now it also counts a railing, a bus shelter, the light of a car on the road, and more cars twice.
False alerts get more frequent, too: in two clips of busy sidewalks, `--intrusion` gave 12 instead of 4 in
four minutes.

YOLO11s missed fewer vehicles than YOLO11n on SR-57, but more on I-74. With `--imgsz 1280`, YOLO11n missed
even more on SR-57 (205). Making the picture brighter didn't help.

### With a low sun

On the morning of December 27, 2026, every car on SR-57 had a shadow as long as itself. YOLO often drew two
boxes for one car, one without the shadow and one with it. FlowCount has a
[rule](DESIGN.md#following-vehicles) for that. This compares the counts with and without it. Both used the same
boxes, which an earlier version had saved while it was counting:

| SR-57, northbound | By eye | With the rule | Without it |
|---|---|---|---|
| 75 seconds from 9:52 | 101 | 103 | 112 |
| 56 minutes from 9:04 | not counted | 3,173 | 3,618 (14% more) |

In the 75 seconds, no vehicle was missed, and two were counted twice. In the other direction, few cars had
two boxes, and the counts are nearly the same: 4,014 and 4,030 in 56 minutes.

The rule also has a cost. A car has only one number now, and YOLO's box can jump between the car and the car
with its shadow. The tracker takes that for movement, and can lose the car just before the line. If YOLO runs on
every frame, this is rare:

| Both directions, 56 minutes | Double counts that the rule removes | Vehicles that are missed because of it |
|---|---|---|
| YOLO on every frame | 455 | 7 |
| on every 2nd frame | 245 | 25 |
| on every 3rd frame | 150 | 38 |

### What each rule is worth

This is the measurement [on labeled traffic](#on-labeled-traffic) with one rule switched off at a time
(`--without`):

| Without | Missed | Extra | Missed, every 3rd frame | Extra, every 3rd frame |
|---|---|---|---|---|
| (all rules on) | 186 | 23 | 220 | 44 |
| `lookalikes`: car, truck and bus are one kind | 185 | 129 | 218 | 106 |
| `double-boxes`: of two boxes on one vehicle, only one is used | 186 | 111 | 215 | 98 |
| `margin`: a vehicle has to be clearly past the line, and to move away before it counts again | 179 | 61 | 216 | 97 |
| `second-round`: boxes with a low confidence continue a vehicle | 225 | 19 | 259 | 38 |
| `origin`: the line goes back to where a vehicle was first detected | 209 | 17 | 361 | 36 |
| `grow`: a new vehicle's box is made larger for the second match | 188 | 23 | 316 | 44 |

The first three keep vehicles from being counted twice, and cost almost nothing. `double-boxes` has two parts.
The one for [cars with a long shadow](#with-a-low-sun) hardly matters here: without it, 25 are extra, and 47 on
every 3rd frame. The last two matter
most when YOLO doesn't run on every frame. The rules for bicycles and motorcycles can't be measured
here, because the dataset has none.

### How much the exact numbers matter

The same measurement again, with one number changed (`--set LINE_MARGIN=0.2`). These are missed and
extra vehicles together, with YOLO on every frame and on every 3rd frame. As it is, there are 209
and 264.

| Number | Smaller | Larger |
|---|---|---|
| `LINE_MARGIN`, 0.1 | 0.05: 208 and 264 | 0.2: 225 and 276 |
| `DOUBLE_BOX_IOU`, 0.7 | 0.6: 209 and 264 | 0.8: 209 and 264 |
| `SECOND_BOX_IOU`, 0.3 | 0.2: 208 and 264 | 0.4: 209 and 265 |
| `SAME_VEHICLE`, 0.8 | 0.7: 209 and 264 | 0.9: 209 and 265 |
| `NEWBORN_GROW`, 0.3 | 0.15: 209 and 267 | 0.6: 208 and 258 |
| `DETECTION_ERROR`, 0.03 | 0.015: 213 and 278 | 0.06: 206 and 266 |
| `SPEED_CHANGE`, 0.02 | 0.01: 207 and 266 | 0.04: 213 and 278 |
| `UNKNOWN_SPEED`, 0.5 | 0.25: 208 and 264 | 1: 209 and 264 |
| `iou_threshold`, 0.3 | 0.15: 197 and 250 | 0.6: 240 and 362 |
| `track_high_thresh`, 0.35 | 0.25: 192 and 255 | 0.5: 242 and 312 |

The exact values of the first eight hardly matter: the total rises by at most 16. The last two matter
more, and are settings in [config.yaml](../config.yaml). An overlap of 0.3 and three detections
(`min_hits`) are also the defaults of [SORT](https://github.com/abewley/sort).

Some changes make fewer mistakes than the 209: an `iou_threshold` of 0.15 (197), a `track_high_thresh` of
0.25 (192), and both limits of ByteTrack (186). But on the seven recordings that were used while the
counting was written, they make 87, 83 and 87 mistakes instead of 86. Only the four for checking get
clearly better. To choose the settings by those would be tuning on the test data.

### Proposed lines

This compares the lines that `--learn-layout` proposes with one across the middle of the picture,
which is where FlowCount counts if you don't give it a line (`--lines proposed` and
`--lines middle`, on every frame):

| | Vehicles that cross | Missed | Extra |
|---|---|---|---|
| Proposed lines | 949 | 34 | 25 |
| Middle of the picture | 664 | 46 | 23 |

Here the lines were proposed from the same traffic that is counted. If they are proposed from one half
of each recording and tested on the other, 44 of 880 crossings are missed and 14 are extra.

### Alerts

This is `--stalled` (after 10 seconds) with a zone over the whole picture. Each alert was compared
with the video:

| Recording | Length | Alerts | Right |
|---|---|---|---|
| I-580, the longer recording the sample clip is from | 13 minutes | 1, the pickup on the shoulder | 1 |
| I-580, on another day | 14 minutes | none | |
| A42 | 15 seconds | 1, the queue on the shoulder | 1 |
| Five clips from [CDnet 2014](https://www.cv-foundation.org/openaccess/content_cvpr_workshops_2014/W12/html/Wang_CDnet_2014_An_2014_CVPR_paper.html): `abandonedBox`, `parking`, `streetLight`, `tramstop` and `winterDriveway` | 9 minutes | 7, for cars at a light and parked cars | 7 |

This only shows that there were no false alarms. Vehicles that should have been reported and
weren't are not in it.

### Things on the road

There were only a few recordings to test `--debris` with, and the numbers in `analytics/debris.py`
were chosen on the same ones. So expect it to be a bit worse on your road.

| Recording | Seconds | Found | False alerts |
|---|---|---|---|
| I-580, both recordings (27 minutes), with a zone around the road | 10 and 30 | there was nothing | 0 |
| The same, with a zone over the whole picture with its trees and sky | 30 | | 0 |
| | 10 | | 3 |
| Pictures of real bags and boxes, 18 to 48 pixels wide, pasted on the I-580 | 30 | 20 of 24, after 32 to 80 s | 0 |
| `tramstop` and `abandonedBox` from CDnet 2014, where somebody puts down a red box | 10 | 2 of 2 | 1 |
| Five clips of [bags that are left behind](https://huggingface.co/datasets/UniDataPro/abandoned-object-detection-video) | 10 | 2 of 5 | 2 |
| `parking`, `streetLight` and `winterDriveway` from CDnet 2014 | 10 | there was nothing | 1 |

In the three clips with a bag that it missed, the bag is alone for 11 seconds or less. Three of the
four pasted things that it missed were gray. The false alerts on the I-580 were all at the upper edge
of the picture. The others were a crosswalk that came into view when a tram drove off, a second alert
for a part of a bag, a spot next to a man on a bench, and a waiting car that YOLO didn't see.

### A camera that moves

For this, a smaller picture was cut out of a minute of the I-580 recording, once standing still and
once as a camera on a pole would film it: swaying by up to 22 pixels, and knocked aside by 8% of
the width after 30 seconds. YOLO11n ran on every 2nd frame.

| | East | West | Visits of the parked pickup |
|---|---|---|---|
| The camera stands still | 41 | 38 | 1 |
| It sways and is knocked | 37 | 40, and 1 the wrong way | 5 |
| The same with `--stabilize` | 41 | 37 | 1 |

The movement is known here, so the correction can be checked. It was off by 0.4 pixels on average
before the knock and by 0.6 after it. In another minute, in which the light changed, it was 0.5 and
3.1 pixels.

## Speeds in km/h

### On a street with loop detectors

These videos show a street in Curitiba, Brazil, where loop detectors in the asphalt measured how fast
the vehicles were ([dataset](https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/) by
Luvizon, Nassu and Minetto). They drove between 14 and 65 km/h. There are five videos, in good and in
bad light and in the rain, and the script uses the first 100 seconds of each. Every lane has a zone of
7 m, which was placed with the measurements of the road that come with the videos. The model is YOLO11n.

```bash
python scripts/evaluate_speed.py vehicle_speed_dataset
```

| Lane | Vehicles with a speed | On average | Half are within | 90% are within |
|---|---|---|---|---|
| 1 | 45 of 45 | 8.7% too low | 3.0 km/h (8%) | 4.5 km/h (12%) |
| 2 | 106 of 111 | 4.8% too low | 1.9 km/h (4%) | 3.5 km/h (9%) |
| 3 | 112 of 117 | 2.2% too low | 1.2 km/h (3%) | 2.8 km/h (6%) |
| All | 263 of 273 | 4.4% too low | 1.8 km/h (4%) | 3.6 km/h (9%) |

With `--detect-every 3`, half of the speeds are within 1.9 km/h and 90% within 4.2 km/h.

To save time, the model had been exported to OpenVINO. On the first 20 seconds of each video, the original
model gave nearly the same: 4.5% too low on average instead of 4.6%, and 90% within 4.3 km/h instead of 4.4.

Motorcycles aren't in the table, because the loops miss more than half of them. Of the 11 they measured, 10
got a speed, and one of those was 72 km/h instead of 53. FlowCount also measured 13 things that aren't labeled
in the dataset. Two of them were hatches on the roofs of buses, at more than 80 km/h.

All lanes are a bit too low, for at least two reasons:

- **YOLO's boxes.** The camera is so close that the lower edge of a box moves a little on the vehicle while
  it drives away. Compared with the edge of the shadow on the road, the boxes read 2 to 3% too low.
- **The measurements of the road.** They were made for each lane on its own and don't fit together. With
  those of lane 2, the speeds in lane 3 would be 3% lower. In lane 1, they change by 3 to 4% if the zone is
  moved by 2 m.

If the length of each zone is corrected by the average error in its lane, half of the speeds are within
0.8 km/h (2%), and 90% within 2.1 km/h (5%). It is the same if that error comes from the other four videos.

You can correct your own zone like that, too. Drive through it a few times at a steady speed, and compare with
a GPS app. A car's speedometer isn't good enough, because it usually shows too much. If the GPS says 100 km/h
and FlowCount 95, the length has to be 100/95 of what it is.

Others have used these videos, too. They count how many speeds are between 3 km/h too low and 2 km/h too
high. The [authors](https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/Paper_ITS_final.pdf)
reach 96%. They follow the license plates. [Kocur and Ftáčnik](https://arxiv.org/abs/2003.13137) reach
92.7%, with another scale for each lane. FlowCount reaches 82%, and 94% with the corrected lengths. But
they used many more videos than these 500 seconds.

The vehicles needed about half a second for these 7 m. Long zones and speeds above 65 km/h haven't been
compared with measured speeds.

### At an intersection with laser scanners

At an intersection in Ulm, Germany, laser scanners measured where the vehicles were
([Ko-PER dataset](https://www.uni-ulm.de/in/mrm/forschung/datensaetze/)). How the camera stands is known,
too, so the corners can be placed exactly. On 80 stretches of 15 m, on which vehicles drove 13 to 62 km/h, the
speeds were right on average, and 90% were within 1.6 km/h (5%).

These stretches also show why FlowCount takes the median of the speeds between all pairs of places:

| Speed from | 90% are within |
|---|---|
| The median of all pairs of places | 1.6 km/h |
| A straight line through all places | 2.3 km/h |
| The first and the last place | 4.2 km/h |

Each stretch follows the path of one vehicle, so this tested the method, and not a zone as you would draw
it. The script for it isn't part of the project.

### On the highway

Nobody measured the real speeds in the clips of the highways, but two things can be checked.

Heavy trucks in the EU have a [limiter](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32002L0085)
that doesn't let them go faster than 90 km/h. Three of them drive through this zone on the A1. It is six
dashes or 108 m long:

```bash
flowcount --input a1.ogv --model yolo11m.pt --zone 330,928,1069,924,888,422,613,426 --length 108
```

They got 83, 85 and 90 km/h. The average of all vehicles in the zone was 109 km/h. So the length can't be
much too long. It could still be too short, because trucks may drive slower than that.

The second check is about the boxes. On the A1 and the A42, the sun is high, and the shadow under a
vehicle has a sharp edge that lies on the road. This edge was looked for near the lower edge of YOLO11m's
boxes and followed through four zones: the one above, the two in
[examples/a42_speeds.yaml](../examples/a42_speeds.yaml), and `972,390,1161,400,1056,333,920,326` with 72 m
on the other side of the A1. For 95 vehicles, half of FlowCount's speeds were within 0.7 km/h
of it, and 90% within 2.4 km/h. This doesn't check the lengths, because both used the same. The script for
it isn't part of the project.

At night, no speeds have been checked.

## Computing time

`scripts/bench.py` makes both tables. The numbers depend on your computer, above all on
whether it has a GPU. These are from a cloud server with 4 CPU cores (Intel Xeon, 2.1 GHz)
and no GPU. There are no numbers for a GPU yet.

### Everything except YOLO

```bash
python scripts/bench.py
```

| Per frame | 10 vehicles | 40 vehicles |
|---|---|---|
| Following vehicles | 0.31 ms | 1.69 ms |
| Counting (a line and a zone) | 0.02 ms | 0.09 ms |
| Adding to the heatmap | 0.03 ms | 0.10 ms |
| Drawing, at 1280x720 | 1.14 ms | 1.74 ms |
| Drawing, at 1920x1080 | 2.15 ms | 2.80 ms |

`--stabilize` takes another 12 ms per frame at 1280x720, and 14 ms at 1920x1080. `--debris` takes
almost nothing, except when it makes a new picture of the road. That is every 12 seconds with
`--debris 30`, and takes 50 ms for a zone as large as a quarter of the picture, or 180 ms for all
of it.

Drawing takes the longest of these, so FlowCount only draws when somebody will see it: in the
window, in the dashboard, or in a saved video or clip.

### With YOLO

```bash
python scripts/bench.py --input sample --model yolo11n.pt yolo11s.pt yolo11m.pt --imgsz 640 960 --frames 75
```

| Model | Image size | YOLO alone | Every frame | Every 2nd | Every 3rd |
|---|---|---|---|---|---|
| yolo11n.pt | 640 | 35 ms | 25 fps | 49 fps | 73 fps |
| yolo11n.pt | 960 | 56 ms | 15 fps | 30 fps | 42 fps |
| yolo11s.pt | 640 | 69 ms | 14 fps | 27 fps | 42 fps |
| yolo11s.pt | 960 | 134 ms | 7 fps | 12 fps | 20 fps |
| yolo11m.pt | 640 | 166 ms | 6 fps | 11 fps | 18 fps |
| yolo11m.pt | 960 | 351 ms | 3 fps | 5 fps | 7 fps |

"Every 2nd" and "Every 3rd" are `--detect-every 2` and `3`.

### Exported models

This is the processor time YOLO11n needs for one frame of the sample clip, on one core of the
same kind of server. It is the median of 40 frames.

| Format | Image size | Time |
|---|---|---|
| PyTorch (`yolo11n.pt`) | 640x384 | 107 ms |
| ONNX | 640x640 | 135 ms |
| ONNX, exported with `dynamic=True` | 640x384 | 81 ms |
| OpenVINO, exported with `dynamic=True` | 640x384 | 43 ms |

Without `dynamic=True`, a wide image gets gray bars to make it square, and YOLO has to look at
those, too.
