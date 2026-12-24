# Measurements

## Counts

### By eye

This compares FlowCount with counting by eye, on three clips. A vehicle counts by eye when
its middle crosses the line during the clip. Every tick was compared with the vehicle
below it on the `--strip`, and the doubtful ones with the video.

| Clip | Direction | By eye | YOLO11n | YOLO11s |
|---|---|---|---|---|
| I-580, 45 seconds | eastbound | 35 | 35 | 35 |
| | westbound | 34 | 33 (1 missed) | 34 |
| A1, 28 seconds | oncoming | 41 | 39 (2 missed) | 41 (1 missed, 1 too many) |
| | leaving | 21 | 20 (1 missed) | 22 (1 too many) |
| A42, 15 seconds | to Duisburg | 20 | 20 | 20 |
| | to Dortmund | 16 | 16 | 16 |

The first clip comes with FlowCount. The other two are linked in the README, and their
lines are in [examples](../examples). To make the strips yourself:

```bash
flowcount --input sample --strip runs/i580_strip.jpg
flowcount --input a1.ogv --layout examples/a1.yaml --strip runs/a1_strip.jpg
flowcount --input a42.ogv --layout examples/a42.yaml --strip runs/a42_strip.jpg
```

What went wrong with YOLO11s on the A1:

- A truck with a trailer looked like two trucks for a moment, right on the line. It was
  counted twice.
- The white load of another truck was taken for a car and counted. It also hid the red car
  behind it, which was missed.

### On labeled traffic

In the [UA-DETRAC](https://arxiv.org/abs/1511.04136) dataset, every vehicle was labeled by hand.
`scripts/evaluate.py` draws three lines across the road in 11 of its recordings and compares every
crossing with the labels. FlowCount has found a crossing if it counts something in the same
direction, at most 25 frames earlier or later and at most 50 pixels away from the labeled vehicle.

Seven of the recordings were used while the counting was written. The other four (`MVI_20062`,
`MVI_40244`, `MVI_41063` and `MVI_63563`) were only used to check it. All tables below are for the 11
together, except where it says otherwise.

```bash
python scripts/evaluate.py ua_detrac_training_set
```

| YOLO11n | Crossings | Missed | Extra |
|---|---|---|---|
| on every frame | 2,589 | 186 | 25 |
| only the seven that were used | 1,224 | 69 | 19 |
| only the four for checking | 1,365 | 117 | 6 |
| on every 3rd frame | 2,589 | 220 | 47 |

Most mistakes are vehicles that were missed, and that is mostly up to YOLO: four out of five of them
were detected in fewer than half of the frames around the line. 174 of the 186 are in four recordings
(`MVI_40181`, `MVI_41063`, `MVI_63552` and `MVI_63563`) in which fast cars drive across the picture
and are blurred. In the other seven, one of them at night and two at dusk, 12 of 1,058 are missed.

A better model helps, too. In two of the hardest recordings (`MVI_41063` and `MVI_63563`), YOLO11s
missed 68 vehicles and YOLO11n 109.

### What each rule is worth

This is the same measurement with one rule switched off at a time (`--without`):

| Without | Missed | Extra | Missed, every 3rd frame | Extra, every 3rd frame |
|---|---|---|---|---|
| (all rules on) | 186 | 25 | 220 | 47 |
| `lookalikes`: car, truck and bus are one kind | 185 | 129 | 218 | 106 |
| `double-boxes`: of two boxes on one vehicle, one is dropped | 186 | 111 | 215 | 98 |
| `margin`: a vehicle has to be clearly past the line, and to move away before it counts again | 179 | 63 | 216 | 100 |
| `second-round`: boxes with a low confidence continue a vehicle | 225 | 20 | 259 | 39 |
| `origin`: the line goes back to where a vehicle was first detected | 208 | 18 | 361 | 37 |
| `grow`: a new vehicle's box is made larger for the second match | 188 | 25 | 316 | 46 |

The first three keep vehicles from being counted twice, and cost almost nothing. The last two matter
most when YOLO doesn't run on every frame. The rules for bicycles and motorcycles can't be measured
here, because the dataset has none.

### How much the exact numbers matter

The same measurement again, with one number changed (`--set LINE_MARGIN=0.2`). These are missed and
extra vehicles together, with YOLO on every frame and on every 3rd frame. As it is, there are 211
and 267.

| Number | Smaller | Larger |
|---|---|---|
| `LINE_MARGIN`, 0.1 | 0.05: 210 and 267 | 0.2: 227 and 279 |
| `DOUBLE_BOX_IOU`, 0.7 | 0.6: 211 and 267 | 0.8: 211 and 267 |
| `NEWBORN_GROW`, 0.3 | 0.15: 211 and 269 | 0.6: 210 and 260 |
| `DETECTION_ERROR`, 0.03 | 0.015: 215 and 281 | 0.06: 208 and 270 |
| `SPEED_CHANGE`, 0.02 | 0.01: 209 and 270 | 0.04: 215 and 281 |
| `UNKNOWN_SPEED`, 0.5 | 0.25: 210 and 267 | 1: 211 and 267 |
| `iou_threshold`, 0.3 | 0.15: 200 and 253 | 0.6: 240 and 364 |
| `track_high_thresh`, 0.35 | 0.25: 195 and 255 | 0.5: 242 and 309 |

The exact values of the first six hardly matter: the total rises by at most 16. The last two matter
more, and are settings in [config.yaml](../config.yaml). A lower `track_high_thresh` finds more
vehicles and counts more of them twice: with 0.25, 160 are missed and 35 are extra.

### Proposed lines

This compares the lines that `--learn-layout` proposes with one across the middle of the picture,
which is where FlowCount counts if you don't give it a line (`--lines proposed` and
`--lines middle`, on every frame):

| | Vehicles that cross | Missed | Extra |
|---|---|---|---|
| Proposed lines | 958 | 36 | 21 |
| Middle of the picture | 664 | 46 | 25 |

Here the lines were proposed from the same traffic that is counted. If they are proposed from one half
of each recording and tested on the other, 44 of 880 crossings are missed and 19 are extra.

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

## Speed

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
