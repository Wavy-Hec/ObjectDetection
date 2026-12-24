# Measurements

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

Drawing takes the longest, so FlowCount only draws when somebody will see it: in the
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

## Counts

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
flowcount --input sample --strip runs/i580.jpg
flowcount --input a1.ogv --layout examples/a1.yaml --strip runs/a1.jpg
flowcount --input a42.ogv --layout examples/a42.yaml --strip runs/a42.jpg
```

What went wrong with YOLO11s on the A1:

- A truck with a trailer looked like two trucks for a moment, right on the line. It was
  counted twice.
- The white load of another truck was taken for a car and counted. It also hid the red car
  behind it, which was missed.
