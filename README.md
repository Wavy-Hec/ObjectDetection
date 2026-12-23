# FlowCount

Counts traffic from a webcam, a video file or an IP camera. It detects vehicles with YOLO11, tracks each one, and keeps counts as they cross a line. It can also flag cars going the wrong way, time how long vehicles stay in an area, and draw a heatmap of where they spend their time.

![FlowCount demo](assets/demo.gif)

The clip is a test scene I made with cartoon cars, so you can try everything without a model or a camera. The tracking and counting in it are the real thing. The yellow line counts cars, the blue box is a zone, and the red flash is the wrong-way alert.

![Heatmap of where vehicles spend their time](assets/heatmap.jpg)

## Try it

```bash
pip install -e ".[yolo,web,demo]"

python scripts/demo.py                 # makes the clip above, no model needed
flowcount --input 0 --live             # webcam in a window
flowcount-web --input 0 --live         # webcam in the browser, at localhost:8000
```

YOLO11n downloads the first time you run it on real footage. It uses a GPU if you have one.

Some more examples:

```bash
# count cars crossing a line, then save a heatmap and a CSV
flowcount --input traffic.mp4 --count-line 640,0,640,720 --heatmap --export-csv runs/traffic.csv

# IP camera with wrong-way alerts, saving a clip of each event
flowcount --input rtsp://camera/stream --live \
    --count-line 640,0,640,720 --expect-direction in --record-events runs/clips

# slow CPU: run YOLO on every 4th frame and let the tracker fill in the rest
flowcount --input 0 --live --detect-every 4 --imgsz 480
```

In the window, `q` quits, `p` pauses and `s` saves a frame. Defaults are in [config.yaml](config.yaml), and flags override them.

## How it works

YOLO11 finds the vehicles in each frame. The tracker is my own version of SORT, with a Kalman filter to predict where each vehicle goes next and Hungarian matching to pair predictions with detections. It matches in two passes like ByteTrack does, confident detections first and weak ones second, which helps it keep the same ID when a car goes behind something.

The command line, dashboard, demo and benchmarks all run the same [pipeline](flowcount/pipeline.py). Tracking and counting take under 1 ms per frame, so the speed you get mostly depends on YOLO. There's more in [docs/DESIGN.md](docs/DESIGN.md) and [docs/benchmarks.md](docs/benchmarks.md).

## Options

| Flag | What it does |
|---|---|
| `--input`, `-i` | `0` for a webcam, a file path, or an `rtsp://` address |
| `--live` | Drops old frames so a live camera doesn't fall behind. Turns on `--detect-every 3` |
| `--detect-every N` | Runs YOLO on every Nth frame |
| `--model`, `--imgsz`, `--device` | Model name, input size, and `auto`, `cuda` or `cpu` |
| `--count-line x1,y1,x2,y2` | Adds a counting line. You can use more than one |
| `--expect-direction in\|out` | Alerts on anything crossing the other way |
| `--zone x1,y1,...`, `--dwell S` | Adds a zone, and reports vehicles that stay longer than S seconds |
| `--heatmap` | Saves a heatmap |
| `--export-csv`, `--export-db PATH` | Saves tracks and events to CSV or SQLite |
| `--record-events DIR` | Saves a short clip of each event |
| `--output`, `-o` | Saves the annotated video |
| `--classes`, `--preset` | Picks what to detect. Classes outside COCO switch to YOLO-World |

## Run the dashboard in Docker

```bash
docker build -t flowcount . && docker run -p 7860:7860 flowcount
```

This serves the test scene with no GPU or model weights. The same image works on Hugging Face Spaces if you create a Docker Space and push this repo to it.

## Development

```bash
pip install -e ".[web,demo,dev]"
pytest
ruff check . && ruff format --check .
```

The tests take a few seconds and don't need torch.

Next I'd like to add real speeds in km/h using camera calibration, let you draw the lines and zones in the browser, and fine-tune YOLO11 on a traffic dataset.

MIT license.
