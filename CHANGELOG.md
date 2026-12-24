# Changelog

What changed in FlowCount, newest first.

## [0.6.0] - 2026-12-24

FlowCount can now also tell you when something is wrong. This comes from the
`safety-guard` branch, which was tested on real footage for the first time, and rewritten
where that was needed.

### Added

- Zones report vehicles that stand still (`--stalled`) and people (`--intrusion`), next to
  long stays (`--dwell`). A queue gets one alert, and not one for each vehicle. You can set
  all three in the dashboard and in a layout file.
- Every alert except a wrong-way driver has an end: another event, for example
  `stalled_clear`, with how long it lasted.
- `--alert-webhook` sends alerts to a web address as JSON.

## [0.5.0] - 2026-12-24

The count is more accurate, results are saved more safely, and the video and the
dashboard look different. The same video gives slightly different totals than with
0.4.0.

### Counting

- A vehicle that waits on the line is counted once. Its box trembles by a pixel or
  two, and it used to be counted in and out again each time.
- A vehicle that YOLO calls a car in one frame and a truck in the next keeps its
  number, and two boxes on one vehicle no longer make two vehicles.
- A bicycle or motorcycle and the person on it are counted as one.
- Fast vehicles are followed from the start. They still count if they cross before the
  tracker is sure of them, or while something hides them.
- A vehicle whose center lands exactly on the line is counted in the right direction.
- Zones go by the point where a vehicle touches the road. A tall truck in the next lane
  no longer counts as inside.
- A parked car stays on the same visit when YOLO loses it for a moment, when something
  drives past in front of it, or when it gets a new number. Whoever is still inside
  at the end gets a `zone_exit`, too.
- `nms_iou` and `min_box_size` are new in `config.yaml`. The first used to depend on the
  YOLO version, the second was hidden in the code. `track_high_thresh` went from 0.5 to
  0.35.

### Added

- A real clip to try everything on: `--input sample`. The dashboard shows it when there
  is no `--input`, and needs no YOLO for it.
- Lines and zones can be drawn in the dashboard. They are saved in a file for each video
  (`traffic.layout.yaml`), which the command line uses as well. `--layout` reads another
  file.
- `--strip`: one picture of everything that crossed a line, to check the count by eye.
- The totals are printed at the end, for each line, direction and type.
- Lines and zones in percent: `--count-line 0,50%,100%,50%`.
- `--record-alerts`: clips of wrong-way drivers and long stays only.
- Models you trained yourself work. FlowCount looks for everything they know.
- The dashboard reads `config.yaml`, takes most options of the command line, exports to
  CSV and SQLite, shows the crossings over time, and says so when the model or the
  camera fails. `--read-only` turns editing off.
- Arrows next to the counts show which way is "in".

### Saving

- `--output` can no longer overwrite the video it is reading.
- `kill`, a closed terminal and Ctrl+C all save everything and print the totals.
- A mistake in an option, a model name or a layout file no longer empties the files of an
  earlier run, and neither does a folder that can't be written to. If the disk is full,
  the totals are still printed, and the command ends with an error.
- A SQLite database keeps runs apart (`run_id`), so counting a video twice doesn't double
  its numbers. Two runs can write to it at the same time, and you can read it while they
  do. Databases from 0.4.0 still work.
- Event clips are named after date and time, and never replace each other.
- A webcam or camera that drops out no longer ends the run.
- Passwords in camera addresses don't appear in messages, files or on the page.

### Changed

- `--live` runs YOLO as often as the computer can manage, instead of always on
  every third frame.
- Without a line of your own, both commands count across the middle of the picture, and
  "in" is downwards. The dashboard used to have a vertical line, with "in" to the
  left.
- The dashboard plays a video once. It used to repeat it and keep adding.
- Saved video and clips from a camera play at real speed.
- Mistakes in `config.yaml` are errors that name the setting. The file is read from the
  folder you start the command from. If there is none, the defaults are used and no
  longer the file in the repository.
- CSV and SQLite: `speed` is called `speed_px_per_frame`, there are new columns for
  `confidence` and `predicted`, and events in CSV have columns for the line or zone, the
  direction and the time stayed.
- `/api/stats` has changed: `counts` has `by_class` instead of `in_by_class` and
  `out_by_class`, and `zones` and `events` are lists of objects.
- `--trajectories` is called `--trails`. Speeds are off, and `--show-speed` turns them on
  (`--no-speed` is gone). `--heatmap` takes a file name, and saves `heatmap.jpg` without
  one.
- The motion filter was written from scratch. The old one followed the reference code of
  SORT closely, which is GPL-3.0 and doesn't fit this project's MIT license. `filterpy`
  is no longer needed.
- The simulated road, `scripts/demo.py` and the `[demo]` extra are gone. The sample clip
  replaces them.

### For developers

- `Zone` is an analyzer for one area and replaces `ZoneManager`. `Layout` holds lines and
  zones.
- In `Pipeline`, `show_trajectory` is called `show_trails`, and `draw_masks` is gone.
  `ProcessResult.stats` is gone, too: `frame_index`, `fps` and `detection_ran` are on the
  result itself.
- `Analyzer.draw()` gets a `Canvas`, which has labels, lines and zones that grow with the
  picture. It replaces `draw_tracks()` and the other drawing functions.
- `HeatmapAccumulator` has lost `decay` and `colormap`. `alpha` is called `strength`, and
  `radius` is a fraction of the width of the picture.
- `mypy` passes and runs in CI, which covers Python 3.10 to 3.14.
- The command line is tested from start to finish. It had no tests before. The numbers in
  `docs/DESIGN.md` and the commands in the README are checked against the code.

## [0.4.0] - 2026-07-15

### Added
- ByteTrack-style two-stage association in the tracker: high-confidence
  detections match first and alone spawn tracks; low-confidence detections
  recover occluded tracks. Confirmed tracks are latched and coast through
  short misses (`output_coast`), and `predict_only(max_coast)` supports
  frame-skipping pipelines.
- Live mode: `Pipeline(detect_every=N)` runs the detector on every Nth frame
  with Kalman coasting in between; `StreamSource` adds RTSP/HTTP cameras with
  reconnect-and-backoff; `LatestFrameGrabber` drops stale frames so inference
  latency stays bounded. Exposed as `--live`, `--detect-every`, `--imgsz`,
  and `--device` on the CLI and dashboard.
- Dashboard upgrades: accumulated event history (crossings no longer lost
  between WebSocket pushes), async model warmup with an explicit "warming"
  state, sequence-gated MJPEG (no duplicate frames), source-paced engine FPS,
  and a `/healthz` endpoint.
- Wrong-way detection: `LineCrossingCounter(expected_direction=...)` emits
  `wrong_way` events and flashes the line red; the synthetic scene includes a
  wrong-way driver so demos show it firing.
- Packaging: the package is now `flowcount` with `pip install -e .`, extras
  (`[yolo]`, `[web]`, `[demo]`, `[dev]`), and `flowcount` / `flowcount-web`
  console scripts.
- Engineering: ruff lint+format, GitHub Actions CI (tests on 3.10–3.12,
  torch-free), pre-commit hooks, a Hugging-Face-Spaces-ready Dockerfile, a
  benchmark harness (`scripts/bench.py`), and `docs/benchmarks.md`.

### Changed
- Default detection model is YOLO11n (`ultralytics>=8.3`); YOLOv8 models
  remain supported. Default CLI preset is now `traffic`.
- Video files drive analytics with media time (`frame / fps`) instead of
  wall-clock time, so dwell and event timestamps no longer depend on
  processing speed. Speed overlays are labeled honestly as px/frame.

### Fixed
- Pausing the CLI no longer consumes (and skips) frames, and the PAUSED
  banner actually renders.
- Line crossings spanning a short detection dropout are counted (5-frame
  grace window).
- `config.yaml` no longer contains decorative knobs: everything left is
  wired, including device, image size, webcam capture settings, and
  `fps_limit`.
- `environment.yml` matches reality by delegating to `pyproject.toml`.

## [0.3.0] - 2026-06-04

### Added
- FastAPI + WebSocket web dashboard: MJPEG live stream, stats panel with
  per-class counts and zone occupancy, and a refreshing activity heatmap,
  all driven by the shared `Pipeline` on a background engine thread.
- Synthetic traffic scene so the dashboard and demo assets run with no
  model, camera, or GPU.
- FlowCount product narrative: traffic-analytics framing, `traffic` class
  preset, README demo GIF and heatmap generated by `scripts/demo.py`.

## [0.2.0] - 2026-06-04

### Added
- Analytics subpackage: line-crossing counter with per-class in/out buckets,
  polygon zones with occupancy and dwell events, activity heatmap
  accumulator, event-triggered clip recorder, and CSV/SQLite exporters — all
  consuming a shared `FrameContext` and emitting `Event` objects through
  `AnalyticsManager`.
- CLI flags for analytics: `--count-line`, `--zone`, `--dwell`, `--heatmap`,
  `--export-csv`, `--export-db`, `--record-events`.

## [0.1.0] - 2026-06-04

### Added
- Package layout with lazy exports, structured logging, and a typed
  `config.yaml` loader.
- Reusable `Pipeline` (`process_frame -> ProcessResult`) shared by every
  frontend; `main.py` reduced to a thin CLI driver.
- Test suite (48 tests at the time) running without any ML dependencies.
