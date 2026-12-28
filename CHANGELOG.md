# Changelog

## 0.9.2 - 2026-12-28

### New

- `scripts/train.py` trains YOLO11 further with pictures from traffic cameras. [This page](docs/training.md)
  says how long it takes, how to check the result, and what came out of a small trial.

### Changed

- The example of a traffic report says that its camera can be turned and zoomed, and what to do then.
- The [troubleshooting page](docs/troubleshooting.md#it-is-slow) has the PyTorch command for cards of the RTX 50
  series.

## 0.9.1 - 2026-12-27

FlowCount counts the same as before. The code is easier to read.

### Fixed

- The `flowcount` command didn't scale lines and zones that were drawn in the dashboard when the video had
  another size, for example before a camera was set to a higher resolution. So they were in the wrong place.
- If a camera was counted with version 0.8 and with 0.9 on one day, the traffic report could show too few
  minutes seen for that day. Now it leaves them out, because version 0.8 didn't record them.

### Changed

- About 60 places in the code are written in a simpler way: one step per line, no checks for cases that can't
  happen, and no needless comments.
- In your own Python code, `Pipeline(detect_every=0)` is an error now. Before, it meant 1.

## 0.9.0 - 2026-12-27

### New

- `flowcount-report runs/camera.db` makes a traffic report from a database: vehicles for every 15 minutes, by
  line and by type, their average speed, and the busiest hour. It is printed as a table. `--html` saves it as a
  page to print, and `--csv` for Excel. [Examples](docs/examples.md#traffic-reports). It is a new command, so
  run `pip install -e ".[yolo,web]"` once more after an update.
- The database of `--export-db` has a new table, `watched`. It records when there was a picture, so that a lost
  camera doesn't look like less traffic. Older databases still work, but don't have it.
- [One vehicle, from the video to the count](docs/one-vehicle.md#its-speed) now also follows a car through the
  code that measures its speed.

### Fixed

- When the sun is low, a car could be counted twice, because YOLO drew one box around it and another one
  around the car and its shadow. On a highway in the morning, this added
  [14%](docs/benchmarks.md#with-a-low-sun) to the count for one direction. In the dark, some of the cars that
  were counted twice because of their taillights now count once, too.

### Changed

- `examples/sr57_speeds.yaml` is now `examples/sr57.yaml` and also has counting lines.

## 0.8.0 - 2026-12-25

FlowCount can measure how fast vehicles drive.

### New

- Give a zone with four corners its real length in meters, with `--length`, in the layout file or in the
  dashboard. Then the vehicles that drive through it get a speed in km/h: in the picture, in the list of
  events and as `speed_kmh` in the saved files. The zone shows the average.
- On a street with loop detectors, the speeds were 4% too low on average, and 90% of them were at most 9%
  off. `scripts/evaluate_speed.py` repeats this [measurement](docs/benchmarks.md#speeds-in-kmh).

### Changed

- The events file of `--export-csv` has a new last column, `speed_kmh`.
- When the video of a camera on the web (`.m3u8`) catches up after a pause, its frames now get the times at
  which they should have been shown, and not the times at which they were.
- Most pictures in the README are now moving pictures of real traffic. The A1 has moved to
  [more examples](docs/examples.md#count-both-directions-of-a-highway).

### Fixed

- With `--no-display`, a little memory was never freed for each counted vehicle.

## 0.7.1 - 2026-12-25

FlowCount counts the same as before. This version is about counting in the dark, and about how well it
counts.

### New

- `examples/night.yaml` has settings for dark roads. On two of them, FlowCount missed 93 instead of 164 of
  341 vehicles.
- [One vehicle, from the video to the count](docs/one-vehicle.md) follows a car in the sample clip through
  the code.
- The [measurements](docs/benchmarks.md) compare FlowCount with the trackers of Ultralytics, and the
  default model with larger ones.
- `scripts/evaluate.py` has `--tracker` and `--confidence` for this. The files with YOLO's boxes got new
  names, so the first run takes long again.

### Fixed

- The measurements said that most of the missed vehicles were too fast and blurred. The real reason is a
  hedge or a fence that hides part of them.
- A camera with a very long web address stopped FlowCount with "File name too long".
- A layout was refused with "two lines are called 'line1'" if one line had no name and another one was
  called `line1`, but with extra spaces.

## 0.7.0 - 2026-12-24

FlowCount can count traffic from live cameras on the web, and there are many more examples.

### New

- [Live cameras](docs/live-cameras.md): commands for public cameras in the United States and Norway,
  and how to find others.
- Examples that aren't highways: a roundabout, a herd of bison, the entrance of a national park, a plane
  and a boat. The clip of the roundabout is in [examples](examples/README.md).
- `--stop-after SECONDS`, for example to count for ten minutes with a camera.

### Changed

- While `--learn-layout` watches the traffic, nothing is counted unless you give a line or zone.

### Fixed

- Many cameras on the web send their video in pieces (HLS, with `.m3u8` in the address). FlowCount took
  them for lost while it waited for the next piece. It opened them again every few seconds, got the
  same seconds a second time and counted their vehicles again. It now plays such a video at the
  speed at which it was filmed, and after a lost connection it skips what it has already seen.
- A counting line could run through the label of another one.

## 0.6.0 - 2026-12-24

FlowCount can now also tell you when something is wrong: a vehicle that has stopped, a person or a
thing on the road, or a queue.

### New

- Zones report vehicles that stand still (`--stalled`), people (`--intrusion`) and things that lie on
  the road (`--debris`), next to long stays (`--dwell`). A queue gets one alert.
- When an alert is over, there is an event for that, too, such as `stalled_clear`.
- `--alert-webhook` sends alerts to a web address as JSON.
- `--learn-layout` proposes a counting line for each direction, from where vehicles drive.
- `--stabilize` keeps the picture still when the camera sways in the wind or gets knocked.
- Models that YOLO has exported work: OpenVINO, ONNX and TensorRT. With OpenVINO, YOLO11n needs
  less than half the time on an Intel processor. TensorRT hasn't been tested.
- Notes and a Dockerfile for the NVIDIA Jetson. Nobody has tried them on one yet.
- `scripts/evaluate.py` measures the counts on labeled traffic, also with one of FlowCount's rules
  switched off or with another number.
- `--version`, and `python -m flowcount`.

### Changed

- The dashboard and the boxes in the video look simpler, and the editor has a field for each
  alert.
- If YOLO fails on a frame of a video, the dashboard skips that frame and says at the end that the
  counts are incomplete. It used to wait there.
- The README is shorter. The long examples, Docker and troubleshooting have pages of their own
  in `docs`, and `docs/rules.md` lists every built-in number and rule.
- `main.py` is gone. Use `flowcount` or `python -m flowcount`.
- A wrong model name gives "no such model". `device` in `config.yaml` has to be `auto`, `cpu` or
  `cuda`, and can't be empty any more.
- In Python, `class_id` is gone from `Detection` and `Track`, `detection_ran` from `ProcessResult`,
  and `classes` from `LineCrossingCounter` and `Zone`. Nothing used them.

## 0.5.0 - 2026-12-24

The count is more accurate, and the video and the dashboard look different. The same video gives
slightly different totals than with 0.4.0.

### Counting

- A vehicle that waits on the line is counted once.
- A vehicle keeps its number when YOLO switches between car and truck, and two boxes on one
  vehicle are counted once.
- A bicycle or motorcycle and its rider are counted as one.
- Fast vehicles are counted even if they cross in their first few frames, or while something
  hides them.
- A vehicle whose center lands exactly on the line is counted in the right direction.
- Zones use the point where a vehicle touches the road, so a tall truck in the next lane is no
  longer inside.
- A parked car keeps its visit when it is hidden for a moment or gets a new number. Vehicles
  that are still inside at the end get a `zone_exit`.

### New

- A real clip to try everything on: `--input sample`. The dashboard shows it without YOLO.
- Lines and zones can be drawn in the dashboard. They are saved in a file for each video, and
  the command line uses them, too. `--layout` reads another file.
- `--strip`: one picture of everything that crossed a line, to check the count by eye.
- The totals for each line, direction and type at the end.
- Lines and zones in percent of the picture.
- `--record-alerts`: clips of alerts only.
- Models you trained yourself.
- The dashboard reads `config.yaml`, exports to CSV and SQLite, shows the crossings over time,
  and says so when the model or the camera fails. `--read-only` turns editing off.

### Changed

- Stopping the program, or a mistake in an option, no longer costs results. `--output` can't
  overwrite the video it is reading.
- The SQLite database keeps runs apart (`run_id`). Databases from 0.4.0 still work.
- Without a line of your own, both commands count across the middle of the picture, and "in" is
  downwards.
- `--live` runs YOLO as often as the computer can manage.
- In the CSV and the database, `speed` is called `speed_px_per_frame`, and there are new columns.
  `/api/stats` has new names, too.
- `--trajectories` is called `--trails`. Speeds are off unless you add `--show-speed`.
  `--heatmap` takes a file name.
- `config.yaml` is read from the folder you start the command from, and mistakes in it are
  errors. New in it are `nms_iou` and `min_box_size`. `track_high_thresh` went from 0.5 to 0.35.
- The motion filter was written from scratch. The old one followed the reference code of SORT
  closely, which is GPL-3.0 and doesn't fit this project's MIT license.
- The simulated road, `scripts/demo.py` and the `[demo]` extra are gone.
- In Python, `Zone` replaces `ZoneManager`, `Layout` holds lines and zones, `Analyzer.draw()`
  gets a `Canvas`, and `show_trajectory` is called `show_trails`.

## 0.4.0 - 2026-07-15

- The tracker matches in two rounds, like ByteTrack: first the boxes YOLO is confident about,
  then the rest. A vehicle stays on screen when YOLO misses it briefly (`output_coast`).
- `--live` and `--detect-every` for slow computers, `--imgsz` and `--device`, and RTSP and HTTP
  cameras that reconnect.
- Wrong-way drivers are reported (`expected_direction`).
- The dashboard no longer loses crossings between updates, loads the model in the background,
  and has `/healthz`.
- FlowCount is a package: `pip install -e .`, with the commands `flowcount` and `flowcount-web`.
- Added ruff, GitHub Actions, pre-commit, a Dockerfile and `scripts/bench.py`.
- The default model is YOLO11n, and the default preset is `traffic`.
- For video files, times come from the video and no longer from the clock.
- Fixed: pausing skipped frames, crossings during a short detection gap were missed, and some
  settings in `config.yaml` did nothing.

## 0.3.0 - 2026-06-04

- Web dashboard with live video, counts, zones and a heatmap.
- A simulated road for trying it without a model or a camera.
- The `traffic` preset.

## 0.2.0 - 2026-06-04

- Counting lines, zones, heatmap, event clips, and export to CSV and SQLite, with the options
  `--count-line`, `--zone`, `--dwell`, `--heatmap`, `--export-csv`, `--export-db` and
  `--record-events`.

## 0.1.0 - 2026-06-04

- First version as a package, with a shared `Pipeline`, a `config.yaml` and 48 tests.
