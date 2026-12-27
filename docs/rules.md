# Every number and rule

This page lists everything that is built into FlowCount. The settings you can change are in
[config.yaml](../config.yaml), with their defaults. The numbers below are fixed in the code.
`tests/test_docs.py` compares them with the code, and fails if one is missing here.

[DESIGN.md](DESIGN.md) explains the ideas behind them.

Except for the [speeds in km/h](#speeds), distances and speeds are fractions of the vehicle's own box.
So near and far vehicles are treated the same, and so are small and large videos.

## What it looks for

- Without `--classes` or `--preset`, FlowCount looks for cars, trucks, buses, motorcycles,
  bicycles and people. A model you trained yourself looks for everything it knows.
- `--preset` uses one of the lists in `presets.py`. All except `traffic` have names that
  YOLO11 doesn't know, so they use YOLO-World. `none` looks for everything the model knows.
- If you ask an official YOLO model for something it doesn't know, YOLO-World is used
  instead. A model is official if its file is called like one, for example `yolo11n.pt`, or like
  an export of one, for example `yolo11n.onnx` or `yolo11n_openvino_model`. A model with "world" in
  its name is taken for YOLO-World.
- If a name is almost the same as one the model knows, such as "cars", you get an error instead
  (`SIMILAR_NAME`).
- YOLO-World reads names as text. Some short names are sent as a longer description, such as
  "pen for writing" for `pen` (`WORLD_CLASS_PROMPTS` in `detector.py`). It can find one object
  under several names, so if boxes overlap by more than half (`WORLD_IOU`), only the one with the
  highest confidence is kept.
- An exported model keeps the precision and usually the image size it was exported with.
  `use_half` does nothing for it, and there is a warning if `image_size` can't be used. It is
  tried on a black picture before any file is opened, because a broken one is only noticed then.
  An `.engine` file needs an NVIDIA GPU, and YOLO-World has to be a `.pt` file.

| Name | Value | What it does |
|---|---|---|
| `LOWEST_WORLD_CONFIDENCE` | 0.35 | The lowest confidence used with YOLO-World |
| `WORLD_IOU` | 0.5 | With YOLO-World, boxes that overlap by more than this are one object, also if they have different names |
| `SIMILAR_NAME` | 0.85 | If a name is at least this similar to one the model knows, it is taken for a typo. 1 is the same name |

## Following vehicles

- A person counts as the rider of a bicycle or motorcycle when the middle of their box is over
  it, their head is above it and their feet are on it. If the bike is parked, they are only
  walking past.
- As soon as YOLO sees a bicycle or motorcycle under a person, the frames in which it saw only
  a person no longer count for the type.
- A box doesn't start a new vehicle if it seems to be a second box on one that already has a box in
  this frame. That is the case if the two overlap by at least `SECOND_BOX_IOU` and one lies inside the
  other (`SAME_VEHICLE`).
- Both rules about two boxes on one vehicle, this one and `DOUBLE_BOX_IOU`, are for the types in
  `lookalikes` (cars, trucks and buses) and for bicycles and motorcycles.
- A vehicle is counted under the type it has when it crosses the line. The type can still
  change after that.

| Name | Value | What it does |
|---|---|---|
| `DOUBLE_BOX_IOU` | 0.7 | Two boxes that overlap more than this are one vehicle. The one with the higher confidence is used |
| `SECOND_BOX_IOU` | 0.3 | If one of the two lies inside the other, this much overlap is enough to keep the second one from starting a new vehicle |
| `SAME_VEHICLE` | 0.8 | One box lies inside another if at least this much of it does |
| `NEWBORN_GROW` | 0.3 | How much both boxes are grown on each side when a vehicle has been detected only once, for every frame since YOLO last ran. With `--detect-every 3` that is 0.9 |
| `RIDER_INSIDE` | 0.7 | If YOLO finds only the rider or only the bike, this much of that box has to be inside the box around both |
| `FEET_BELOW_BIKE` | 0.1 | How far a rider's feet may be below the box of the bike |
| `PARKED_AFTER` | 30 | A bike is parked if nobody was on it this many detections ago, and it was in the same place |
| `PARKED_WITHIN` | 0.1 | How far the bike may have moved since then, as a fraction of its size |
| `DETECTION_ERROR` | 0.03 | How far off a detected box usually is |
| `SPEED_CHANGE` | 0.02 | How much a speed usually changes in one frame |
| `UNKNOWN_SPEED` | 0.5 | How fast something may be that was detected only once |
| `MAX_LIVE_DETECT_EVERY` | 3 | With `--live`, YOLO runs at least on every third frame |
| `TIMED_RUNS` | 3 | Runs of YOLO that are timed for this. The first run is slower and isn't timed |

## Lines

- A wrong-way driver is counted like any other vehicle, and reported as well.
- A line that is drawn while a camera runs counts only what crosses it from then on.

| Name | Value | What it does |
|---|---|---|
| `LINE_MARGIN` | 0.1 | How far past the line counts as crossed |
| `SAME_PLACE` | 0.5 | A vehicle hasn't moved while this much of its box is where it was. Two boxes are in the same place if this much of one is inside the other |
| `FARTHER_AWAY` | 0.25 | A vehicle has also moved if its box has less than this share of its former area |
| `FORGET_AFTER_FRAMES` | 300 | Frames until a line forgets a vehicle that is no longer detected. If `max_age` is longer, that counts |

## Proposed lines

These are for `--learn-layout`.

- Nothing is counted meanwhile, unless you also use `--layout`, `--count-line` or `--zone`.
- People are left out, and so are positions in frames where a vehicle wasn't detected. A path
  begins where the vehicle was first detected.
- There are two lines at most, and their directions are more than 90 degrees apart. A line is
  named up, right, down or left, whichever is nearest to the way the vehicles drive.
- Each vehicle counts for one line only, however often it crosses it.
- The file and its picture must not exist yet, so that no drawn layout is lost.

| Name | Value | What it does |
|---|---|---|
| `PATH_STEP` | 0.5 | A path gets a new point when the vehicle has moved this far |
| `PLACES_TRIED` | 200 | Places where a line is tried, or up to twice as many |
| `WIDEST_GAP` | 2.5 | A line ends where the next path is farther away than this |
| `REACH_BEYOND` | 1 | How far it goes on behind the last path, but at most to the middle between that and the next one |
| `FEWEST_VEHICLES` | 5 | There is no line for fewer vehicles than this |
| `MOST_VEHICLES` | 2000 | After this many vehicles, no new ones are added |

## Zones

- In a zone, a person and a vehicle are never taken for each other. A driver who gets out of a
  parked truck is a second visit.
- If YOLO draws several boxes on one parked vehicle, its visit ends when the last of them has
  left. For that, one of the boxes has to lie inside another one by `SAME_VEHICLE`, or by `SAME_PLACE`
  if it's a truck or a bus.
- Vehicles that are still in a zone when the video ends get a `zone_exit`, too.
- In the CSV and the database, a `zone_exit` has the time when the vehicle was last seen. The
  list in the dashboard shows when it was noticed, which can be some seconds later.

| Name | Value | What it does |
|---|---|---|
| `EXIT_MARGIN` | 0.1 | How far outside a zone counts as left |
| `LONGEST_HIDDEN_S` | 10 | Seconds a standing vehicle may be hidden without ending its visit. If it had stood for less than that, it may be hidden for as long as it had stood |
| `CLOCK_WAS_SET_S` | 3600 | If more seconds than this pass between two frames, the computer's clock was changed. That gap isn't added to any stay, and a step back isn't either |

## Speeds

These are for zones with a `length`. Such a zone needs four corners, in order around it and without a dent.

- It is the length in the direction in which vehicles drive. That is the direction in which all vehicles
  that have left the zone so far have moved more, taken together.
- People get no speed.
- Only frames in which YOLO found the vehicle inside the zone count. If its number changes in the zone,
  its speed is worked out from the places it had with the first one.
- Frames in which the box touches the left, right or lower edge of the picture don't count (`CUT_OFF`).
- A vehicle that has to wait in the zone can get a speed of 0, and that counts for the average, too.
- The speed stays on the vehicle's label until it is out of view, but not if its number has changed.
- The average is over all vehicles since the start, and each counts the same. A zone that has one shows it
  instead of the longest stay, except during an alert.
- Speeds are rounded to 1 km/h in the picture and to 0.1 km/h in the files.

| Name | Value | What it does |
|---|---|---|
| `SEEN_ON` | 0.5 | A vehicle only gets a speed if it was seen on at least this share of the zone's length |
| `MOST_PLACES` | 300 | If a vehicle was seen in more places than this, every second one is forgotten, so that one that stands there for hours doesn't fill the memory. This can change the speed of a vehicle that waits |
| `CUT_OFF` | 0.01 | A box this close to the edge counts as touching it, as a share of the picture's width |

## Alerts

- A vehicle stands still while at least half of its box is where it was (`SAME_PLACE`). Slow
  traffic isn't stalled.
- When something drives past in front of a vehicle, its box can jump. If it is back within 10
  seconds (`LONGEST_HIDDEN_S`), and within the time it had stood there, it has stood still all
  along.
- Each stay, and each person, is reported once. A stalled vehicle is reported once for its
  place, even if its number changes.
- A `stalled` alert ends when nothing has stood in that place for 10 seconds
  (`LONGEST_HIDDEN_S`), or when the same vehicle is reported in another place. A `congestion`
  alert ends when fewer than three vehicles have stood still for as long. Until then, no other
  vehicle in the zone is reported as stalled.
- If you switch an alert off in the dashboard, or move or remove its zone, it ends at once.
- If the video ends while an alert is on, there is no `_clear` event.
- An alert that `--alert-webhook` can't send in three tries is dropped, and the log says so.
- If the zone has several alerts at once, the picture and the dashboard show the most urgent
  one: `intrusion`, then `stalled`, `congestion`, `debris` and `dwell`.
- The log and the list in the dashboard don't show `dwell_clear` and `intrusion_clear`, because
  the `zone_exit` that comes with them says the same.

| Name | Value | What it does |
|---|---|---|
| `STALLED_AFTER_S` | 10 | Seconds for `--stalled` without a number |
| `INTRUSION_AFTER_S` | 1.5 | Seconds for `--intrusion` without a number |
| `DEBRIS_AFTER_S` | 30 | Seconds for `--debris` without a number |
| `CONGESTION_VEHICLES` | 3 | This many vehicles standing still are a queue |
| `STANDS_AFTER_S` | 3 | Seconds in one place until a vehicle counts as part of a queue |
| `PAUSES_S` | 0, 2, 10 | Seconds before the first, second and third try to send an alert to `--alert-webhook` |
| `TIMEOUT_S` | 5 | Seconds to wait for an answer |
| `MAX_WAITING` | 100 | Alerts that can wait to be sent. More are dropped, and the log says so |
| `LAST_CHANCE_S` | 10 | Seconds at the end for alerts that are still waiting |

## Things on the road

These are for `--debris`.

- What is put down in about the first 30 seconds of a run, with `--debris 30`, belongs to the road.
  The first alert is possible after a little more than twice that time.
- The alert usually comes a little later than after the seconds you chose, with 30 after 28 to about
  40. The road is only compared after every third frame that is used (`NEW_FRAMES`). If vehicles often
  hide the thing, it takes longer. The alert ends about as late after the thing is gone.
- The road inside the box of a vehicle or a person is taken to look as before.
- At least half of a thing has to be in the zone.
- Gaps of up to 4 pixels in a changed place are filled, and spots that don't contain a square of
  `SMALLEST` pixels are left out.
- What covers half of a known thing, or lies at least half inside it, isn't reported again. A thing
  is gone when at least half of its place looks empty again (`SAME_PLACE`).
- If a thing lies there for less than twice the seconds you chose, its end is noticed late, and
  `debris_clear` can say that it lasted up to twice those seconds.

| Name | Value | What it does |
|---|---|---|
| `FRAMES` | 15 | Frames in a picture of the road. They are spread over twice the seconds you chose, and shrunk to a width of 640 pixels (`LOOK_WIDTH`) |
| `NEW_FRAMES` | 3 | New frames until there is a new picture of the road |
| `CHANGED` | 25 | How much red, green or blue has to change, from 0 to 255, before a place looks different |
| `FAINTEST` | 50 | At least half of the thing has to differ from the road by this much |
| `SMALLEST` | 5 | Its smallest width and height, in pixels of the shrunk frame |
| `LARGEST` | 0.05 | A change that covers more than this share of the picture is the light |
| `CLEARER` | 1.25 | Its outline has to be this many times as clear as before. When it is taken away, it is this many times less clear |

## Videos and cameras

- `--input sample` is the clip that comes with FlowCount, unless there is a file with that
  name.
- An `http` address with a known length is treated as a video, any other as a camera.
- If a video or a camera doesn't say its frame rate, or says 1000 or more, 30 is assumed (for
  a webcam, `webcam_fps`). If a video has no times, they are worked out from the frame rate.
- When a camera is lost, the dashboard starts the next round of attempts at once. With `--live`,
  the wait between attempts grows from 0.5 to 10 seconds.
- `--stop-after` goes by the time in a video. For a camera, it is the time since counting began.
- If there is `.m3u8` in the address, the camera sends its video in pieces a few seconds long (HLS).
  FlowCount then shows it at the speed at which it was filmed, 10 to 40 seconds late. The time of a
  frame is when it should have been shown, even if it came later.

| Name | Value | What it does |
|---|---|---|
| `TIMEOUT_MS` | 5000 | Milliseconds to wait for a network camera. With an `http` address, FlowCount first checks whether it is a video file. That can take up to 30 seconds |
| `ATTEMPTS` | 3 | How often a lost camera is opened again before the program reports it. It keeps trying after that |
| `FIRST_WAIT_S` | 0.5 | Seconds before the first of these attempts. The wait doubles each time |
| `LONGEST_WAIT_S` | 10 | With `--live`, the longest wait before the next attempt to read a lost camera, in seconds |
| `HlsSource.TIMEOUT_MS` | 15000 | The same as `TIMEOUT_MS`, for an address with `.m3u8` |
| `REMEMBERED` | 3000 | The last frames of a camera with `.m3u8` that are remembered. After a lost connection, it sends some of them again, and those are skipped |
| `CATCH_UP_SPEED` | 1.5 | When a piece comes late, the video plays up to this much faster until it is on time again |
| `OUT_OF_STEP_S` | 3 | If it is more than this many seconds late, or if this much video is missing, it goes on from there at its normal speed |
| `SILENT_AFTER_S` | 5 | Seconds without a picture until the command line says that the camera is lost. Without `--live`, the attempts to open it again come first |
| `RETRY_WAIT_S` | 0.01 | Until then, seconds the command line waits before it asks for a picture again |
| `LOST_CAMERA_WAIT_S` | 1 | Seconds the command line waits after a round of attempts |
| `ENDED_EARLY` | 0.9 | A video that ends before this share of its length gets a warning |

## A camera that moves

These are for `--stabilize`.

- The first frame of a run is the reference, unless it is black or shows too little (`MIN_PARTS`).
  Every later frame is moved to match it, and what is then missing at the edge is black.
- A frame in which the camera's movement can't be told is moved like the one before.
- A counter goes up by one for every frame in which the reference isn't found, and down by one for
  every other frame. At 300 (`LASTING`), the next frame in which it is found becomes the new
  reference, because the light has changed. At 600 the reference is given up, and the log says so.
- Of the points in one part of the picture, only those are used that are at least 1% as clear as the
  clearest one there. No two are closer than 5 pixels.

| Name | Value | What it does |
|---|---|---|
| `LOOK_WIDTH` | 640 | Pictures are compared at this width. The next four numbers are pixels in such a picture, or parts of it |
| `PARTS_ACROSS` | 8 | Parts of the picture in which points are picked, from left to right |
| `PARTS_DOWN` | 5 | The same from top to bottom |
| `POINTS_PER_PART` | 8 | Points picked in each part, at most |
| `SQUARE` | 31 | Width of the square by which a point is recognized |
| `POINT_ERROR` | 1 | How far a point may be from where the others say it should be |
| `MIN_PARTS` | 10 | The points that agree have to be in this many of the 40 parts. A reference needs at least this many points |
| `LASTING` | 300 | Frames for which the camera has to stay somewhere else until the log says that it has moved |
| `KNOCKED` | 0.03 | How far the middle of the picture has to move for that, as a share of its width |

## Pictures

- A label is left out if it is much wider than its vehicle (`LABEL_TOO_WIDE`), unless the vehicle
  has just been counted or `--show-speed` is on. If its speed in km/h is known, only the name is left out.
- A vehicle's label is also left out where it would cover another label. Vehicles that have just been
  counted get theirs first, and then the nearest ones.
- The label of a line or a zone goes where the fewest counting lines run through it, usually none.
- `--trails` leaves out vehicles that have moved less than half the shorter side of their box.
  Each point of a path is the average of 5 positions.
- The frames per second on the screen are the average of the last 30 frames.
- The heatmap shows the square root of the time. A place with half the heat of the hottest one
  was occupied for a quarter of its time. Each vehicle adds a spot with a radius of 3% of the
  width of the picture. Where the color is full, it covers 75% of the frame behind it.

| Name | Value | What it does |
|---|---|---|
| `COUNTED_FLASH_FRAMES` | 12 | Frames a vehicle stays yellow after it was counted |
| `ALERT_FLASH_FRAMES` | 30 | Frames a line stays red after a wrong-way driver |
| `HISTORY_LENGTH` | 60 | Positions remembered for each vehicle |
| `TRAIL_LENGTH` | 40 | Positions that `--trails` draws |
| `LABEL_TOO_WIDE` | 1.25 | A label that is more than this many times wider than its vehicle is left out |
| `GRID_WIDTH` | 320 | Columns of the grid the heatmap adds up on |
| `BACKGROUND_BRIGHTNESS` | 0.6 | Brightness of the gray frame behind the heatmap. 1 would leave it as it is |
| `FULL_COLOR_HEAT` | 0.625 | Places with at least this heat get the full color. The hottest place has 1 |
| `WIDTH` | 1800 | Pixels in one row of a strip |
| `MIN_WIDTH` | 400 | The same, for a very short video |
| `HEIGHT` | 170 | Height of the traffic in a row, in pixels |
| `MARGIN` | 30 | Height of the space for the ticks above it |
| `STRETCH` | 4 | Pixels per frame, from left to right |
| `MAX_ROWS` | 60 | Rows until a strip is full: 15 minutes at 30 frames a second |
| `MAX_STRIP_ROWS` | 300 | Rows of all lines together, because they go into one picture |

## Saved files

- A CSV file is replaced by the next run that has the same name.
- A video with more than 65 frames a second is saved at a rate with two decimals, because
  MPEG-4 can't store more.
- If another program still holds the database when FlowCount ends, the rows that couldn't be
  saved are lost. FlowCount says so.

| Name | Value | What it does |
|---|---|---|
| `MAX_WIDTH` | 1280 | Event clips are shrunk to this width |
| `MAX_CLIP_S` | 60 | Seconds until a long clip is split |
| `LONGEST_GAP_S` | 5 | A camera outage longer than this is cut from the saved video |
| `SAVE_EVERY` | 50 | Frames between writes to the database. Events are written at once |
| `PATIENCE_S` | 5 | Seconds to wait while another program holds the database. It waits only once, until a save has worked again |
| `GAP_S` | 5 | After this many seconds without a picture, the database notes a gap |
| `PROGRESS_EVERY_S` | 5 | Seconds between progress messages |

## Traffic reports

`flowcount-report` adds up what is in the database.

- A crossing is in the row of the 15 minutes in which it happened, by the clock of your computer. When the
  clocks go back, an hour comes twice.
- Trucks and buses are in one column, because YOLO often takes one for the other.
- A speed belongs to the row in which the vehicle left the zone. The report shows the average.
- The busiest hour begins with a row (at :00, :15, :30 or :45 if rows have 15 minutes) and doesn't go past
  midnight. If two hours
  are equal, it is the first one. If a table has less than an hour of rows, there is none.
- The peak hour factor is the busiest hour divided by four times its busiest 15 minutes
  ([5.9 in this manual](https://www.oregon.gov/odot/Planning/Documents/APMv2_Ch5.pdf)). It is left out if
  rows have another length, if fewer than 59.5 minutes of the hour were seen, or if that isn't known.
- The minutes seen are red on the page if more than 3 seconds are missing. If there was no picture at all, the
  other cells of the row are empty. There are no rows before the first and after the last picture of a day.
- A run from before version 0.9 doesn't say when there was a picture. If a day has such a run, its report has no
  minutes seen, and an outage shows as 0.
- Runs with the same camera address are added up. Each run of a video has a table of its own.

| Name | Value | What it does |
|---|---|---|
| `LONGEST_VIDEO_S` | 100000000 | A time above this many seconds is from a camera and counts from 1970. No video is that long |
| `PORTION` | 10000 | Events that the report reads at once. In between, a running count can save its own events |

## The dashboard

- The chart and the table by type add up all lines. A vehicle that crosses two lines is in them
  twice.
- A sign stays red for 8 seconds after a wrong-way driver.
- The chart of a camera shows at least the last 15 minutes.
- A line or zone has to be in the picture at least partly.
- The lines and zones for a video are saved in a file with its name, and those for a camera in a file with
  its address. Of a long name, only the first 150 bytes are used.
- If YOLO fails on a frame, that frame is skipped. A video then ends with an error message,
  because its counts are incomplete.
- If the computer's clock is set back, crossings are added to the latest column of the chart until
  the clock has caught up.
- In the editor, the arrow keys move a point by 1% of the picture's width, and together with Shift
  by one pixel. A new line or zone is placed lower by 10% of the picture's height for each one that is
  already there. After four, this starts again at the top.
- Without a line there is no chart, unless something was counted before.
- When you stop the dashboard, it waits up to 2 seconds for open pages.

| Name | Value | What it does |
|---|---|---|
| `STREAM_WIDTH` | 1280 | The picture is shrunk to this width for the browser |
| `JPEG_QUALITY` | 80 | The quality of that picture, from 0 to 100 |
| `HEATMAP_EVERY_S` | 2 | Seconds between updates of the heatmap |
| `NO_SIGNAL_AFTER_S` | 5 | Seconds without a frame until the page says that there is no signal |
| `SAMPLE_PAUSE_S` | 5 | Seconds until the sample clip starts again |
| `RETRY_AFTER_S` | 1 | Seconds until the next try after an error |
| `STOP_TIMEOUT_S` | 5 | Seconds it waits for the frame it is working on when you stop it |
| `SAVE_TIMEOUT_S` | 15 | Seconds it then waits for files that are being closed and alerts that are being sent |
| `STATS_EVERY_S` | 0.2 | Seconds between updates of the numbers on the page |
| `CHECK_FOR_PICTURE_S` | 0.02 | Seconds between checks for a new picture to send |
| `EVENTS_KEPT` | 30 | Events in the list |
| `COLUMN_SECONDS` | 5, 10, 30, 60, 300, 600, 1800, 3600 | Possible lengths of a column in the chart. A video gets the first that makes `MAX_VIDEO_COLUMNS` or fewer |
| `MAX_VIDEO_COLUMNS` | 20 | Most columns in the chart of a video, unless it is longer than 20 hours |
| `CAMERA_COLUMN_S` | 60 | The length for a camera |
| `COLUMNS_KEPT` | 60 | Columns in the chart |
| `MAX_NAME_LENGTH` | 100 | Characters in the name of a line or zone |
| `LARGEST_NUMBER` | 1000000 | Coordinates, seconds and meters in a layout have to be smaller than this |
