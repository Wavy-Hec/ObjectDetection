# How FlowCount works

This explains what each part does and why. [A list](#every-number-and-rule) near the end
has every number and rule that is built in.

## What happens to a frame

1. `video_source.py` reads it from a file, a webcam or a network camera.
2. `detector.py` asks YOLO where the vehicles are.
3. `tracker.py` works out which of them it already knows, and gives the new ones a number.
4. `analytics/` checks who crossed a line and who is in a zone.
5. `visualization.py` draws the result on the picture.

`Pipeline` in `pipeline.py` does steps 2 to 5. The command line and the dashboard
both use it, with the same settings (`options.py`), so they count the same way.

The detector can be anything with a `detect(frame)` method. The sample clip uses
that: its boxes were saved beforehand, so the dashboard can show it without YOLO.

## Following vehicles

YOLO looks at every frame on its own. It says where the vehicles are, but not
which is which.

For every vehicle it follows, the tracker predicts where the box should be by now.
Then it pairs the predictions with YOLO's new boxes so that they overlap as much
as possible in total. This is the idea of [SORT](https://arxiv.org/abs/1602.00763).
As in [ByteTrack](https://arxiv.org/abs/2110.06864), it does so in two rounds: first
with the boxes YOLO is sure of, then with the unsure ones, which are often vehicles
half hidden behind something. Only a sure box can start a new vehicle.

The predictions come from a small Kalman filter (`motion.py`). It estimates the
position, size and speed of the box, and how far off that estimate may be. Each new
detection corrects the estimate: a lot if it may be far off, a little if not.

Several things could give one vehicle two numbers, and so two counts:

- YOLO calls it a car in one frame and a truck in the next. Cars, trucks and buses
  are treated as one kind when matching, and so are bicycles and motorcycles. The
  type shown is the one YOLO was surest of, added up over all frames so far.
- YOLO draws two boxes on it, one as a car and one as a truck. Only the surer one is
  used.
- It is a bicycle or a motorcycle, and YOLO draws a second box around the rider. The two
  become one box. From far away YOLO often sees only the rider, so a person can turn into
  a bicycle and keep the number. If YOLO overlooks the rider or the bike for a moment, the
  other one lies inside the box around both, and is taken for a part of it.
- It is so fast that its box doesn't overlap the last one. After one sighting there
  is no speed to predict with, so both boxes are made larger for the second match.
- It passes behind something. On the way there its box gets narrower. From the moment
  it is out of sight, the tracker expects it to keep its size and speed.

What the tracker can't do:

- It goes by position only, not by looks. A vehicle that was hidden for more than 30
  frames comes back with a new number.
- The camera has to stand still.
- Vehicles can be too fast for it. After the first detection their speed isn't known yet,
  and the box still has to overlap the next one. Filmed from the side at 25 frames a
  second, this works for cars up to about 345 km/h and for motorcycles up to about 160.
  With `--detect-every 3` it is 200 and 90 km/h. Filmed along the road, vehicles move
  much less from one frame to the next.

## Counting at a line

A vehicle is counted when the middle of its box is past the line by a tenth of the
box's shorter side (`analytics/line_counter.py`). Boxes tremble by a pixel or two.
Without this margin, a bus waiting on the line would be counted in, out, in, out.

- A vehicle can be counted again on its way back, but only after it has left the line
  behind: its whole box has to be clear of the line, and in another place than when it was
  counted. If something hides part of a waiting vehicle, its box jumps by much more than
  it trembles.
- It is in another place when less than half of its box is where it was (`is_elsewhere` in
  `boxes.py`). A vehicle that drives away from a low camera gets smaller, and its box stays
  inside the old one. So a box with less than a quarter of its former area is in another
  place, too.
- A vehicle is only shown after three detections, and a fast one may have crossed by
  then. So the line goes back to where the vehicle was first detected.
- Driving around the end of a line is not crossing it.

A truck with a trailer can look like two trucks to YOLO for a moment. If that happens
right on the line, it is counted twice.

A vehicle that is parked on the line can be counted many times. When others drive past in
front of it, it gets a new number, or only its front or its rear can be seen for a while.
Draw the line where nobody parks.

## Timing stays in a zone

A vehicle is in a zone when the middle of the lower edge of its box is inside it
(`analytics/zones.py`). That is about where it touches the road. The middle of the
box would be wrong, because a tall truck in the next lane reaches into the zone.

One stay has to count as one visit. Parked vehicles need some extra rules for that:

- A vehicle enters or leaves only when YOLO sees it there. While it is hidden, the tracker
  can only guess where it is.
- To leave, it also has to be in another place than where it stood, by the same rule as for
  lines. When a truck passes in front of a parked car, only the car's roof can be seen, and
  the lower edge of that box may be outside.
- A parked vehicle may be hidden for up to 10 seconds. One that was moving when it was
  last seen has left after `max_age` frames.
- If a vehicle is first seen in the same place as one that is already there, it is taken
  for that vehicle. This happens when the tracker loses a parked car and gives it a new
  number, or when YOLO sees a truck and its trailer as one vehicle at first and as two
  later on.
- In a row of parked cars, each box covers half of the next. So if both can be seen, they
  are taken for one only if one box lies almost entirely inside the other. For trucks and
  buses half is enough, because of the trailers. Vehicles that are found in the same frame
  are always two.

## Which lines are used

1. `--layout`, `--count-line` and `--zone`, all together, if any of them is given.
2. Otherwise, what was drawn for this video in the dashboard. For `traffic.mp4` that
   is `traffic.layout.yaml`, in the folder you start the command from. The folder of the
   video doesn't matter, so `monday/cam1.mp4` and `tuesday/cam1.mp4` use the same file.
   For a camera the file is named after its address.
3. Otherwise, one line across the middle of the picture. The sample clip has its own lines.

A layout that was drawn on a picture of another size is stretched to fit.

## Skipping frames

`--detect-every 3` runs YOLO on every third frame. In between, the tracker moves the
boxes along at their last speed. This is faster and misses more, because a fast car
can be gone before it has been detected three times.

`--live` is for cameras. A second thread reads the camera all the time and keeps only
the newest frame, so a slow computer skips frames instead of falling behind. It also
times YOLO at the start, and then runs it on every frame, every second or every third,
whatever the computer can keep up with.

## Time

For a video, times come from the file, because phones and screen recorders don't film
at an even rate. For a camera, times are clock time. Saved video follows these times:
frames are repeated or left out so that it plays at the speed it happened.

Speeds are in pixels per frame. For km/h, FlowCount would have to know how large the
road is in the picture.

## The dashboard

`web/server.py` counts on one background thread. After every frame it publishes the
picture and the numbers, and web requests read only what was published last. Slow
viewers can't hold up the counting.

- For a camera, new lines are used from the next frame on. Lines and zones that weren't
  moved keep their count. A video is counted again from its first frame, and what was
  exported of the unfinished run is removed.
- A video plays once. The sample clip starts again from zero.
- If the model can't be loaded, the camera is silent or the video has ended, the page
  says so.
- The server only answers to `localhost` and `127.0.0.1`. Otherwise a website you
  visit could read your camera through your own browser. With `--host 0.0.0.0` it
  answers to any name, so that others in your network can open it.

There is no login.

## Saving

- The model is loaded before any file is opened, so a typo in its name doesn't empty
  the results of the last run.
- Ctrl+C, `kill` and a closed terminal all finish the files and print the totals. A second
  Ctrl+C doesn't interrupt that, a third one does. On Windows, only Ctrl+C works.
- If you start FlowCount with `nohup`, it goes on when the terminal is closed.
- Events are written to disk as they happen.
- In the SQLite database every row has the `run_id` of its run.
- Clips are named after the time and the event, and never replace each other.

## Every number and rule

`tests/test_docs.py` compares these tables with the code, and fails if a number is
missing here. It can only check numbers that have a name in the code. The others are
under "Other rules".

### Settings

These can be changed in `config.yaml`, and five of them also on the command line.

| Setting | Default | What it does |
|---|---|---|
| `confidence_threshold` | 0.2 | Boxes YOLO is less sure of are ignored |
| `image_size` | 640 | The picture is shrunk to this many pixels for YOLO |
| `min_box_size` | 20 | Boxes narrower or lower than this are ignored. In pixels of a 1280x720 picture, and in proportion for other sizes |
| `nms_iou` | 0.5 | Of two boxes of one class that overlap more than this, the surer one stays |
| `track_high_thresh` | 0.35 | How sure YOLO must be to start a new vehicle |
| `track_low_thresh` | 0.1 | Boxes below this are not even used to keep a vehicle going |
| `iou_threshold` | 0.3 | Overlap needed between a box and a prediction |
| `min_hits` | 3 | Detections before a vehicle is shown and counted |
| `max_age` | 30 | Frames until a vehicle that nobody sees is forgotten |
| `output_coast` | 1 | Missed detections during which a vehicle is still shown |
| `clip_seconds_before` | 2 | Seconds an event clip shows before the event |
| `clip_seconds_after` | 3 | Seconds it shows after the event |
| `webcam_width` | 1280 | Width of the picture that a webcam is asked for |
| `webcam_height` | 720 | Its height |
| `webcam_fps` | 30 | Its frames per second |

With `class_aware: false`, a box can also be matched to a vehicle of another kind.
`lookalikes` are the types that count as one kind: car, truck and bus.

### Fixed numbers that affect the count

Distances and speeds are fractions of the vehicle's own box. So near and far vehicles
are treated the same, and so are small and large videos.

| Name | Value | What it does |
|---|---|---|
| `DOUBLE_BOX_IOU` | 0.7 | Two boxes of cars, trucks or buses that overlap more than this are one vehicle. The same goes for bicycles and motorcycles |
| `FEET_BELOW_BIKE` | 0.1 | How far a rider's feet may be below the box of the bike |
| `PARKED_AFTER` | 30 | A bike is parked if nobody was on it this many detections ago, and it was in the same place, to within a tenth of its size |
| `RIDER_INSIDE` | 0.7 | If YOLO sees only the rider or only the bike, this much of that box has to be inside the box around both |
| `NEWBORN_GROW` | 0.3 | How much both boxes are grown on each side for the second match, for every frame since YOLO last looked. With `--detect-every 3` that is 0.9 |
| `DETECTION_ERROR` | 0.03 | How far off a detected box usually is |
| `SPEED_CHANGE` | 0.02 | How much a speed usually changes in one frame |
| `UNKNOWN_SPEED` | 0.5 | How fast something may be that was seen only once |
| `LINE_MARGIN` | 0.1 | How far past the line counts as crossed |
| `FORGET_AFTER_FRAMES` | 300 | Frames until a line forgets a vehicle it no longer sees. If `max_age` is longer, that counts |
| `EXIT_MARGIN` | 0.1 | How far outside a zone counts as left |
| `SAME_PLACE` | 0.5 | A vehicle hasn't moved while this much of its box is where it was. Two boxes are in the same place if this much of one is inside the other |
| `FARTHER_AWAY` | 0.25 | A vehicle has also moved if its box has less than this share of its former area |
| `SAME_VEHICLE` | 0.8 | Two vehicles in a zone that can both be seen are one only if this much of one box is inside the other. For trucks and buses `SAME_PLACE` is enough |
| `LONGEST_HIDDEN_S` | 10 | Seconds a standing vehicle may be hidden without ending its visit. If it had stood for less than that, it may be hidden for as long as it stood |
| `CLOCK_WAS_SET_S` | 3600 | More seconds than this between two frames don't count as a stay: somebody has set the computer's clock |
| `MAX_LIVE_DETECT_EVERY` | 3 | With `--live`, YOLO runs at least on every third frame |
| `DEFAULT_WORLD_CONFIDENCE` | 0.35 | The lowest confidence used with YOLO-World |

### Fixed numbers for cameras, pictures and files

| Name | Value | What it does |
|---|---|---|
| `TIMEOUT_MS` | 5000 | Milliseconds to wait for a network camera. With an `http` address, FlowCount first checks whether it is a video file. That can take up to 30 seconds |
| `ATTEMPTS` | 3 | How often a lost camera is opened again before the program reports it. It keeps trying after that |
| `FIRST_WAIT_S` | 0.5 | Seconds before the first of these attempts. The wait doubles each time |
| `COUNTED_FLASH_FRAMES` | 12 | Frames a vehicle stays yellow after it was counted |
| `ALERT_FLASH_FRAMES` | 30 | Frames a line stays red after a wrong-way driver |
| `HISTORY_LENGTH` | 60 | Positions remembered for each vehicle. `--trails` draws the last 40 |
| `GRID_WIDTH` | 320 | Columns of the grid the heatmap adds up on |
| `WIDTH` | 1800 | Pixels in one row of a strip |
| `MIN_WIDTH` | 400 | The same, for a very short video |
| `HEIGHT` | 170 | Height of the traffic in a row, in pixels |
| `MARGIN` | 30 | Height of the space for the ticks above it |
| `STRETCH` | 4 | Pixels per frame, from left to right |
| `MAX_ROWS` | 60 | Rows until a strip is full: 15 minutes at 30 frames a second |
| `MAX_WIDTH` | 1280 | Event clips are shrunk to this width |
| `MAX_CLIP_S` | 60 | Seconds until a long clip is split |
| `LONGEST_GAP_S` | 5 | A camera outage longer than this is cut from the saved video |
| `SAVE_EVERY` | 50 | Frames between writes to the database. Events are written at once |
| `PATIENCE_S` | 5 | Seconds to wait while another program holds the database. It waits only once, until a save has worked again |
| `PROGRESS_EVERY_S` | 5 | Seconds between progress messages |

After a round of attempts, the command line waits a second before the next one, and the
dashboard starts it at once. With `--live`, the pause grows from 0.5 to 10 seconds.

### Fixed numbers in the dashboard

| Name | Value | What it does |
|---|---|---|
| `STREAM_WIDTH` | 1280 | The picture is shrunk to this width for the browser |
| `JPEG_QUALITY` | 80 | The quality of that picture, from 0 to 100 |
| `HEATMAP_EVERY_S` | 2 | Seconds between updates of the heatmap |
| `NO_SIGNAL_AFTER_S` | 5 | Seconds without a frame until the page says that the camera is silent |
| `SAMPLE_PAUSE_S` | 5 | Seconds until the sample clip starts again |
| `EVENTS_KEPT` | 30 | Events in the list |
| `COLUMN_SECONDS` | 5, 10, 30, 60, 300, 600, 1800, 3600 | Possible lengths of a column in the chart. A video gets the first that makes 20 columns or fewer |
| `CAMERA_COLUMN_S` | 60 | The length for a camera |
| `COLUMNS_KEPT` | 60 | Columns in the chart |

A sign on the page stays red for 8 seconds after a wrong-way driver. The chart of a camera
shows at least the last 15 minutes.

### Other rules

- `--input sample` is the clip that comes with FlowCount, unless there is a file with
  that name.
- Without `--classes` or `--preset`, FlowCount looks for cars, trucks, buses,
  motorcycles, bicycles and people. A model you trained yourself looks for everything
  it knows.
- `--preset` uses one of the lists in `presets.py`. All except `traffic` have names that
  YOLO11 doesn't know, so they use YOLO-World. `none` looks for everything the model knows.
- If you ask an official YOLO model for something it doesn't know, YOLO-World is used
  instead. If the name is at least 85% the same as one it knows ("cars"), you get an error.
  A model is official if its file is called like one, for example `yolo11n.pt`.
- YOLO-World reads names as text. Some short names are sent as a longer description,
  such as "pen for writing" for `pen` (`WORLD_CLASS_PROMPTS` in `detector.py`). It
  often finds one object under several names, so of boxes that overlap by more than
  half only the surest is kept.
- Unknown names in `config.yaml` or a layout file are errors.
- A person counts as the rider of a bicycle or motorcycle when the middle of their box is
  over it, their head is above it and their feet are on it. If the bike is parked, they are
  only walking past.
- A strip shows at most 300 rows for all lines together.
- The heatmap shows the square root of the time. A place with half the heat of the hottest
  one was occupied for a quarter of its time. Each vehicle adds a spot with a radius of 3%
  of the width of the picture.
- An `http` address with a known length is treated as a video, any other as a camera.
- If a video or a camera doesn't say its frame rate, or says 1000 or more, 30 is assumed
  (for a webcam, `webcam_fps`). If a video has no times, they are worked out from the
  frame rate.
- A video that ends before 90% of its length gets a warning.
- As soon as YOLO sees a bicycle or motorcycle under a person, the frames in which it saw
  only a person no longer count for the type.
- A vehicle is counted under the type it has when it crosses the line. The type can still
  change after that.
- A line that is drawn while a camera runs counts only what vehicles do from then on.
- A wrong-way driver is counted like any other vehicle, and reported as well.
- In a zone, a person and a vehicle are never taken for each other. Somebody who gets out
  of a parked truck is a second visit.
- If YOLO draws several boxes on one parked vehicle, its visit ends when the last of them
  has left.
- In the CSV and the database, a `zone_exit` has the time at which the vehicle was last seen.
  The list on the dashboard shows when it was noticed, which can be some seconds later.
- A vehicle that stays too long is reported once per visit.
- A label is left out if it is wider than 1.25 times the vehicle, unless the vehicle has
  just been counted or `--show-speed` is on.
- Whoever is still in a zone when the video ends gets a `zone_exit` event, too.
- In the dashboard, the chart and the table by type add up all lines. A vehicle that
  crosses two lines is in them twice.
- A line or zone has to be in the picture at least partly. Its name can have 100 characters.
- A CSV file is replaced by the next run that has the same name.
- If another program still holds the database when FlowCount ends, the rows that couldn't
  be saved are lost. FlowCount says so.
- A video with more than 65 frames a second is saved at a rate with two decimals. MPEG-4
  can't store more.
- If YOLO fails, a video in the dashboard waits at that frame and tries again every second.
  A camera goes on with the next frame.
- `--trails` leaves out vehicles that have moved less than half the shorter side of their
  box. Each point of a path is the average of 5 positions.
- The frames per second on the screen are the average of the last 30 frames.

## Tests

The tests need no camera and no network, and YOLO doesn't have to be installed. Most
use small videos made on the spot, with a detector that finds bright rectangles. The
sample clip is counted with YOLO's saved boxes, and the result has to be what a person
counted.
