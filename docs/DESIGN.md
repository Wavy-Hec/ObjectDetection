# How FlowCount works

This explains what each part does and why. Every fixed number and rule is listed in
[rules.md](rules.md).

## What happens to a frame

1. `video_source.py` reads it from a file, a webcam or a network camera.
2. `detector.py` asks YOLO where the vehicles are.
3. `tracker.py` works out which of them it already knows, and gives the new ones a number.
4. `analytics/` checks which vehicles crossed a line, which are in a zone, and how fast they are there.
5. `visualization.py` draws the result on the picture.

`Pipeline` in `pipeline.py` does steps 2 to 5. The command line and the dashboard both use
it, with the same settings (`options.py`), so they count the same way.
[One vehicle, from the video to the count](one-vehicle.md) shows these steps with real numbers.

The detector can be anything with a `detect(frame)` method. The sample clip uses that: its
boxes were saved beforehand, so the dashboard can show it without YOLO.

## Following vehicles

YOLO looks at every frame on its own. It says where the vehicles are, but not which is
which. That is the tracker's job (`tracker.py`).

For every vehicle, the tracker predicts where its box should be by now. Then it pairs the
predictions with YOLO's new boxes so that they overlap as much as possible in total. This is
the idea of [SORT](https://arxiv.org/abs/1602.00763). As in
[ByteTrack](https://arxiv.org/abs/2110.06864), it does this in two rounds: first with the
boxes that have a high confidence, then with the others, which are often vehicles that are
partly hidden. Only a box with a high confidence can start a new vehicle.

The predictions come from a small Kalman filter (`motion.py`). It estimates the position,
size and speed of the box, and how uncertain that estimate is. Each new detection corrects
it: a lot if it is uncertain, a little if not. For that, the filter has to know how exact YOLO is.
On the [labeled recordings](benchmarks.md#on-labeled-traffic), the middle of a detected box is
usually off by 3 to 4% of its size, and its width and height by 5 to 7%. The filter uses 3% for all
of them. Twice as much makes little difference.

Several things could give one vehicle two numbers, and so two counts:

- YOLO calls it a car in one frame and a truck in the next. Cars, trucks and buses are
  treated as one kind when matching, and so are bicycles and motorcycles. The type shown is
  the one with the highest total confidence over all frames so far.
- YOLO draws two boxes on it, one as a car and one as a truck. Only the one with the higher
  confidence is used.
- The sun is low, and YOLO draws one box around the car and another one around the car and its
  shadow. These two overlap less, but one lies inside the other. The tracker goes on with the one that fits
  its prediction better, and the other one doesn't start a new vehicle.
  ([Without this](benchmarks.md#with-a-low-sun), it counted 14% more in one direction of a highway.) Two cars
  that already have numbers keep them when one of them drives past the other.
- It is a bicycle or a motorcycle, and YOLO draws a second box around the rider. The two
  become one box. From far away YOLO often finds only the rider, so a person can turn into a
  bicycle and keep the number. If YOLO misses the rider or the bike for a moment, the other
  one lies inside the box around both, and is taken for a part of it.
- It is so fast that its box doesn't overlap the last one. After one detection there is no
  speed to predict with, so both boxes are made larger for the next match.
- It is hidden for a moment. Just before that, its box gets narrower. From the moment it is
  out of sight, the tracker expects it to keep its size and speed.

That is why FlowCount has a tracker of its own. ByteTrack, BoT-SORT and the default tracker of
Ultralytics [miss more vehicles](benchmarks.md#compared-with-other-trackers), above all when YOLO doesn't
run on every frame.

What the tracker can't do:

- It goes by position only, not by looks. A vehicle that was hidden for more than 30 frames
  comes back with a new number.
- A vehicle that is first seen right behind or in front of another one of a similar size gets no number until
  a fifth of the smaller box is outside the larger one. If it has crossed the line by then, it isn't counted.
- With a low sun and YOLO on every 2nd or 3rd frame, it
  [loses some cars](benchmarks.md#with-a-low-sun), because the box jumps between the car and the car with its
  shadow.
- The camera has to stand still, unless you use [`--stabilize`](#a-camera-that-moves).
- Vehicles can be too fast for it. After the first detection their speed isn't known yet, and
  the box still has to overlap the next one. At 25 frames a second this is no problem for
  cars, even filmed from the side. With `--detect-every 3`, fast motorcycles start to get
  lost.

## Counting at a line

A vehicle is counted when the middle of its box is past the line by a tenth of the box's
shorter side (`analytics/line_counter.py`). Boxes jitter by a pixel or two, even when the
vehicle stands still. Without this margin, a bus waiting on the line would be counted in,
out, in, out.

- A vehicle can be counted again, for example on its way back, but only after its whole box
  is off the line and it is in another place. The second condition is needed because the box
  of a waiting vehicle jumps when something hides part of it.
- It is in another place when less than half of its box is where it was (`is_elsewhere` in
  `boxes.py`), or when the box has less than a quarter of its former area. The second case is
  a vehicle driving away from a low camera: it gets smaller, but its box stays inside the
  old one.
- A vehicle is only shown after three detections, and a fast one may have crossed by then. So
  the line goes back to where the vehicle was first detected.
- Driving around the end of a line is not crossing it.

A truck with a trailer can look like two trucks to YOLO for a moment. If that happens right on
the line, it is counted twice.

A vehicle that is parked on the line can be counted many times. When others drive past in
front of it, it gets a new number, or only its front or its rear can be seen for a while. Draw
the line where nobody parks.

## Proposing lines

With `--learn-layout`, FlowCount remembers the path of every vehicle and proposes a line for each
direction at the end (`learning.py`):

1. It puts a line at 200 to 400 places on these paths, at right angles to the way the vehicles
   there drive.
2. Every crossing in that direction is a plus, and every crossing in the other direction a minus.
   The line is cut to the part where the sum is highest.
3. The line that most vehicles cross wins, less one for each crossing in the other direction. If
   several are equal, it is the one where the vehicles were followed longest before and after it.
4. The second line is found in the same way, but for traffic in the other direction. Vehicles that
   already cross the first line don't count for it.

So there is no rule for what a good place looks like. Where YOLO finds vehicles late or the
tracker loses them, fewer paths cross. Where a line reaches into the other side of the road, some
vehicles cross it the wrong way.

It proposes two lines at most, so at a crossroads you have to draw the others. It only knows the
traffic it has seen, and not what a sidewalk or a parking space is. So look at the picture before
you use the lines.

## Timing stays in a zone

A vehicle is in a zone when the middle of the lower edge of its box is inside
(`analytics/zones.py`). That is about where it touches the road. The middle of the box would
be wrong, because a tall truck in the next lane reaches into the zone.

One stay has to count as one visit. Parked vehicles need some extra rules for that:

- A vehicle enters or leaves only when YOLO detects it there. While it is hidden, the tracker
  can only guess where it is.
- To leave, it also has to be in another place than where it stood, by the same rule as for
  lines. When a truck passes in front of a parked car, YOLO finds only the car's roof, and
  the lower edge of that box may be outside.
- A parked vehicle may be hidden for up to 10 seconds. One that was moving when it was last
  seen has left after `max_age` frames.
- If a new number first appears where a vehicle already is, it is taken for that vehicle. This
  happens when the tracker loses a parked car, or when YOLO sees a truck and its trailer as
  one vehicle at first and as two later on.
- The boxes of parked cars in a row can overlap by half. So two vehicles detected at the same
  time count as one only if 80% of one box is inside the other. For trucks and buses 50% is
  enough, because of the trailers. Two vehicles that are first seen in the same frame are
  always two.

## Measuring speeds

A zone whose real length is known also measures how fast vehicles drive through it
(`analytics/speed.py`).

A meter far away has fewer pixels than a meter close to the camera, so pixels per second don't say how
fast a vehicle is. But if the zone is a rectangle on a flat road, its four corners are enough to undo
that. Exactly one projective transformation, called a homography, turns them into the corners of a
square, and OpenCV can work it out. It gives every point in the zone a place from 0 to 1 along its
length. The length in meters does the rest.

FlowCount notes when a vehicle was where: the middle of the lower edge of its box, in every frame in
which YOLO finds it in the zone. After it has left, each pair of these places gives a speed, which is the
distance between them divided by the time. The speed of the vehicle is the median of them all, because a
few wrong boxes hardly change a median. This is known as the Theil-Sen estimator. The distance between the
first and the last place, divided by the time, would be simpler, but
[much less accurate](benchmarks.md#at-an-intersection-with-laser-scanners).

- The length is measured in the direction in which vehicles drive. FlowCount finds out by itself which
  direction that is: the one in which all vehicles together have moved more. So it doesn't matter with
  which corner you start.
- The width isn't known. A cyclist who crosses the road gets no speed, unless nobody has driven along it
  before. People never get one. A vehicle that turns inside the zone can get a wrong one.
- A vehicle has to be seen on half of the length. For the videos in the measurements, anything from a
  quarter to three quarters gives the same errors.
- When the edge of the picture cuts off a vehicle, the lower edge of its box is no longer where it touches
  the road. Such frames are left out. In a zone that reaches down to the edge, the speeds would be 13% too
  low without this, and not 1%. But a long truck that is filmed from the side may get no speed.
- A vehicle gets one speed for its whole way through the zone. If it has to wait in the middle, that is less
  than the length divided by the time. After a stop of 5 seconds in a zone of 40 m, it is 5 km/h instead of 18,
  and after 8 seconds it is 0. A short stop near one end is ignored, so there the speed is too high.
- The average is over all vehicles since the start, and each counts the same. So if a camera runs for days, it
  hardly shows a jam. A [traffic report](examples.md#traffic-reports) has the average for every 15 minutes.

What can make it wrong:

- The length. If it is 5% too long, all speeds are 5% too high. You can
  [correct it with a GPS app](benchmarks.md#on-a-street-with-loop-detectors).
- Corners that aren't exactly in place. In the examples here, corners that are 2 pixels off usually change
  the speeds by 1 to 2%, and with 3 pixels it can be 7%. A longer zone helps close to the camera, but not in
  the distance, where one pixel can be several meters.
- A short zone. In a simulation, 90% of the speeds were within 5% if vehicles needed less than half a second
  for the zone, and within 2.4% if they needed one to two seconds.
- A camera without `--live` on a slow computer. FlowCount falls behind, and the speeds are far too low.
- Wrong times in the video, for example in slow motion or a time lapse. The videos of the street in the
  [measurements](benchmarks.md#on-a-street-with-loop-detectors) say that they have 25 frames a second, but
  it was 30.15. That alone would make all speeds 17% too low.
- A camera that has moved. `--stabilize` helps while FlowCount is running.
- A wide lens that bends straight lines. In a simulated camera with an angle of 90 degrees, the speeds were 1
  to 2% too high.
- A zone that is too far away. If YOLO hardly sees a vehicle, its box can jump to another one, and then
  the speed is nonsense.
- A hill or a dip inside the zone. A gentle curve is no problem.
- A camera close to the road. The lower edge of a box moves a little on the vehicle while it drives away. On
  that street, this makes the speeds 2 to 3% too low. With tall trucks, the lower edge can be the load bed and
  not the wheels. They read 3% higher than cars there.
- A camera beside the road. In a simulation, cars were 2.5% too slow and trucks 6% if it looked at the road at
  more than 45 degrees.
- A webcam or an IP camera that sends its frames unevenly, because their time is when they arrive. In a
  long zone, this matters less, too.

So the speeds are good enough to compare directions or hours, but not for fines.

## Alerts

A zone can report four things, each after a number of seconds:

- `dwell`: anything that stays that long.
- `stalled`: a vehicle that stands still that long.
- `intrusion`: a person who is inside that long.
- `debris`: a thing that lies there that long.

When three or more vehicles stand still, that is a queue. It gets one `congestion` alert, and
not one for each vehicle.

When an alert is over, there is another event with `_clear` at the end of its name, such as
`stalled_clear`. It says how long it lasted. A wrong-way driver has no such end, and neither has
an alert that is still on when the video ends.

When something drives past in front of a parked vehicle, its box can jump for a moment, or its
number goes to the vehicle that drives past. So a stalled vehicle is remembered by its place
and not by its number (`analytics/stalls.py`), and the alert only ends when nothing has stood
in that place for 10 seconds.

With `--alert-webhook`, alerts are sent to a web address as JSON (`analytics/webhook.py`).
This happens on a thread of its own, so a slow server doesn't hold up the counting. If the
server doesn't answer, FlowCount tries twice more, and then drops the alert. A redirect counts as
a failure, because Python would follow it without the alert.

### Things on the road

YOLO only finds the types it has learned, and a lost tire isn't one of them. So `--debris` compares
pictures instead (`analytics/debris.py`):

1. A picture of the road is the median of 15 frames: at every pixel, half of the frames are darker
   and half are brighter. What only drives past isn't in it. With `--debris 30`, the frames are
   spread over a minute, so a thing is in it as soon as it has been there for more than half of that.
2. Where YOLO finds a vehicle or a person, the road is taken to look as before. So a car that has
   stopped isn't taken for a thing.
3. Every 12 seconds there is a new picture, and it is compared with the one from a minute before. A
   place has changed if it is at least 5 pixels wide and high and its color is clearly different.
   But if more than 5% of the picture has changed in one piece, that is the light.
4. If the outline of the place is clearer now, something was put down. If it is less clear, something
   was taken away, and the alert about it ends.

The camera has to stand still for this, or you need `--stabilize`. Three things can be reported
although nothing lies there:

- A dark shadow that falls on the road and stays. Its outline is as clear as that of a thing.
- A vehicle that has stopped and isn't found by YOLO.
- The road behind something large that YOLO isn't looking for, such as a tram, when it drives off
  after a long stop.

## Which lines are used

1. `--layout`, `--count-line` and `--zone`, all together, if any of them is given.
2. Otherwise, what was drawn for this video in the dashboard. For `traffic.mp4` that is
   `traffic.layout.yaml`, in the folder you start the command from. The folder of the video
   doesn't matter, so `monday/cam1.mp4` and `tuesday/cam1.mp4` use the same file. For a
   camera, the file is named after its address.
3. Otherwise, one line across the middle of the picture. The sample clip has its own lines.

With `--learn-layout`, only the first of these applies. Without a line or zone, FlowCount watches and
counts nothing.

A layout that was drawn on a picture of another size is stretched to fit.

## Skipping frames

`--detect-every 3` runs YOLO on every third frame. In between, the tracker moves the boxes
along at their last speed. This is faster and misses more, because a fast car can be gone
before it has been detected three times.

`--live` is for cameras. A second thread reads the camera all the time and keeps only the
newest frame, so a slow computer skips frames instead of falling behind. It also times YOLO at
the start, and then runs it on every frame, every second or every third, whatever the computer
can keep up with. Without `--live`, a slow computer still handles every frame of a camera, but too
late. Vehicles then seem to stay in a zone for longer than they did, and to drive more slowly.

## A camera that moves

A camera on a pole sways in the wind, and somebody may knock it. Then lines and zones are no longer
on the road. With `--stabilize`, `stabilizer.py` moves every picture back to where it was at the
beginning, before anything else sees it. So the rest of the program needs no changes for it:

1. It remembers the first picture and picks up to 8 points in each of its 40 parts, mostly corners
   of road markings, signs and buildings.
2. It looks for these points in every new picture (Lucas-Kanade optical flow), and then follows them
   back. A point that doesn't come back to where it began was mixed up with another one, and is left
   out.
3. From the others it works out how the camera has turned: a homography, found with RANSAC. Points on
   vehicles and trees don't move like the rest, so RANSAC drops them.
4. The points that agree have to be in at least 10 of the 40 parts. If they aren't, the answer is
   probably wrong, and the picture is moved like the one before.

Every picture is compared with the first one and not with the one before, because small errors
would add up. A new picture is remembered only after a knock, or when the light has changed so much
that the old one is hardly found any more.

A homography describes exactly how the picture changes when a camera turns, however near or far
things are. If the camera is also pushed to the side, it is only exact for one flat surface: the one
with most of the points. That is the road, if the picture shows mostly road.

The picture gets a little softer, because it is moved by fractions of a pixel. And it can't help when
the camera was moved while FlowCount wasn't running, or when it zooms.

## Time

For a video, times come from the file, because phones and screen recorders don't film at an
even rate. For a camera, times are clock time. Saved video follows these times: frames are
repeated or left out so that it plays at the speed it happened.

Cameras on the web mostly send their video in pieces a few seconds long (HLS, with `.m3u8` in the
address). A piece arrives all at once, and then nothing comes until the next one is ready.
FlowCount shows its frames at the speed at which they were filmed, by the times in the stream. So
the picture is 10 to 40 seconds old, but plays evenly. When a piece comes a little late, the video
then plays up to one and a half times as fast until it is on time again.

Such a camera often keeps only its last three pieces. If FlowCount comes too late for one, it goes on
with the next one at once. The time a vehicle stays in a zone is then a few seconds too short. After a
lost connection, the camera sends its last pieces again. FlowCount remembers the last 3,000 frames and
skips those, so that no vehicle counts twice. That also helps when a camera has stopped and its server
still has the last pieces.

When such a video catches up, every frame still gets the time at which it should have been shown.
Otherwise [measured speeds](#measuring-speeds) would be too high. If a piece is more than 3 seconds late,
the video goes on from there. Vehicles that are in a zone at that moment can then get a speed that is much
too low.

## The dashboard

`web/engine.py` counts on one background thread, `web/stats.py` collects the numbers for the
page, and `web/server.py` answers the browser. After every frame, the picture and the numbers are
published, and web requests read only what was published last. So slow viewers can't hold up the
counting.

- For a camera, new lines are used from the next frame on. Lines and zones that weren't moved
  keep their count, unless a zone has a new length. A video is counted again from its first frame,
  and what was exported of the unfinished run is removed.
- A video plays once. The sample clip starts again from zero.
- If the model can't be loaded, the camera sends nothing or the video has ended, the page says
  so.
- The server only answers to `localhost` and `127.0.0.1`. Otherwise a website you visit could
  read your camera through your own browser. With `--host 0.0.0.0` it answers to any name, so
  that others in your network can open it.

There is no login.

## Saving

- The model is loaded before any file is opened, so a typo in its name doesn't empty the
  results of the last run.
- Ctrl+C, `kill` and a closed terminal all finish the files and print the totals. A second
  Ctrl+C doesn't interrupt that, a third one does. On Windows, only Ctrl+C works.
- If you start FlowCount with `nohup`, it goes on when the terminal is closed.
- Events are written to disk as they happen.
- In the SQLite database every row has the `run_id` of its run.
- Clips are named after the time and the event, and never replace each other.

## Traffic reports

`flowcount-report` (`report.py`) makes a table from the database, with a row for every 15 minutes. That is how
road agencies want counts, for example [in Iowa](https://iowadot.gov/media/1667/download).

It reads every event once. A crossing adds 1 to cells of its row: the column of its line and direction, the
column of its type, and the total. The CSV also has a column for each line and type together. A vehicle that leaves a zone with a [speed](#measuring-speeds) adds
that to the column of the zone. A cell only keeps the sum and how many values are in it, so even a week needs
little memory. Speeds are shown as the average, and everything else as the sum.

A number of vehicles means little if nobody knows whether the camera was on. So the database also has a
table `watched`, with a row for each stretch of time with a picture. If none comes for more than 5 seconds, a
new stretch begins. The report adds them up as "minutes seen". In a test with a recording of a highway, a camera
was lost for 200 seconds, and later the program was killed and started again 45 seconds later. Between 8:00
and 8:15, that left 1,804 of 2,467 vehicles, and the report said that it had seen 10.9 of 15 minutes.

What it can't do:

- It doesn't fill gaps. If 5 minutes are missing, so are their vehicles. If there was no picture for a whole row, its
  cells are empty, because nobody knows how many vehicles came.
- Its times are those of your computer, not those of the place where the camera is.
- A vehicle that crosses two lines is in the total twice. If two programs count the same camera at the same time
  into one database, every vehicle is.
- Its speeds are averages over the vehicles (the time mean speed). For travel times, engineers need the space
  mean speed. In free traffic it is about 1% lower, but much lower if there was a jam for a part of the 15
  minutes.
- It can only be as good as YOLO. In five minutes of a highway, about 76 of 81 "trucks and buses" were heavy
  vehicles, and the others were mostly vans. At an intersection, vans and a pickup with a trailer were among
  them.

## Tests

The tests need no camera and no network, and YOLO doesn't have to be installed. Most use small
videos made on the spot, with a detector that finds bright rectangles. The sample clip is
counted with YOLO's saved boxes, and the result has to be what a person counted.
