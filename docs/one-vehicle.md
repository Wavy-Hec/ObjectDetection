# One vehicle, from the video to the count

This page follows one car in the sample clip through the code. If you read the eleven functions that it
links to, about 230 lines, you know how FlowCount counts. The [second part](#its-speed) follows another car
through the 90 lines that measure its speed. [DESIGN.md](DESIGN.md) explains why it is done like this.

The clip comes with the boxes that YOLO11x found, so you can watch the car without YOLO: start
`flowcount-web` and look for car 30. It comes into the picture at the bottom after 6 seconds, and crosses
the line `westbound` 3.5 seconds later. (`flowcount --input sample` uses the default model, YOLO11n, and
there car 30 is a different one.)

| Frame | YOLO sees | Overlap | Past the line | What happens |
|---|---|---|---|---|
| 93 | car 0.44 |  | -291.0 | It is new, and gets the number 30 |
| 94 | nothing |  | -291.0 | Its box stays where it was |
| 95 | truck 0.23 | 0.30 | -275.7 | It is found again, in the second round |
| 96 | car 0.30 | 0.88 | -268.4 | The third detection: now it is shown |
| 97 | nothing |  | -260.8 | Its box moves on at its speed |
| 98 | car 0.22 | 0.76 | -247.6 | It is found again |
| 144 | car 0.62 | 0.96 | -4.0 | It comes close to the line |
| 145 | car 0.72 | 0.98 | 0.1 | It is past the line, but not far enough |
| 146 | car 0.68 | 0.97 | 4.1 | It is counted |

"YOLO sees" has the type and the confidence. "Overlap" compares YOLO's box with the place where the tracker
expected the car: 1 is the same box, 0 is another place (this is called IOU). "Past the line" is the
distance of the middle of the box from the line, in pixels. It is negative until the car gets there.

1. **Read a frame.** [`watch`](../flowcount/cli.py#L440) reads it from the video and gives it to
   [`process_frame`](../flowcount/pipeline.py#L72), which does all the other steps, one after the other. In
   the dashboard, `tick` in `web/engine.py` does the work of `watch`.
2. **Find the vehicles.** [`detect`](../flowcount/detector.py#L294) returns YOLO's boxes. For the sample
   clip in the dashboard, they come from a file. In frames 91 and 92, one of them is already around our car,
   but YOLO is only 24% and 32% sure. In frame 93 it is 44%.
3. **Give it a number.** [`update`](../flowcount/tracker.py#L212) tries to match every box with a vehicle it
   already knows. No vehicle is near this one. To become a new vehicle, a box needs a confidence of 0.35
   (`track_high_thresh`), and it must not be a [second box](DESIGN.md#following-vehicles) on a vehicle that
   already has one. So the first two are dropped, and the third becomes number 30.
4. **Find it again.** In frame 94, YOLO misses the car. In frame 95, it is only 23% sure, and takes it for a
   truck. That isn't enough for a new vehicle, but in its second round `update` uses such boxes to continue
   one. Cars and trucks may be matched, because YOLO mixes them up. The car has moved far in two frames, and
   its speed isn't known yet. So [`_match`](../flowcount/tracker.py#L312) makes both boxes larger, and they
   overlap by 0.47. Without that it would be 0.296, and 0.3 is needed (`iou_threshold`).
5. **Predict where it will be.** Now it has a speed: 14 pixels to the right and 13 up in each frame.
   [`predict`](../flowcount/motion.py#L47) moves the box by that before every frame, and
   [`correct`](../flowcount/motion.py#L55) adjusts box and speed whenever YOLO has found the car. In frame
   96, the predicted box and YOLO's box already overlap by 0.88. When YOLO misses the car in frame 97, its
   box just moves on.
6. **Show it.** [`_in_view`](../flowcount/tracker.py#L249) passes on only the vehicles that were detected at
   least three times (`min_hits`), because YOLO sometimes sees one where there is none. It also leaves a
   vehicle out while YOLO has missed it more than once in a row (`output_coast`). The line then looks back
   to the place where the car was first detected, so a crossing before this moment still counts
   ([`_where_it_came_from`](../flowcount/analytics/line_counter.py#L146)).
7. **Count it.** In every frame, [`_crossed_to`](../flowcount/analytics/line_counter.py#L105) checks which
   side of the line the car is on, and whether its way there cuts the line between its two ends. (Cars on
   the other side of the road pass far beyond the end.) In frame 145 the middle of its box is past the line,
   but only by 0.1 pixels. Boxes jitter, so it has to be past by a tenth of the box's shorter side, which is
   4.1 pixels here. In frame 146 it is.
8. **Say what it is.** YOLO called it a car 50 times and a truck twice. The type with the highest total
   confidence wins ([`label`](../flowcount/tracker.py#L154)): 30.0 for car, 0.8 for truck.

The result is an event, `car 30 crossed westbound (in)`. It goes to the log and the dashboard, and with
`--export-csv` or `--export-db` to a file or a database. The box turns yellow for 12 frames.

## Its speed

Car 30 drives past the zone in the [README](../README.md#measure-speeds) that measures speeds. So this part
follows car 8, which drives through it. You can see it in the
[recording of the dashboard](../assets/draw_zone.webp). It enters the zone after 2.7 seconds, and has crossed
it 1.9 seconds later.

| Time | Middle of the lower edge (x, y) | Along the zone | In meters |
|---|---|---|---|
| 2.669 s | 713.8, 329.7 | 0.987 | 57.7 |
| 2.736 s | 711.0, 333.2 | 0.955 | 55.9 |
| 3.604 s | 668.5, 389.5 | 0.491 | 28.7 |
| 3.670 s | 664.3, 394.6 | 0.454 | 26.6 |
| 4.471 s | 590.7, 463.0 | 0.032 | 1.9 |
| 4.538 s | 583.6, 469.1 | 0.000 | 0.0 |

The perspective of this zone is in nine numbers:

```text
 0.08177   0.10671  -83.37261
-0.00383  -0.14211   68.89443
 0.00302   0.04974    1.00000
```

1. **Learn the perspective.** When the zone is made, [`Speedometer`](../flowcount/analytics/speed.py#L33)
   gets its four corners in pixels and its length, 58.5 m. The corners go around the zone: (401, 474),
   (735, 465), (837, 324) and (585, 333). They become the corners of a square: (0, 0), (1, 0), (1, 1) and
   (0, 1). OpenCV works out the table of 3 x 3 numbers above, which does this. It is called a homography. With
   it, every point in the zone gets a place from 0 to 1 along it. Here, 0 is the end close to the camera.
2. **Note where it is.** In every frame, [`_follow`](../flowcount/analytics/zones.py#L123) takes the middle of
   the lower edge of the car's box ([`foot`](../flowcount/analytics/zones.py#L288)), because that is about
   where it touches the road. The table is only right for points on the road. With the middle of the box, the
   result would be 117 km/h. [`_shows_the_place`](../flowcount/analytics/zones.py#L156) leaves out frames in
   which YOLO missed the car or found it outside the zone, and frames in which the edge of the picture cuts it
   off.
3. **Take out the perspective.** [`add`](../flowcount/analytics/speed.py#L47) multiplies the table with
   (x, y, 1). For the first place of the car, that gives 10.19, 19.30 and 19.56. The last number is the scale. It
   comes from the last row of the table: 0.00302 x 713.8 + 0.04974 x 329.7 + 1 = 19.56. The other two are divided
   by it: 0.521 across the zone and 0.987 along it. The scale is about 19.5 at the far end and 26 close to the
   camera, and that is what removes the perspective. In the distance, the car moves 4.4 pixels between two
   frames, and close to the camera 9.3. But both are 0.032 of the zone, or 1.9 m. Car 8 gets 29 such places. If
   a vehicle has more than 300, every second one is dropped, so that a parked one doesn't fill the memory.
4. **Wait until it has left.** Then [`_close`](../flowcount/analytics/zones.py#L232) asks for the speed, except
   for people.
5. **Find out which way the road goes.** The square has two directions, and nobody has said which one is
   along the road. So [`speed`](../flowcount/analytics/speed.py#L54) adds up how far all vehicles have moved in
   each. Cars 2, 3, 4 and 8 have left the zone so far. Together they have moved 3.76 times its length and 0.23
   times its width. A vehicle also has to be seen on at least half of the length (`SEEN_ON`). Car 8 was seen on
   99%.
6. **Calculate the speed.** Any two places give a speed: the distance between them, divided by the time. From
   the first and the last one, it is 57.7 m in 1.87 seconds, or 111.2 km/h. But that depends on only two boxes.
   If something hid the lower half of the car in the last frame, it would be 95 km/h. So `speed` takes all 406
   pairs of the 29 places, and then the median. That is 112.0 km/h, even with this wrong box. The pairs lie
   between 101 and 123 km/h, because boxes jitter, but half of them are between 111.3 and 112.5.
   [Compared with laser scanners](benchmarks.md#at-an-intersection-with-laser-scanners), 90% of the speeds were
   within 1.6 km/h with this method, and within 4.2 km/h with only the first and the last place.

The event says `car 8 left zone1 after 2 s at 112 km/h`. The average of the zone adds up these speeds and
divides them by the number of vehicles that got one.

### Questions about the speed

**Why are four corners enough?** The table has nine numbers, but one of them can be set to 1, because
everything is divided by the scale in the end. That leaves eight. Each corner gives two equations, one for each
direction of the square, so four corners give eight. They have exactly one solution if no three corners are on
a line.

**Why doesn't it need the width of the road?** The square is the road, squeezed in two directions. How far a car
has come along it depends only on the length. The width would be needed for movement across the road. So a
cyclist who crosses gets no speed, and a car that turns in the zone can get a wrong one. (If the cyclist is the
first one in the zone, FlowCount doesn't know yet which way the road goes, and gives a wrong speed.)

**What if the road isn't flat?** A steady slope does no harm, and neither does a gentle curve like this one. But
there must be no hill or dip inside the zone. In a simulation with a camera 8 m high and a zone of 60 m, a car at
100 km/h got 105 if the road was half a meter higher in the middle, and 96 if it was half a meter lower.

**How many wrong boxes can it take?** The median is good as long as more than half of the pairs are right. With
29 places, 8 can be wrong. This method is called the Theil-Sen estimator.

**What if a car has to wait in the zone?** Then the median is no longer its real average. A stop in the middle of
the zone makes it too low, and it is 0 if the car stands for more than about 70% of the time. A short stop near one
end is ignored, so it is too high. So don't trust the speeds in stop-and-go traffic. They only show that there
is a jam.

**What kind of average is it?** Every vehicle counts once, whether it was fast or slow. Traffic engineers call
this the time mean speed. For travel times they use the space mean speed, which is lower.

**How do we know that it is right?** It was compared with loop detectors in the asphalt and with laser scanners.
The [measurements](benchmarks.md#speeds-in-kmh) also say what hasn't been checked.
