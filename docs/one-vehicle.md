# One vehicle, from the video to the count

This page follows one car in the sample clip through the code. If you read the eleven functions that it
links to, about 230 lines, you know how FlowCount counts. [DESIGN.md](DESIGN.md) explains why it is done
like this.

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

1. **Read a frame.** [`watch`](../flowcount/cli.py#L416) reads it from the video and gives it to
   [`process_frame`](../flowcount/pipeline.py#L72), which does all the other steps, one after the other. In
   the dashboard, `tick` in `web/engine.py` does the work of `watch`.
2. **Find the vehicles.** [`detect`](../flowcount/detector.py#L300) returns YOLO's boxes. For the sample
   clip in the dashboard, they come from a file. In frames 91 and 92, one of them is already around our car,
   but YOLO is only 24% and 32% sure. In frame 93 it is 44%.
3. **Give it a number.** [`update`](../flowcount/tracker.py#L208) tries to match every box with a vehicle it
   already knows. No vehicle is near this one. To become a new vehicle, a box needs a confidence of 0.35
   (`track_high_thresh`). So the first two are dropped, and the third becomes number 30.
4. **Find it again.** In frame 94, YOLO misses the car. In frame 95, it is only 23% sure, and takes it for a
   truck. That isn't enough for a new vehicle, but in its second round `update` uses such boxes to continue
   one. Cars and trucks may be matched, because YOLO mixes them up. The car has moved far in two frames, and
   its speed isn't known yet. So [`_match`](../flowcount/tracker.py#L296) makes both boxes larger, and they
   overlap by 0.47. Without that it would be 0.296, and 0.3 is needed (`iou_threshold`).
5. **Predict where it will be.** Now it has a speed: 14 pixels to the right and 13 up in each frame.
   [`predict`](../flowcount/motion.py#L47) moves the box by that before every frame, and
   [`correct`](../flowcount/motion.py#L55) adjusts box and speed whenever YOLO has found the car. In frame
   96, the predicted box and YOLO's box already overlap by 0.88. When YOLO misses the car in frame 97, its
   box just moves on.
6. **Show it.** [`_in_view`](../flowcount/tracker.py#L246) passes on only the vehicles that were detected at
   least three times (`min_hits`), because YOLO sometimes sees one where there is none. It also leaves a
   vehicle out while YOLO has missed it more than once in a row (`output_coast`). The line then looks back
   to the place where the car was first detected, so a crossing before this moment still counts
   ([`_where_it_came_from`](../flowcount/analytics/line_counter.py#L149)).
7. **Count it.** In every frame, [`_crossed_to`](../flowcount/analytics/line_counter.py#L108) checks which
   side of the line the car is on, and whether its way there cuts the line between its two ends. (Cars on
   the other side of the road pass far beyond the end.) In frame 145 the middle of its box is past the line,
   but only by 0.1 pixels. Boxes jitter, so it has to be past by a tenth of the box's shorter side, which is
   4.1 pixels here. In frame 146 it is.
8. **Say what it is.** YOLO called it a car 50 times and a truck twice. The type with the highest total
   confidence wins ([`label`](../flowcount/tracker.py#L150)): 30.0 for car, 0.8 for truck.

The result is an event, `car 30 crossed westbound (in)`. It goes to the log and the dashboard, and with
`--export-csv` or `--export-db` to a file or a database. The box turns yellow for 12 frames.
