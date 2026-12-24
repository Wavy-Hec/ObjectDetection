# The sample clip

`i580.mp4` shows 45 seconds of Interstate 580 at Cutting Boulevard in Richmond,
California, filmed by a Caltrans traffic camera on March 22, 2025. A pickup
is parked on the shoulder.

It comes from the [SLICE dataset](https://www.nes.uni-due.de/wp-content/data/slice/)
by Peter Roch, Lukas Laaser, Bijan Shahbaz Nejad, Marcus Handte and Pedro José
Marrón ("SLICE - Street-Level Insights from Camera Evidence"), and is licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was changed:
cut from a longer recording, shrunk from 1920x1080 to 1280x720, and reduced to 15
frames a second.

`i580_boxes.csv.gz` holds what YOLO11x found in every frame, so that the dashboard
can show the clip without YOLO.

Counted by eye, 35 vehicles go east and 34 go west across the lines in `i580.yaml`.
One more is already on the westbound line in the first frame, and isn't counted.
