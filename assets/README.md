# How the pictures were made

The boxes, counts and speeds in these pictures are FlowCount's own output.

The moving pictures (`.webp`) are about 6 seconds long, except for `draw_zone.webp`. Wherever nothing
moves in them, you see the median of their frames. This takes out the noise and makes the files smaller.
Only `night.webp` is as it was filmed. All but `bison.webp` were steadied, as with `--stabilize`.

## The I-580

`i580.webp`, `speeds.webp`, `draw_zone.webp`, `strip.jpg` and `heatmap.jpg` show the
[sample clip](../flowcount/sample/README.md) from the SLICE dataset. Like the clip, they are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- `i580.webp` was counted with YOLO11s, and `speeds.webp` with YOLO11n and the zone from the
  [README](../README.md#measure-speeds). For these two, the boxes were drawn on the original, which is
  larger than the clip. Both were cropped and shrunk.
- `draw_zone.webp` was recorded in the dashboard. The line on the left side and the zone on the shoulder
  had been removed before.
- `flowcount --input sample --strip strip.jpg --heatmap heatmap.jpg` makes the other two.

`dashboard.webp` shows the longer recording that the sample clip was cut from
(`202503220932240653160700.mp4` in the dataset), after 6 minutes and 42 seconds. It was
counted with `--model yolo11m.pt --detect-every 2`, with the same lines and the same zone.
It is under CC BY 4.0, too.

## The A1 and the A42

`a1.jpg`, `a42.webp` and `a42_speeds.webp` are from two videos by Frank Vincentz:

- [Gevelsberg - A1 (Brücke Eichholzstraße) (0) 02 ies.ogv](https://commons.wikimedia.org/wiki/File:Gevelsberg_-_A1_(Br%C3%BCcke_Eichholzstra%C3%9Fe)_(0)_02_ies.ogv)
- [Oberhausen - A42 (Fußgängerbrücken OLGA-Park-NeueMitte) (0) 01 ies.ogv](https://commons.wikimedia.org/wiki/File:Oberhausen_-_A42_(Fu%C3%9Fg%C3%A4ngerbr%C3%BCcken_OLGA-Park-NeueMitte)_(0)_01_ies.ogv)

They are under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), and so are
these three pictures. They were counted with YOLO11s and the layouts in [examples](../examples).
`a1.jpg` is frame 640. The other two start 8 and 5 seconds into the video. All were cropped, and `a1.jpg`
and `a42_speeds.webp` were also shrunk.

## The live cameras in California

These pictures are from cameras of Caltrans, the California Department of Transportation, on December 24,
2026:

- `live.jpg`, `live.webp`, `live_speeds.jpg` and `night.webp`: SR-57 north of Tonner Canyon Road
- `red_light.webp`: SR-90 at State College Boulevard
- `winter.jpg`: I-80 at Floriston

`report.webp` has no picture of a camera. It is the page that `flowcount-report` made from the first of these
cameras on the morning of December 27, 2026, with YOLO11n on every frame.

FlowCount added the boxes, lines, zones and numbers. The three moving pictures were counted with YOLO11s on
every second frame. All but `winter.jpg` were shrunk, and the moving ones were also cropped. None of them is under the MIT license; see the
[conditions of use](https://dot.ca.gov/conditions-of-use) of Caltrans. Caltrans has nothing to do with
FlowCount.

## The roundabout

`roundabout.webp` shows [examples/roundabout.mp4](../examples/README.md) from second 28 on, counted with
YOLO11s on every second frame. Like the clip, it is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## The national parks

- `bison.webp` and `bison_strip.jpg` are from
  [Bison leaving north entrance](https://www.nps.gov/media/video/view.htm?id=C4F69724-C086-4EC2-A83D-C5FCBC010027)
  by Neal Herbert, National Park Service. The video is in the public domain. Both pictures were cropped.
- `booth.jpg` is from
  [West Entrance Station](https://www.nps.gov/media/video/view.htm?id=18B2ACF9-1909-495B-8EFC-515CB853E8AF)
  by Casey Kiernan, National Park Service. Its page names no license. Videos by the staff of the National
  Park Service are generally in the public domain in the United States. The picture was shrunk to 1200
  pixels.
