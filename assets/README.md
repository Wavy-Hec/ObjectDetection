# How the pictures were made

The boxes and counts in these pictures are FlowCount's own output.

## The I-580

`i580.webp`, `strip.jpg`, `heatmap.jpg` and `learned.jpg` show the
[sample clip](../flowcount/sample/README.md) from the SLICE dataset. Like the clip, they are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```bash
flowcount --input sample --model yolo11s.pt --output runs/i580.mp4
ffmpeg -ss 19 -t 7.5 -i runs/i580.mp4 -vf "scale=800:-2:flags=lanczos" \
    -loop 0 -quality 45 -compression_level 6 i580.webp

flowcount --input sample --strip strip.jpg --heatmap heatmap.jpg --learn-layout learned.yaml
```

`dashboard.webp` shows the longer recording that the sample clip was cut from
(`202503220932240653160700.mp4` in the dataset), after 6 minutes and 42 seconds. It was
counted with `--model yolo11m.pt --detect-every 2`, with the same lines and the same zone.
It is under CC BY 4.0, too.

## The A1 and the A42

`a1.jpg` and `a42.jpg` are from two videos by Frank Vincentz:

- [Gevelsberg - A1 (Brücke Eichholzstraße) (0) 02 ies.ogv](https://commons.wikimedia.org/wiki/File:Gevelsberg_-_A1_(Br%C3%BCcke_Eichholzstra%C3%9Fe)_(0)_02_ies.ogv)
- [Oberhausen - A42 (Fußgängerbrücken OLGA-Park-NeueMitte) (0) 01 ies.ogv](https://commons.wikimedia.org/wiki/File:Oberhausen_-_A42_(Fu%C3%9Fg%C3%A4ngerbr%C3%BCcken_OLGA-Park-NeueMitte)_(0)_01_ies.ogv)

They are under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), and so are
these two pictures. They show frames 640 and 275, counted with YOLO11s and the layouts in
[examples](../examples). Both were cropped, and `a1.jpg` was also shrunk to 1200 pixels.
