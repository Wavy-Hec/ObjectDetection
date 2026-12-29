# Train YOLO11 for traffic cameras

YOLO11 has learned from all kinds of photos, and few of them look like the picture of a traffic camera.
`scripts/train.py` trains it further with pictures from traffic cameras. You need an NVIDIA card for this. 16
GB of memory are enough for YOLO11m.

A [larger model](benchmarks.md#larger-models) helps, too, and takes no training: YOLO11m misses 56 of the
2,589 labeled crossings, and YOLO11n misses 186.

## Does it help?

It helps the small model, but not the large one. I trained each three times in the same way, but with other
random numbers, to see how much of a gain is luck. Then I counted in the [labeled
recordings](benchmarks.md#on-labeled-traffic), which have 2,589 crossings:

| | Missed before | Missed after | Extra before | Extra after |
|---|---|---|---|---|
| YOLO11n | 185 | 115, 112, 109 | 23 | 53, 68, 60 |
| YOLO11m | 57 | 49, 48, 77 | 35 | 63, 54, 59 |

- **YOLO11n misses 40% fewer vehicles.** It also counts more that aren't there, but all its mistakes together
  still go down from 208 to about 172.
- **YOLO11m doesn't get better.** Two trainings look like a small gain, and the third is clearly worse. With
  only one, I would have called it a success.
- **YOLO11m makes the fewest mistakes without any training,** 92 in total. So use it as it is, or train YOLO11n
  if YOLO11m is too slow for you.

In the sample clip, all six trained models count every vehicle. The counts before training differ by one from
those above, because this was on another computer.

Some limits of this comparison:

- The training and the test are from the same dataset, so from the same kind of camera. With other cameras, the
  gain may be smaller.
- I chose how to train in small trials that I counted in the same recordings. Part of the gain may come from
  that.
- YOLO also finds more if it is less strict, but that isn't enough to explain this. With a confidence of 0.15
  instead of 0.2, YOLO11n misses 176 without training and counts 31 extra.

## The small trials before that

I trained YOLO11n on a processor with 20 pictures from each of 39 recordings. Then I counted
in the [labeled recordings](benchmarks.md#on-labeled-traffic), with YOLO on every 3rd picture, and in seven
clips from other cameras in which I had counted by eye, two of them [in the dark](benchmarks.md#in-the-dark).
The first number is how many were missed, the second how many were extra:

| YOLO11n | Labeled recordings | Five clips by day | SR-57 after sunset | I-74 at night |
|---|---|---|---|---|
| Crossings | 2,589 | 351 | 238 | 103 |
| As it is | 220 / 44 | 11 / 0 | 107 / 10 | 58 / 0 |
| All layers trained | 244 / 59 | 2 / 5 | 193 / 1 | 102 / 0 |
| First 10 layers frozen | 142 / 70 | 1 / 4 | 59 / 5 | 77 / 1 |
| Frozen, with settings close to the script | 131 / 68 | 1 / 9 | 64 / 5 | 56 / 0 |

When all layers were trained, YOLO missed most vehicles in the dark. That is why the script leaves the first
10 of the 24 layers as they are. This is called freezing.

Some limits of this comparison:

- I tried five ways on the labeled recordings and kept the one that did best there, so part of the gain there
  may be luck. The seven clips weren't used for that.
- Two of the five ways aren't in the table. With weights halfway between the old model and the first trained
  one, 272 were missed. With 495 pictures from highway cameras in California that only YOLO11x had labeled,
  802 were missed, because YOLO forgot near vehicles: only 1 of 120 vehicles in those pictures is wide.
- Every model was trained only once. The last one had 8 rounds instead of 50, 8 pictures at a time instead of
  16, and twice the learning rate.
- In the clips by day, I only compared the totals for each line, so an extra vehicle can hide a missed one.
- Two of the 39 recordings are no longer in the script, because they may show a place from the test.

So training can help, but it can also make a model worse. Compare the new model with the old one before you
use it.

## How long it takes

| 50 rounds with 5,314 pictures | YOLO11n | YOLO11s | YOLO11m |
|---|---|---|---|
| RTX 3090 | 24 minutes | 38 minutes | 73 minutes |
| RTX 5080 | 18 minutes | 30 minutes | 48 minutes |
| RTX 4090 | 14 minutes | 21 minutes | 39 minutes |
| RTX 5090 | 12 minutes | 20 minutes | 34 minutes |

I calculated these times from speeds that [Ultralytics](https://www.ultralytics.com/benchmarks) measured with
YOLO26, which is about as large. For the RTX 5080, I only found
[measurements](https://arxiv.org/abs/2612.06804) with YOLO26-seg, which also draws outlines. So these times
are too long: on my RTX 5080, YOLO11n took 6 minutes and YOLO11m took 17, with YOLO's check of itself after
every round. The first time, add the download and the preparation.

## How to do it

Check first that PyTorch can use your graphics card. This has to print `True`. If it doesn't, see [It is
slow](troubleshooting.md#it-is-slow):

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

1. Download two files, 10 GB in total, from [Hugging
   Face](https://huggingface.co/datasets/abhineet123/ua_detrac/tree/main), and unpack both into the folder
   `ua_detrac`. On Windows, write `curl.exe` instead of `curl`. If a download breaks off, run the same line
   again, and it goes on where it stopped:

   ```bash
   curl -fLO -C - https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_training_set.zip
   curl -fLO -C - https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_test_set.zip
   python -m zipfile -e ua_detrac_training_set.zip ua_detrac
   python -m zipfile -e ua_detrac_test_set.zip ua_detrac
   ```

   `ua_detrac` then has a folder for each of the 100 recordings, such as `detrac_60_MVI_63563`. Now you can
   delete the two zip files.

2. Count with the model as it is:

   ```bash
   python scripts/evaluate.py ua_detrac --model yolo11m.pt
   ```

3. Train it. The new model is saved as `yolo11m-traffic.pt`:

   ```bash
   python scripts/train.py ua_detrac --model yolo11m.pt --name yolo11m-traffic
   ```

   The first time, it prepares the pictures. Then YOLO prints how many there are, 5,314 for `train` and 1,028
   for `val`, and the folder with the curves and with sample pictures, for example `runs/detect/train`. Look
   at `train_batch0.jpg` there to see whether the labels are right.

   If the training stops before the end, it can go on after the last complete round. Use the folder that YOLO
   printed. At the end, copy `best.pt` from the same folder to `yolo11m-traffic.pt` yourself:

   ```bash
   yolo train resume model=runs/detect/train/weights/last.pt
   ```

4. Count again with the new model, and compare:

   ```bash
   python scripts/evaluate.py ua_detrac --model yolo11m-traffic.pt
   flowcount --input sample --no-display --model yolo11m-traffic.pt
   ```

   In the sample clip, 35 vehicles drive east and 34 west, and YOLO11m already counts all of them. So this
   only shows whether the training did any damage. For example, look at the trucks: `evaluate.py` doesn't
   notice if the new model calls them all cars.

To try something else, train again with another `--name`. Never use a name twice, because `evaluate.py` keeps
the boxes of each model by its name. The pictures in `runs/traffic` are only prepared once. Delete that folder
if you change how they are chosen or labeled.

## What the script does

**It chooses the pictures.** UA-DETRAC has 100 recordings from crossroads and bridges in China, filmed by day,
at night and in the rain. The script takes every 10th picture of 37 of them, because neighboring pictures are
nearly the same.

**It keeps the test fair.** A model that has seen a place finds nearly every vehicle there. For example, with
YOLO on every 3rd picture, a YOLOv8n missed 228 of 1,531 crossings in the four hardest recordings of
`scripts/evaluate.py`, but [the same model](https://huggingface.co/nikkuisgoodboy/traffic-yolov8n-vehicles)
only 8 after somebody had trained it with these recordings. That says nothing about other cameras. So no place
in the training is also in the test. 45 more recordings show a place from the test, or may show one, and are
left out.

**It completes the labels.** People drew boxes around the vehicles in these pictures. The dataset sorts them
into car, van, bus and others, but this copy leaves that out. People, bicycles and all vehicles in some areas
have no labels at all. Without a label, YOLO would learn that there is nothing. So YOLO11x, the largest model,
adds them, and says what type each vehicle is. This is called a teacher. A labeled vehicle that YOLO11x
doesn't see becomes a car, because most vehicles are cars. If it is mostly hidden behind another vehicle, it
is left out. That happens to about 3 of 100.

**It trains.** YOLO looks at all pictures 50 times and changes its numbers a little each time, so that its
boxes get closer to the labels. The first 10 of its 24 layers stay as they are. They have learned from the
118,000 photos of the COCO dataset to see edges, shapes and parts of things, and in a small trial, YOLO missed
most vehicles in the dark after these layers had been changed. After every round, YOLO checks itself on seven
other recordings, and the best round is saved. All other settings are the defaults of Ultralytics.

## What it can't do

- The model learns the mistakes of the teacher, too. For example, YOLO11x calls about one van in six a truck
  and one in eight a bus.
- `scripts/evaluate.py` only counts cars, trucks and buses. To count people and bicycles, compare the new
  model with the old one on your own video first.
- It isn't clear what the dataset may be used for. The copy on Hugging Face says CC BY 4.0, but it isn't from
  the authors, and I found no license by them. So use the trained models for study and research, and ask the
  authors before you publish one. The [license of Ultralytics](https://www.ultralytics.com/license) (AGPL-3.0)
  applies to them, too.
- All pictures are from one country. Check the result with your own video, for example with
  [`--strip`](../README.md#check-the-count-by-eye).
