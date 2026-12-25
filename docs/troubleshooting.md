# If something looks wrong

## The count is too low

Save a picture with `--strip` to see what was missed. Then try a larger model, such as
`--model yolo11s.pt`, or put the line where vehicles look larger and nothing hides them. For
far-away vehicles, `--imgsz 960` helps, too. On a dark road, add `--config examples/night.yaml`.

If you use `--detect-every`, very fast vehicles can get lost. Leave it out, and film along the
road rather than from the side.

## Nothing is counted

The middle of each box has to cross the line. Look for the yellow line in the picture.

## One vehicle is counted twice

- A truck and its trailer can look like two vehicles for a moment. Move the line to where they
  have only one box.
- A pole in front of a vehicle can cut it in two. Move the line away from the pole, or use a larger
  model.
- Don't draw the line through parked vehicles. Their boxes jump when something drives past in
  front of them.
- If you use your own model and it knows types that look alike, such as car and van, add them to
  `lookalikes` in `config.yaml`.

## The lines are no longer on the road

The camera has moved. Use `--stabilize`, or draw the lines again.

## It is slow

Check that it says `on cuda` when it starts. If it says `on cpu` and you have an NVIDIA card, you have
the wrong version of PyTorch. That is normal on Windows. Remove it, and then use the command from the
[PyTorch website](https://pytorch.org/get-started/locally/):

```bash
pip uninstall -y torch torchvision
```

Without such a card, `--detect-every 2` nearly doubles the speed. [benchmarks.md](benchmarks.md) has
numbers.

## `libGL.so.1: cannot open shared object file`

```bash
sudo apt install libgl1 libglib2.0-0
```

## There is no window

That is normal over SSH. Save the video with `--output`, or use the dashboard.
