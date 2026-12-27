# Files for the examples

- `roundabout.mp4` shows a small roundabout in Brazil for 102 seconds. It is from the dataset
  [Surveillance Camera View of Crosswalk](https://zenodo.org/records/24149113) (SCVC) by Sarah Alves,
  Júlia Matos, Caio Cândido, Thiago Gomes and Michel Silva, and is licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was cut from the recording `MVI_7737`,
  shrunk to 960x540 and compressed again, and the sound was removed. The authors ask you to cite their
  paper "Pedestrian Crosswalks Surveillance: Mitigating 2D Occlusions through Monocular 3D
  Reconstruction" (SIBGRAPI 2026).
- `roundabout.yaml` and `a42.yaml` are the counting lines for clips in the [README](../README.md#examples),
  and `a1.yaml` for [another clip](../docs/examples.md#count-both-directions-of-a-highway).
- `a42_speeds.yaml` has zones that measure speeds, for
  [one of these clips](../docs/examples.md#speeds-in-both-directions).
- `sr57.yaml` has lines and speed zones for a
  [live camera](../docs/live-cameras.md#a-highway-near-los-angeles).
- `night.yaml` and `herd.yaml` are settings, for `--config`: one for dark roads and one for counting
  bison.
