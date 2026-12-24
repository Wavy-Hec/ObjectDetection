# FlowCount on an NVIDIA Jetson

**Nobody has run this on a Jetson yet.** These steps come from the guides of
[Ultralytics](https://docs.ultralytics.com/guides/nvidia-jetson/) and
[NVIDIA](https://docs.nvidia.com/jetson/), as they were on December 24, 2026. The part of
FlowCount that loads exported models was tested on an ordinary computer without a GPU, with
OpenVINO and ONNX files. TensorRT, the format for the Jetson, was not tested.

You need a Jetson Orin or Thor with JetPack 6 or 7. Older boards such as the Jetson Nano stop at
JetPack 4 or 5, and the Python there is too old for FlowCount. `cat /etc/nv_tegra_release` shows
what you have: R36 is JetPack 6, and R39 is JetPack 7.2.

## Install on JetPack 7.2

PyTorch from PyPI can use the GPU here, so this is almost the same as on any computer. The
environment needs `--system-site-packages` to find the TensorRT that comes with JetPack.

```bash
sudo apt install python3-pip python3-venv
git clone https://github.com/Wavy-Hec/ObjectDetection.git
cd ObjectDetection
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e ".[yolo,web]"
python -c "import torch; print(torch.cuda.is_available())"
python -c "import tensorrt; print(tensorrt.__version__)"
```

The first check has to print `True`, the second a version, such as 10.16.2. If SciPy can't be
imported, run `pip install --ignore-installed scipy`.

## Install on JetPack 6

PyTorch from PyPI can't use the GPU here. The Docker image of Ultralytics has a version that can,
and TensorRT too. There is no such image for JetPack 7.2. If Docker is missing, NVIDIA explains
[how to set it up](https://docs.nvidia.com/jetson/agx-orin-devkit/user-guide/latest/setup_docker.html).

```bash
docker build -f Dockerfile.jetson -t flowcount-jetson .
```

## Export the model

TensorRT makes a version of the model for one kind of GPU. Do this on the Jetson itself, and
again after you update JetPack. Ultralytics needed 7 minutes for it on an Orin Nano Super.

```bash
yolo export model=yolo11n.pt format=engine quantize=16
flowcount --input 0 --live --model yolo11n.engine
```

`quantize=16` is half precision. FlowCount's `use_half` does nothing for exported models. The
picture size is fixed as well. For another one, export with `imgsz=960` and also run FlowCount
with `--imgsz 960`.

On JetPack 6, both commands run in the container:

```bash
docker run --rm --runtime nvidia -v "$PWD:/data" -w /data --entrypoint yolo flowcount-jetson \
    export model=yolo11n.pt format=engine quantize=16
docker run --rm --runtime nvidia -v "$PWD:/data" -w /data -p 127.0.0.1:7860:7860 flowcount-jetson \
    --input rtsp://192.168.1.20/stream --live --model yolo11n.engine
```

The dashboard is then at <http://localhost:7860>. For a USB camera, add `--device /dev/video0`
before `flowcount-jetson` and use `--input 0`.

## Speed

Ultralytics [measured](https://docs.ultralytics.com/guides/nvidia-jetson/#detailed-comparison-tables)
YOLO26n on an Orin Nano Super, at a picture size of 640. This is the time for the model alone.
Reading the video, tracking and drawing come on top. They have no such table for YOLO11n.

| | JetPack 6 | JetPack 7.2 |
|---|---|---|
| PyTorch (`.pt`) | 15.6 ms | 23.1 ms |
| TensorRT, half precision | 4.6 ms | 3.8 ms |

The board is slower in its default power mode. This lists the modes and picks the fastest:

```bash
grep "POWER_MODEL ID" /etc/nvpmodel.conf
sudo nvpmodel -m 2      # on an Orin Nano Super. On Orin NX and AGX Orin it is 0
sudo jetson_clocks
```

On an Orin Nano, mode 0 is the slow one with 15 watts.

## Cameras

USB cameras and `rtsp://` addresses should work as on any computer. Cameras on a ribbon cable
(CSI) don't. They need GStreamer, and the OpenCV that pip installs has none.
