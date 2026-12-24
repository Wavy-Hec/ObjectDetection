# FlowCount in Docker

This shows the sample clip at <http://localhost:7860>:

```bash
docker build -t flowcount .
docker run --rm -p 127.0.0.1:7860:7860 flowcount
```

To count with your own camera, build the image with YOLO. It then takes 10 GB.

```bash
docker build --build-arg EXTRAS=web,yolo -t flowcount .
docker run --rm -p 127.0.0.1:7860:7860 -v "$PWD:/data" flowcount \
    --input rtsp://192.168.1.20/stream --live --layout /data/camera.yaml
```

Lines you draw are saved in the current folder, as `camera.yaml`. To let others in your
network open the page, leave out `127.0.0.1:` and add `--read-only`.
