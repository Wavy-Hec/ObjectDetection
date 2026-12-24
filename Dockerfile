# The dashboard in a container.
#
#   docker build -t flowcount .
#   docker run --rm -p 127.0.0.1:7860:7860 flowcount
#
# That shows the sample clip at http://localhost:7860. To count your own video or
# camera, include YOLO (which makes the image much larger):
#
#   docker build --build-arg EXTRAS=web,yolo -t flowcount .
#   docker run --rm -p 127.0.0.1:7860:7860 flowcount --input rtsp://camera/stream --live

FROM python:3.13-slim

ARG EXTRAS=web

WORKDIR /app
COPY pyproject.toml README.md LICENSE config.yaml ./
COPY flowcount ./flowcount

# The slim image has no screen libraries, so use the OpenCV build without windows.
RUN pip install --no-cache-dir ".[${EXTRAS}]" \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir opencv-python-headless

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request as r; r.urlopen('http://127.0.0.1:7860/healthz')"

ENTRYPOINT ["flowcount-web", "--host", "0.0.0.0", "--port", "7860"]
# Used when no options are given: nobody who can reach the page may edit the lines.
CMD ["--read-only"]
