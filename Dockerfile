# The dashboard in a container. docs/docker.md explains how to use it.

FROM python:3.13-slim

ARG EXTRAS=web

WORKDIR /app
COPY pyproject.toml README.md LICENSE config.yaml ./
COPY flowcount ./flowcount

# The slim image has no screen libraries, so use the OpenCV build without windows.
RUN pip install --no-cache-dir ".[${EXTRAS}]" \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir opencv-python-headless

# The port that Hugging Face Spaces expects.
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request as r; r.urlopen('http://127.0.0.1:7860/healthz')"

ENTRYPOINT ["flowcount-web", "--host", "0.0.0.0", "--port", "7860"]
# Without options, visitors of the page can't change the lines.
CMD ["--read-only"]
