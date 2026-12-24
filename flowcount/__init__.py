"""FlowCount: count traffic in a video, webcam or IP camera.

The same pieces the command line and the dashboard are made of, for use in your
own code. See "Use it from Python" in the README.
"""

from .analytics import (
    AnalyticsManager,
    Analyzer,
    CSVExporter,
    Event,
    EventClipRecorder,
    FrameContext,
    HeatmapAccumulator,
    LineCrossingCounter,
    LineStrip,
    SQLiteExporter,
    Zone,
)
from .detector import Detection, ObjectDetector
from .layout import Layout
from .pipeline import Pipeline, ProcessResult
from .tracker import Track, Tracker
from .video_source import VideoSource, VideoSourceError, create_video_source
from .video_writer import VideoWriter

__version__ = "0.6.0"

__all__ = [
    "AnalyticsManager",
    "Analyzer",
    "CSVExporter",
    "Detection",
    "Event",
    "EventClipRecorder",
    "FrameContext",
    "HeatmapAccumulator",
    "Layout",
    "LineCrossingCounter",
    "LineStrip",
    "ObjectDetector",
    "Pipeline",
    "ProcessResult",
    "SQLiteExporter",
    "Track",
    "Tracker",
    "VideoSource",
    "VideoSourceError",
    "VideoWriter",
    "Zone",
    "create_video_source",
]
