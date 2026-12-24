"""FlowCount: count traffic in a video, webcam or IP camera.

These are the parts the command line and the dashboard are made of. docs/examples.md
shows how to use them in your own code.
"""

from .analytics import (
    AlertWebhook,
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
    "AlertWebhook",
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
