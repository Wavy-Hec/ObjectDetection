"""Reads config.yaml. Every setting has a default, so the file is optional.

A mistake is an error that names the setting. Otherwise nobody would notice a typo.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .tracker import LOOKALIKES

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.yaml")

Share = float  # a number from 0 to 1
PictureSize = int  # YOLO works on blocks of 32 pixels


@dataclass
class DetectorConfig:
    model_name: str = "yolo11n.pt"
    confidence_threshold: Share = 0.20
    image_size: PictureSize = 640
    device: str = "auto"
    use_half: bool = True
    min_box_size: int = 20
    nms_iou: Share = 0.5
    target_classes: list[str] | None = None


@dataclass
class TrackerConfig:
    max_age: int = 30
    min_hits: int = 3
    iou_threshold: Share = 0.3
    class_aware: bool = True
    lookalikes: list[str] = field(default_factory=lambda: list(LOOKALIKES))
    track_high_thresh: Share = 0.35
    track_low_thresh: Share = 0.1
    output_coast: int = 1


@dataclass
class VisualizationConfig:
    show_trails: bool = False


@dataclass
class VideoConfig:
    output_path: str | None = None
    display: bool = True
    fps_limit: float | None = None
    clip_seconds_before: float = 2.0
    clip_seconds_after: float = 3.0
    webcam_width: int = 1280
    webcam_height: int = 720
    webcam_fps: float = 30


@dataclass
class AppConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    video: VideoConfig = field(default_factory=VideoConfig)

    @classmethod
    def from_dict(cls, data: Any) -> AppConfig:
        """Defaults, with the given settings on top. Raises ValueError for any mistake."""
        config = cls()
        sections = [f.name for f in fields(cls)]
        if not isinstance(data or {}, dict):
            raise ValueError(f"expected the sections {', '.join(sections)}, got {data!r}")
        for section, settings in (data or {}).items():
            if section not in sections:
                raise ValueError(f"no section {section!r}; there are {', '.join(sections)}")
            if not isinstance(settings or {}, dict):
                raise ValueError(f"{section} should contain settings, got {settings!r}")
            for name, value in (settings or {}).items():
                config.set(section, name, value)
        return config

    def set(self, section: str, name: str, value: Any) -> None:
        """Change one setting. Raises ValueError if there is no such setting, or no such value."""
        target = getattr(self, section)
        kinds = {f.name: str(f.type) for f in fields(target)}
        if name not in kinds:
            raise ValueError(f"{section} has no setting {name!r}; it has {', '.join(kinds)}")
        may_be_empty = kinds[name].endswith(" | None")
        fits, description = KINDS[kinds[name].removesuffix(" | None")]
        if not (fits(value) or (value is None and may_be_empty)):
            raise ValueError(f"{section}.{name} should be {description}, got {value!r}")
        setattr(target, name, value)


# What may be written for each kind of setting, and how to describe it.
KINDS = {
    "bool": (lambda v: isinstance(v, bool), "true or false"),
    "int": (lambda v: type(v) is int and v >= 0, "a whole number, 0 or more"),
    "float": (lambda v: type(v) in (int, float) and v >= 0, "a number, 0 or more"),
    "Share": (lambda v: type(v) in (int, float) and 0 <= v <= 1, "a number from 0 to 1"),
    "PictureSize": (lambda v: type(v) is int and v >= 32, "a whole number, 32 or more"),
    "str": (lambda v: isinstance(v, str), "text"),
    "list[str]": (
        lambda v: isinstance(v, list) and all(isinstance(item, str) for item in v),
        "a list, like [car, truck]",
    ),
}


def load_config(path: str | Path | None = None) -> AppConfig:
    """Read a config file.

    Without a path it uses ./config.yaml if there is one, else the defaults.
    A path that was asked for must exist.
    """
    if path is None and not DEFAULT_CONFIG_PATH.exists():
        return AppConfig()
    path = Path(path or DEFAULT_CONFIG_PATH)
    try:
        config = AppConfig.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise ValueError(f"no such config file: {path}") from None
    except (ValueError, yaml.YAMLError) as problem:
        raise ValueError(f"{path}: {problem}") from problem
    logger.info("Settings from %s", path)
    return config
