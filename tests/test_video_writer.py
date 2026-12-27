"""Saved video, with real but tiny files."""

import numpy as np
import pytest
from helpers import video_length

from flowcount.video_writer import VideoWriter

FPS, SIZE = 10, (64, 48)
FRAME = np.zeros((48, 64, 3), dtype=np.uint8)


@pytest.fixture
def writer(tmp_path):
    return VideoWriter(tmp_path / "out.mp4", FPS, SIZE)


@pytest.mark.parametrize("every", [1, 2, 5])
def test_skipped_frames_are_filled_with_copies(writer, every):
    for i in range(0, 51, every):  # 5 seconds
        writer.write(FRAME, 1000 + i / FPS)
    writer.close()
    assert video_length(writer.path) == 51


def test_camera_outage_is_cut_out(writer):
    for seconds in (0.0, 0.1, 0.2, 3600.0, 3600.1):
        writer.write(FRAME, seconds)
    writer.close()
    assert writer.frames_written == 5


def test_computer_clock_is_set_back(writer):
    for start in (1000, 400):
        for i in range(30):
            writer.write(FRAME, start + i / FPS)
    writer.close()
    assert video_length(writer.path) == 60


@pytest.mark.parametrize("fps", [119.947, 239.934])
def test_slow_motion_from_a_phone(tmp_path, fps):
    writer = VideoWriter(tmp_path / "slow.mp4", fps, SIZE)
    writer.write(FRAME, 0.0)
    writer.close()
    assert video_length(writer.path) == 1


def test_wrong_file_name(tmp_path):
    with pytest.raises(OSError, match="cannot write video"):
        VideoWriter(tmp_path / "no_extension", FPS, SIZE)


def test_full_disk(writer):
    class FullDisk:
        def write(self, frame):
            pass

        def release(self):
            writer.path.write_bytes(b"the first half of a video")

    writer._out = FullDisk()
    writer.write(FRAME, 0.0)
    with pytest.raises(OSError, match="Is the disk full"):
        writer.close()
