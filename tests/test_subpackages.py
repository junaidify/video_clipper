"""Unit tests for newly modularized video_clipper subpackages."""
import os
import sys
import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from video_clipper.video_processing.video_modulator import (
    ModulationConfig, get_presets
)
from video_clipper.video_processing.video_editor import (
    EditConfig, EditResult, _map_transition
)
from video_clipper.media_management.library import (
    VideoEntry, VideoLibrary
)


class TestVideoProcessing:
    def test_modulation_presets(self):
        presets = get_presets()
        assert "stealth" in presets
        assert "cinematic" in presets
        assert "vibrant" in presets
        assert "warm_flip" in presets
        assert "maximum" in presets

    def test_edit_config_defaults(self):
        cfg = EditConfig()
        assert cfg.width == 1080
        assert cfg.height == 1920
        assert cfg.fps == 30
        assert cfg.color_correction is True
        assert cfg.ken_burns is True

    def test_map_transition(self):
        assert _map_transition("fade") == "fade"
        assert _map_transition("slide_left") == "slideleft"
        assert _map_transition("zoom") == "smoothup"


class TestMediaManagement:
    def test_library_operations(self, tmp_path):
        lib_dir = tmp_path / "test_lib"
        lib = VideoLibrary(str(lib_dir))

        # Create dummy video file
        dummy_vid = tmp_path / "dummy.mp4"
        dummy_vid.write_bytes(b"dummy data 12345678")

        entry = lib.add_video(str(dummy_vid), "Sample Video", source="upload")
        assert entry.title == "Sample Video"
        assert os.path.isfile(entry.file_path)

        retrieved = lib.get_video(entry.video_id)
        assert retrieved is not None
        assert retrieved.title == "Sample Video"

        stats = lib.get_library_stats()
        assert stats["total_videos"] == 1

        lib.delete_video(entry.video_id)
        assert lib.get_video(entry.video_id) is None
