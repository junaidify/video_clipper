"""Tests for the YouTube URL clipping pipeline: heatmap peaks, overlap removal, bad JSON, temp cleanup."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from video_clipper.clipping.llm_analyzer import (
    pick_heatmap_peaks,
    remove_overlapping_clips,
    rank_and_deduplicate_clips,
    _parse_gemini_clips_json,
)
from video_clipper.config import PipelineConfig, AnalyzerConfig, ClipperConfig


class TestHeatmapPeakPicking:
    def test_ignores_first_15_seconds(self):
        heatmap = [
            {"start_time": 0.0, "end_time": 5.0, "value": 1.0},
            {"start_time": 5.0, "end_time": 10.0, "value": 0.95},
            {"start_time": 10.0, "end_time": 15.0, "value": 0.9},
            {"start_time": 15.0, "end_time": 20.0, "value": 0.3},
            {"start_time": 20.0, "end_time": 25.0, "value": 0.8},
            {"start_time": 25.0, "end_time": 30.0, "value": 0.4},
            {"start_time": 40.0, "end_time": 45.0, "value": 0.6},
            {"start_time": 45.0, "end_time": 50.0, "value": 0.2},
        ]
        peaks = pick_heatmap_peaks(heatmap, ignore_first_seconds=15.0)
        assert all(p["start"] >= 15.0 for p in peaks)
        assert peaks[0]["start"] == 20.0
        assert peaks[0]["value"] == 0.8

    def test_empty_heatmap_returns_empty(self):
        assert pick_heatmap_peaks([]) == []
        assert pick_heatmap_peaks(None) == []


class TestOverlapRemovalAndRanking:
    def test_removes_overlapping_clips_keeping_higher_score(self):
        clips = [
            {"start": 20.0, "end": 50.0, "score": 0.9, "hook_line": "best", "reason": "r1"},
            {"start": 35.0, "end": 65.0, "score": 0.7, "hook_line": "overlap", "reason": "r2"},
            {"start": 80.0, "end": 110.0, "score": 0.8, "hook_line": "second", "reason": "r3"},
        ]
        kept = remove_overlapping_clips(clips)
        assert len(kept) == 2
        assert kept[0]["hook_line"] == "best"
        assert kept[1]["hook_line"] == "second"

    def test_rank_with_and_without_heatmap(self):
        gemini_clips = [
            {"start": 20.0, "end": 45.0, "score": 0.8, "hook_line": "h1", "reason": "r1"},
            {"start": 60.0, "end": 85.0, "score": 0.75, "hook_line": "h2", "reason": "r2"},
        ]
        heatmap = [
            {"start_time": 60.0, "end_time": 70.0, "value": 1.0},
            {"start_time": 20.0, "end_time": 30.0, "value": 0.2},
        ]
        ranked, used_heatmap = rank_and_deduplicate_clips(gemini_clips, heatmap, max_clips=5)
        assert used_heatmap is True
        assert ranked[0]["hook_line"] == "h2"
        assert ranked[0]["score_source"] == "heatmap+gemini"

        ranked_no_hm, used_hm_false = rank_and_deduplicate_clips(gemini_clips, [], max_clips=5)
        assert used_hm_false is False
        assert ranked_no_hm[0]["score_source"] == "gemini_only"
        assert ranked_no_hm[0]["hook_line"] == "h1"


class TestBadJsonHandling:
    @pytest.mark.parametrize("bad_input", [
        "",
        "not valid json at all",
        "{'start': 10}",
        '{"unexpected": "object"}',
        "```json\n[broken\n```",
    ])
    def test_bad_json_returns_empty_list(self, bad_input):
        assert _parse_gemini_clips_json(bad_input, duration=300.0) == []

    def test_filters_invalid_durations_and_keeps_valid(self):
        payload = """[
            {"start": 10.0, "end": 18.0, "hook_line": "too short", "reason": "short", "score": 0.9},
            {"start": 20.0, "end": 95.0, "hook_line": "too long", "reason": "long", "score": 0.9},
            {"start": 30.0, "end": 55.0, "hook_line": "just right", "reason": "good", "score": 0.85}
        ]"""
        parsed = _parse_gemini_clips_json(payload, duration=300.0)
        assert len(parsed) == 1
        assert parsed[0]["hook_line"] == "just right"
        assert parsed[0]["start"] == 30.0
        assert parsed[0]["end"] == 55.0


class TestTempCleanupOnFailure:
    def test_temp_dir_deleted_when_range_download_fails(self, tmp_path):
        import main as cli_main

        created_temp_dirs = []
        orig_temp_dir = tempfile.TemporaryDirectory

        class TrackingTempDir(orig_temp_dir):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created_temp_dirs.append(Path(self.name))

        cfg = PipelineConfig(
            input_video="https://youtu.be/test1234567",
            output_dir=str(tmp_path / "out"),
            analyzer=AnalyzerConfig(max_clips=2),
            clipper=ClipperConfig(),
        )

        with patch("main.fetch_youtube_metadata", return_value={"title": "T", "duration": 120.0, "heatmap": [], "error": None}), \
             patch("main.analyze_youtube_with_gemini", return_value=[{"start": 20.0, "end": 45.0, "hook_line": "h", "reason": "r", "score": 0.9}]), \
             patch("main.VideoClipper"), \
             patch("main.tempfile.TemporaryDirectory", TrackingTempDir), \
             patch("main.download_video_ranges", side_effect=RuntimeError("network boom")):
            with pytest.raises(RuntimeError, match="network boom"):
                cli_main.run_youtube_pipeline("https://youtu.be/test1234567", cfg)

        assert len(created_temp_dirs) == 1
        assert not created_temp_dirs[0].exists()


class TestTranscriptParsingAndManualSplit:
    def test_parse_explicit_ranges(self):
        from video_clipper.clipping.manual_splitter import parse_transcript_timestamps

        text = """
        [01:12 - 01:45] Opening hook moment
        05:20-06:05 Best punchline
        1:05:10 to 1:05:40 Late highlight
        """
        clips = parse_transcript_timestamps(text)
        assert len(clips) == 3
        assert (clips[0].start, clips[0].end, clips[0].label) == (72.0, 105.0, "Opening hook moment")
        assert (clips[1].start, clips[1].end, clips[1].label) == (320.0, 365.0, "Best punchline")
        assert (clips[2].start, clips[2].end, clips[2].label) == (3910.0, 3940.0, "Late highlight")

    def test_parse_single_timestamp_lines(self):
        from video_clipper.clipping.manual_splitter import parse_transcript_timestamps

        text = "[00:30] First part\n[01:00] Second part\n[01:40] Third part"
        clips = parse_transcript_timestamps(text, default_clip_duration=25.0)
        assert len(clips) == 3
        assert (clips[0].start, clips[0].end) == (30.0, 60.0)
        assert (clips[1].start, clips[1].end) == (60.0, 100.0)
        assert (clips[2].start, clips[2].end) == (100.0, 125.0)

    def test_parse_json3_and_vtt_subtitles(self):
        from video_clipper.media_management.downloader import (
            _parse_json3_subtitles,
            _parse_vtt_or_srt_subtitles,
        )

        json3 = '{"events": [{"tStartMs": 12000, "dDurationMs": 3000, "segs": [{"utf8": "Hello world"}]}]}'
        segs = _parse_json3_subtitles(json3)
        assert len(segs) == 1
        assert segs[0]["start"] == 12.0
        assert segs[0]["end"] == 15.0
        assert segs[0]["text"] == "Hello world"

        vtt = "WEBVTT\n\n00:01:05.000 --> 00:01:08.500\n<b>Test line</b>\n"
        vsegs = _parse_vtt_or_srt_subtitles(vtt)
        assert len(vsegs) == 1
        assert vsegs[0]["start"] == 65.0
        assert vsegs[0]["end"] == 68.5
        assert vsegs[0]["text"] == "Test line"
