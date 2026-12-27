"""
Clipping Routes Blueprint
API endpoints for Smart AI Clipping, Manual Timestamp Splitting,
Medium-Length Engagement Highlights, and Full Video Processing.
"""
import json
import os
import tempfile
import uuid
from pathlib import Path
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

from video_clipper.config import PipelineConfig, TranscriberConfig, AnalyzerConfig, ClipperConfig
from video_clipper.clipping.manual_splitter import (
    TimestampClip, parse_timestamp, parse_transcript_timestamps, split_by_timestamps
)
from video_clipper.media_management.downloader import (
    download_video_ranges, fetch_youtube_transcript, is_youtube_url
)
from video_clipper.clipping.engagement_analyzer import (
    EngagementConfig, EngagementAnalyzer, analyze_with_llm_for_engagement
)
from video_clipper.clipping.clipper import VideoClipper
from video_clipper.clipping.transcriber import transcribe
from video_clipper.clipping.full_video_processor import FullVideoConfig
from video_clipper.web.context import (
    get_job_state,
    set_job,
    get_full_video_job_state,
    get_video_library,
    UPLOAD_FOLDER,
    OUTPUT_FOLDER,
)
from video_clipper.web.job_manager import (
    start_smart_clip_job,
    start_full_video_job,
)

clipping_bp = Blueprint("clipping_api", __name__, url_prefix="/api")


@clipping_bp.route("/clip", methods=["POST"])
@clipping_bp.route("/smart-clip", methods=["POST"])
def start_smart_clipping():
    """Start an asynchronous Smart AI Clipping job."""
    job_id = str(uuid.uuid4())[:8]

    source_type = request.form.get("source_type", "upload")
    video_source_value = None
    custom_title = None

    if source_type == "library":
        video_id = request.form.get("video_id", "").strip()
        if not video_id:
            return jsonify({"error": "video_id is required for library source"}), 400
        video_source_value = video_id
    elif source_type == "url":
        url = request.form.get("url", "").strip()
        if not url:
            return jsonify({"error": "url is required for url source"}), 400
        video_source_value = url
        custom_title = request.form.get("title", "").strip() or None
    else:
        # File upload
        if "video" not in request.files:
            return jsonify({"error": "No video file uploaded"}), 400
        file = request.files["video"]
        if not file.filename:
            return jsonify({"error": "Empty filename"}), 400

        safe_name = f"{job_id}_{secure_filename(file.filename)}"
        save_path = os.path.join(UPLOAD_FOLDER, safe_name)
        file.save(save_path)
        video_source_value = save_path
        custom_title = request.form.get("title", "").strip() or Path(file.filename).stem

    # Build PipelineConfig from form fields
    model_size = request.form.get("whisper_model", "base")
    language = request.form.get("language") or None
    min_score = float(request.form.get("min_hook_score", 0.4))
    max_clips = int(request.form.get("max_clips", 10))
    min_dur = int(request.form.get("min_clip_duration", 15))
    max_dur = int(request.form.get("max_clip_duration", 60))
    crop_vertical = request.form.get("crop_vertical", "true").lower() == "true"
    fade_dur = float(request.form.get("fade_duration", 0.5))

    pipeline_cfg = PipelineConfig(
        transcriber=TranscriberConfig(model_size=model_size, language=language),
        analyzer=AnalyzerConfig(min_hook_score=min_score, max_clips=max_clips),
        clipper=ClipperConfig(
            min_clip_duration=min_dur,
            max_clip_duration=max_dur,
            crop_vertical=crop_vertical,
            fade_duration=fade_dur,
        ),
    )

    # Anti-copyright settings
    anti_copyright = request.form.get("anti_copyright", "false").lower() == "true"
    anti_copyright_config = {
        "zoom_percent": float(request.form.get("zoom_percent", 3.0)),
        "mirror_flip": request.form.get("mirror_flip", "false").lower() == "true",
        "color_grade": request.form.get("color_grade", "warm"),
        "grain_overlay": request.form.get("grain_overlay", "true").lower() == "true",
        "grain_intensity": float(request.form.get("grain_intensity", 0.04)),
        "speed_shift": float(request.form.get("speed_shift", 1.0)),
    }

    start_smart_clip_job(
        job_id=job_id,
        video_source_type=source_type,
        video_source_value=video_source_value,
        pipeline_config=pipeline_cfg,
        anti_copyright=anti_copyright,
        anti_copyright_config=anti_copyright_config,
        title=custom_title,
    )

    return jsonify({"job_id": job_id, "status": "running", "message": "Smart clip job started."})


@clipping_bp.route("/status/<job_id>", methods=["GET"])
def get_clipping_status(job_id: str):
    """Query progress and result of a smart clipping job."""
    state = get_job_state(job_id)
    if not state:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(state)


@clipping_bp.route("/youtube/transcript", methods=["POST"])
def get_youtube_transcript():
    """Fetch timestamped transcript for a YouTube URL or a library video."""
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or request.form.get("url") or "").strip()
    video_id = (data.get("video_id") or request.form.get("video_id") or "").strip()
    lang = (data.get("lang") or request.form.get("lang") or "").strip() or None

    if video_id:
        entry = get_video_library().get_video(video_id)
        if not entry:
            return jsonify({"error": f"Library video '{video_id}' not found"}), 404

        # Prefer fast, free YouTube captions when the library item came from YouTube
        if entry.source_url and is_youtube_url(entry.source_url):
            res = fetch_youtube_transcript(entry.source_url, lang=lang)
            if res.get("segments"):
                return jsonify(res)

        if not entry.file_path or not os.path.isfile(entry.file_path):
            return jsonify({"error": "Library video file is missing on disk"}), 404

        from video_clipper.media_management.downloader import _format_clock
        transcript = transcribe(entry.file_path, TranscriberConfig(model_size="base", language=lang))
        segments = [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in transcript.segments
            if s.text and s.text.strip()
        ]
        transcript_text = "\n".join(
            f"[{_format_clock(s['start'])} - {_format_clock(s['end'])}] {s['text']}"
            for s in segments
        )
        return jsonify({
            "title": entry.title,
            "language": transcript.language or (lang or "auto"),
            "duration": transcript.duration,
            "segments": segments,
            "transcript_text": transcript_text,
            "error": None if segments else "No speech detected in video.",
        })

    if not url or not is_youtube_url(url):
        return jsonify({"error": "Valid YouTube URL or library video_id is required"}), 400

    res = fetch_youtube_transcript(url, lang=lang)
    if res.get("error") and not res.get("segments"):
        return jsonify(res), 404
    return jsonify(res)


@clipping_bp.route("/manual-split", methods=["POST"])
def manual_split_video():
    """Split video (library file, local path, or direct YouTube URL) at exact timestamps or pasted transcript."""
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or request.form.get("url") or "").strip()
    video_id = (data.get("video_id") or request.form.get("video_id") or "").strip()
    video_path = (data.get("video_path") or request.form.get("video_path") or "").strip()
    transcript_text = (data.get("transcript_text") or request.form.get("transcript_text") or "").strip()

    crop_raw = data.get("crop_vertical", request.form.get("crop_vertical", True))
    if isinstance(crop_raw, str):
        crop_vertical = crop_raw.lower() == "true"
    else:
        crop_vertical = bool(crop_raw)

    raw_clips = data.get("clips")
    if raw_clips is None and request.form.get("clips"):
        try:
            raw_clips = json.loads(request.form.get("clips", "[]"))
        except json.JSONDecodeError:
            return jsonify({"error": "Invalid clips JSON"}), 400

    clip_objects = []
    if transcript_text:
        clip_objects = parse_transcript_timestamps(transcript_text)
        if not clip_objects:
            return jsonify({"error": "No valid timestamps found in pasted transcript"}), 400
    elif raw_clips:
        for c in raw_clips:
            try:
                start = parse_timestamp(str(c.get("start", 0)))
                end = parse_timestamp(str(c.get("end", 0)))
                label = (c.get("label") or "").strip() or None
                clip_objects.append(TimestampClip(start=start, end=end, label=label))
            except Exception as e:
                return jsonify({"error": f"Invalid timestamp: {e}"}), 400
    else:
        return jsonify({"error": "Provide at least one timestamp range or paste a timestamped transcript"}), 400

    job_id = str(uuid.uuid4())[:8]

    # Direct YouTube URL mode (no full video download)
    if url:
        if not is_youtube_url(url):
            return jsonify({"error": "Only valid YouTube URLs are supported for direct clipping"}), 400

        out_dir = os.path.join(OUTPUT_FOLDER, f"manual_yt_{job_id}")
        os.makedirs(out_dir, exist_ok=True)
        clipper = VideoClipper(ClipperConfig(crop_vertical=crop_vertical))
        results = []

        with tempfile.TemporaryDirectory(prefix="video_clipper_manual_") as temp_dir:
            downloaded = download_video_ranges(
                url, [(c.start, c.end) for c in clip_objects], temp_dir
            )
            for i, (clip, dl) in enumerate(zip(clip_objects, downloaded), 1):
                safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (clip.label or f"clip_{i:02d}"))[:40]
                out_name = f"{safe_label}_{clip.start:.0f}s-{clip.end:.0f}s.mp4"
                out_path = os.path.join(out_dir, out_name)
                slice_path = dl.get("file_path")

                if not slice_path or not os.path.isfile(slice_path):
                    results.append({
                        "clip_number": i,
                        "filename": out_name,
                        "start": clip.start,
                        "end": clip.end,
                        "duration": clip.duration,
                        "label": clip.label,
                        "success": False,
                        "error": dl.get("error") or "Range download failed",
                    })
                    continue

                src_info = clipper.get_video_info(slice_path)
                slice_dur = float(src_info.get("duration") or clip.duration)
                ok = clipper.cut_clip(slice_path, start=0.0, end=slice_dur, output_path=out_path, src_info=src_info)
                size_mb = round(os.path.getsize(out_path) / (1024 * 1024), 2) if ok and os.path.isfile(out_path) else 0.0
                results.append({
                    "clip_number": i,
                    "filename": out_name,
                    "output_path": out_path,
                    "url": f"/clips/{job_id}/{out_name}",
                    "start": clip.start,
                    "end": clip.end,
                    "duration": round(clip.duration, 2),
                    "label": clip.label,
                    "size_mb": size_mb,
                    "success": ok,
                    "error": None if ok else "FFmpeg cutting failed",
                })

        set_job(job_id, status="completed", output_dir=out_dir, clips=results)
        return jsonify({"success": True, "job_id": job_id, "results": results, "output_dir": out_dir})

    # Library or local file mode
    if video_id:
        entry = get_video_library().get_video(video_id)
        if not entry or not os.path.isfile(entry.file_path):
            return jsonify({"error": f"Library video '{video_id}' not found"}), 404
        video_path = entry.file_path

    if not video_path or not os.path.isfile(video_path):
        return jsonify({"error": "Valid video_id, video_path, or YouTube url is required"}), 400

    stem = Path(video_path).stem
    out_dir = os.path.join(OUTPUT_FOLDER, f"manual_{stem}_{job_id}")
    results = split_by_timestamps(video_path, clip_objects, out_dir, crop_vertical=crop_vertical)
    for r in results:
        if r.get("filename"):
            r["url"] = f"/clips/{job_id}/{r['filename']}"
    set_job(job_id, status="completed", output_dir=out_dir, clips=results)
    return jsonify({"success": True, "job_id": job_id, "results": results, "output_dir": out_dir})


@clipping_bp.route("/engagement-clips", methods=["POST"])
def extract_engagement_clips():
    """Analyze and extract medium-length (5-20 min) highlights."""
    data = request.get_json() or {}
    video_path = data.get("video_path", "").strip()

    if not video_path or not os.path.isfile(video_path):
        return jsonify({"error": "Valid video_path is required"}), 400

    min_dur = int(data.get("min_segment_duration", 300))
    max_dur = int(data.get("max_segment_duration", 1200))
    max_segs = int(data.get("max_segments", 5))

    cfg = EngagementConfig(
        min_segment_duration=min_dur,
        max_segment_duration=max_dur,
        max_segments=max_segs,
    )

    # Transcribe
    stem = Path(video_path).stem
    out_dir = os.path.join(OUTPUT_FOLDER, f"engagement_{stem}_{str(uuid.uuid4())[:6]}")
    os.makedirs(out_dir, exist_ok=True)

    transcript = transcribe(video_path, cache_dir=out_dir)

    analyzer = EngagementAnalyzer(cfg)
    segments = analyzer.analyze(transcript)

    # Cut clips
    clipper = VideoClipper()
    results = []
    for i, seg in enumerate(segments, 1):
        out_name = f"engagement_{i:02d}_{seg.start:.0f}s-{seg.end:.0f}s.mp4"
        out_path = os.path.join(out_dir, out_name)
        success = clipper.cut_clip(video_path, seg.start, seg.end, out_path)
        results.append({
            "segment_number": i,
            "title_hint": seg.title_hint,
            "summary": seg.summary,
            "start": seg.start,
            "end": seg.end,
            "duration": seg.duration,
            "score": seg.score,
            "reason": seg.reason,
            "output_path": out_path,
            "success": success,
        })

    return jsonify({"success": True, "segments": results, "output_dir": out_dir})


@clipping_bp.route("/process-full-video", methods=["POST"])
def process_full_length_video():
    """Start asynchronous full video enhancement processing."""
    data = request.get_json() or {}
    video_path = data.get("video_path", "").strip()

    if not video_path or not os.path.isfile(video_path):
        return jsonify({"error": "Valid video_path is required"}), 400

    job_id = str(uuid.uuid4())[:8]
    stem = Path(video_path).stem
    out_dir = os.path.join(OUTPUT_FOLDER, f"full_{stem}_{job_id}")

    config = FullVideoConfig(
        crop_vertical=data.get("crop_vertical", True),
        enable_subtitles=data.get("enable_subtitles", False),
        subtitle_model_size=data.get("subtitle_model_size", "base"),
        subtitle_language=data.get("subtitle_language"),
        enable_overlay=data.get("enable_overlay", False),
        overlay_text=data.get("overlay_text", ""),
        enable_thumbnail=data.get("enable_thumbnail", False),
        thumbnail_title=data.get("thumbnail_title", ""),
        enable_modulation=data.get("enable_modulation", False),
        modulation_preset=data.get("modulation_preset", ""),
    )

    start_full_video_job(job_id, video_path, out_dir, config)
    return jsonify({"job_id": job_id, "status": "running"})


@clipping_bp.route("/full-video-status/<job_id>", methods=["GET"])
def get_full_video_status(job_id: str):
    state = get_full_video_job_state(job_id)
    if not state:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(state)


@clipping_bp.route("/cancel/<job_id>", methods=["POST"])
def cancel_clipping_job(job_id: str):
    set_job(job_id, status="cancelled", message="Job cancelled by user.")
    return jsonify({"success": True})


@clipping_bp.route("/clips/list/<job_id>", methods=["GET"])
def list_clips_for_job(job_id: str):
    """List all extracted clips for a completed smart-clip job."""
    state = get_job_state(job_id)
    if not state:
        return jsonify({"error": "Job not found"}), 404

    clips = state.get("clips", [])
    output_dir = state.get("output_dir", "")
    return jsonify({
        "status": state.get("status", "unknown"),
        "job_id": job_id,
        "clips": clips,
        "clip_count": len(clips),
        "output_dir": output_dir,
    })


@clipping_bp.route("/clips/delete", methods=["POST", "DELETE"])
def delete_clip_file():
    """Delete a generated clip file from disk."""
    clip_path = request.form.get("clip_path") or request.args.get("clip_path")
    if not clip_path and request.is_json:
        clip_path = request.json.get("clip_path")

    if not clip_path:
        return jsonify({"error": "clip_path is required"}), 400

    if os.path.isfile(clip_path):
        try:
            os.remove(clip_path)
            return jsonify({"success": True})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return jsonify({"error": "Clip file not found"}), 404

