#!/usr/bin/env python3
"""
Video Auto-Clipper CLI Entry Point
==================================
Analyzes video content (via transcript), detects compelling hook-worthy moments,
and automatically splits the video into short vertical clips optimized for
TikTok / Instagram Reels / YouTube Shorts.

Usage:
  python main.py path/to/video.mp4
  python main.py path/to/video.mp4 --output ./my_clips --max-clips 5
  python main.py path/to/video.mp4 --model medium --no-crop --min-duration 20
"""
import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

from video_clipper.config import (
    PipelineConfig,
    TranscriberConfig,
    AnalyzerConfig,
    ClipperConfig,
)
from video_clipper.clipping.transcriber import transcribe, Transcript
from video_clipper.clipping.analyzer import ContentAnalyzer
from video_clipper.clipping.clipper import VideoClipper, ClipResult
from video_clipper.clipping.llm_analyzer import (
    analyze_youtube_with_gemini,
    pick_heatmap_peaks,
    rank_and_deduplicate_clips,
)
from video_clipper.media_management.downloader import (
    download_video_ranges,
    fetch_youtube_metadata,
    is_youtube_url,
)


def setup_logging(verbose: bool = True):
    """Configure logging level and format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def print_banner():
    """Print startup banner."""
    print("""
╔══════════════════════════════════════════════════╗
║           VIDEO AUTO-CLIPPER                     ║
║  Transcript Analysis → Hook Detection → Split    ║
║  Output: 9:16 Vertical Clips for Social Media    ║
╚══════════════════════════════════════════════════╝
    """)


def print_summary(results: list, output_dir: str, elapsed: float):
    """Print final summary to console."""
    success = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    print("\n" + "=" * 55)
    print("  EXTRACTION COMPLETE")
    print("=" * 55)
    print(f"  Clips created:  {len(success)}")
    if failed:
        print(f"  Failed:         {len(failed)}")
    print(f"  Output folder:  {output_dir}")
    print(f"  Time elapsed:   {elapsed:.1f}s\n")

    if success:
        print("  Generated clips:")
        for r in success:
            print(
                f"    [{r.clip_number:02d}] {r.start:.1f}s - {r.end:.1f}s "
                f"({r.duration:.0f}s) score={r.score:.3f}"
            )
            print(f"         Reason: {r.reason}")
            print(f"         File: {Path(r.output_path).name}\n")

    if failed:
        print("  Failed clips:")
        for r in failed:
            print(f"    [{r.clip_number:02d}] Error: {r.error}")

    print("=" * 55)


def run_pipeline(config: PipelineConfig):
    """Execute the video analysis + clipping pipeline."""
    logger = logging.getLogger("pipeline")
    start_time = time.time()

    video_path = config.input_video
    output_dir = config.output_dir

    if not Path(video_path).exists():
        logger.error(f"Video file not found: {video_path}")
        sys.exit(1)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Transcribe
    print("\n[1/3] TRANSCRIBING VIDEO...")
    print(f"  Model: {config.transcriber.model_size}")
    print("  Processing audio...\n")

    transcript = transcribe(
        video_path=video_path,
        config=config.transcriber,
        cache_dir=str(Path(output_dir) / "cache"),
    )

    print(f"  Transcription done: {len(transcript.segments)} segments")
    print(f"  Language detected: {transcript.language}")
    print(f"  Video duration: {transcript.duration:.0f}s ({transcript.duration / 60:.1f} min)\n")

    if config.save_analysis:
        transcript_path = str(Path(output_dir) / "transcript.json")
        transcript.save(transcript_path)
        text_path = str(Path(output_dir) / "transcript.txt")
        with open(text_path, "w", encoding="utf-8") as f:
            for seg in transcript.segments:
                ts = f"[{seg.start:.1f}s - {seg.end:.1f}s]"
                f.write(f"{ts} {seg.text}\n")
        print(f"  Transcript saved: {transcript_path}")

    # 2. Analyze
    print("\n[2/3] ANALYZING CONTENT FOR HOOKS...")
    analyzer = ContentAnalyzer(config.analyzer)
    candidates = analyzer.analyze(transcript)

    if not candidates:
        print("  No hook-worthy moments found above threshold.")
        print(f"  Try lowering min_hook_score (currently {config.analyzer.min_hook_score})")
        sys.exit(0)

    print(f"  Found {len(candidates)} clip candidates:\n")
    for i, c in enumerate(candidates, 1):
        print(f"  [{i}] {c.start:.1f}s - {c.end:.1f}s (score={c.score:.3f}, reason={c.reason})")
        print(f"      \"{c.hook_text[:100]}...\"\n")

    if config.save_analysis:
        analysis_path = str(Path(output_dir) / "analysis.json")
        analyzer.save_analysis(candidates, analysis_path)

    # 3. Clip
    print("\n[3/3] SPLITTING VIDEO INTO CLIPS...")
    print(f"  Format: {'9:16 vertical' if config.clipper.crop_vertical else 'original aspect ratio'}")
    print(f"  Duration: {config.clipper.min_clip_duration}-{config.clipper.max_clip_duration}s")
    print(f"  Quality: CRF {config.clipper.video_quality}\n")

    clipper = VideoClipper(config.clipper)
    results = clipper.process_clips(
        video_path=video_path,
        candidates=candidates,
        output_dir=output_dir,
    )

    if config.save_analysis:
        results_path = str(Path(output_dir) / "results.json")
        clipper.save_results(results, results_path)

    elapsed = time.time() - start_time
    print_summary(results, output_dir, elapsed)
    return results


def run_youtube_pipeline(url: str, config: PipelineConfig):
    """Execute the YouTube URL -> Heatmap + Gemini -> Range Download -> 9:16 Clip pipeline."""
    start_time = time.time()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    max_clips = config.analyzer.max_clips

    print("\n[1/4] FETCHING YOUTUBE METADATA (NO FULL DOWNLOAD)...")
    meta = fetch_youtube_metadata(url)
    if meta.get("error"):
        print(f"  Error fetching metadata: {meta['error']}")
        sys.exit(1)

    duration = float(meta.get("duration") or 0.0)
    heatmap = meta.get("heatmap") or []
    print(f"  Title:    {meta.get('title', 'Unknown')}")
    print(f"  Duration: {duration:.1f}s")

    peaks = pick_heatmap_peaks(heatmap, ignore_first_seconds=15.0)
    if peaks:
        print(f"  Heatmap:  {len(peaks)} replay peaks found (ignoring first 15s)")
    else:
        print("  Heatmap:  not available (will rank using Gemini score only)")

    print("\n[2/4] ANALYZING VIDEO WITH GEMINI...")
    try:
        gemini_clips = analyze_youtube_with_gemini(
            youtube_url=url,
            duration=duration,
            max_clips=max_clips,
            heatmap_peaks=peaks,
        )
    except Exception as exc:
        print(f"  Gemini analysis failed: {exc}")
        sys.exit(1)

    if not gemini_clips:
        print("  No valid 15-60s clips returned by Gemini.")
        sys.exit(0)

    ranked, used_heatmap = rank_and_deduplicate_clips(
        gemini_clips=gemini_clips,
        heatmap=heatmap,
        max_clips=max_clips,
        ignore_first_seconds=15.0,
    )
    if not used_heatmap:
        print("  Note: No heatmap data for this video — ranked with Gemini score only.")

    print(f"  Selected {len(ranked)} non-overlapping clips:")
    for i, c in enumerate(ranked, 1):
        print(
            f"    [{i}] {c['start']:.1f}s - {c['end']:.1f}s ({c['end'] - c['start']:.0f}s) "
            f"score={c['score']:.3f} [{c['score_source']}]"
        )
        print(f"        Hook: {c['hook_line']}")
        print(f"        Reason: {c['reason']}")

    print("\n[3/4] DOWNLOADING ONLY CHOSEN RANGES INTO TEMP WORKSPACE...")
    clipper = VideoClipper(config.clipper)
    results = []
    clips_manifest = []

    with tempfile.TemporaryDirectory(prefix="video_clipper_") as temp_dir:
        ranges = [(c["start"], c["end"]) for c in ranked]
        downloaded = download_video_ranges(url, ranges, temp_dir)

        print("\n[4/4] RENDERING 9:16 CLIPS...")
        for i, (cand, dl) in enumerate(zip(ranked, downloaded), 1):
            slice_path = dl.get("file_path")
            out_filename = f"clip_{i:02d}_{cand['start']:.0f}s-{cand['end']:.0f}s.{config.clipper.output_format}"
            out_path = str(output_dir / out_filename)

            if not slice_path or not Path(slice_path).is_file():
                results.append(ClipResult(
                    clip_number=i,
                    output_path=out_path,
                    start=cand["start"],
                    end=cand["end"],
                    duration=cand["end"] - cand["start"],
                    score=cand["score"],
                    reason=cand["reason"],
                    hook_text=cand["hook_line"],
                    success=False,
                    error=dl.get("error") or "Range download failed",
                ))
                continue

            src_info = clipper.get_video_info(slice_path)
            slice_dur = min(float(src_info.get("duration") or (cand["end"] - cand["start"])), 60.0)
            ok = clipper.cut_clip(
                slice_path,
                start=0.0,
                end=slice_dur,
                output_path=out_path,
                src_info=src_info,
            )
            size_mb = round(Path(out_path).stat().st_size / (1024 * 1024), 2) if ok and Path(out_path).is_file() else 0.0
            results.append(ClipResult(
                clip_number=i,
                output_path=out_path,
                start=cand["start"],
                end=cand["end"],
                duration=round(cand["end"] - cand["start"], 2),
                score=cand["score"],
                reason=cand["reason"],
                hook_text=cand["hook_line"],
                success=ok,
                error=None if ok else "FFmpeg rendering failed",
                file_size_mb=size_mb,
            ))
            if ok:
                clips_manifest.append({
                    "clip_number": i,
                    "file": out_filename,
                    "start": cand["start"],
                    "end": cand["end"],
                    "duration": round(cand["end"] - cand["start"], 2),
                    "hook_line": cand["hook_line"],
                    "reason": cand["reason"],
                    "score": cand["score"],
                    "gemini_score": cand["gemini_score"],
                    "heatmap_strength": cand["heatmap_strength"],
                    "score_source": cand["score_source"],
                })

    manifest_path = output_dir / "clips.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(clips_manifest, f, indent=2, ensure_ascii=False)
    print(f"  Saved manifest: {manifest_path}")

    elapsed = time.time() - start_time
    print_summary(results, str(output_dir), elapsed)
    return results


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Video Auto-Clipper: Analyze content and split into viral short clips",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("video", help="Path to input video file or YouTube URL")
    parser.add_argument("-o", "--output", default="./clips_output", help="Output directory (default: ./clips_output)")
    parser.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium", "large"], help="Whisper model (default: base)")
    parser.add_argument("--language", default=None, help="Language code (e.g., 'en')")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Computation device (default: auto)")
    parser.add_argument("--max-clips", type=int, default=10, help="Maximum clips to extract (default: 10)")
    parser.add_argument("--min-score", type=float, default=0.4, help="Minimum hook score threshold 0-1 (default: 0.4)")
    parser.add_argument("--min-duration", type=int, default=15, help="Minimum clip duration in seconds (default: 15)")
    parser.add_argument("--max-duration", type=int, default=60, help="Maximum clip duration in seconds (default: 60)")
    parser.add_argument("--no-crop", action="store_true", help="Keep original aspect ratio (do not 9:16 crop)")
    parser.add_argument("--quality", type=int, default=23, help="CRF quality (default: 23)")
    parser.add_argument("--no-fade", action="store_true", help="Disable fade transitions")
    parser.add_argument("--no-save", action="store_true", help="Do not save intermediate analysis JSON")
    parser.add_argument("-q", "--quiet", action="store_true", help="Minimal logging")

    return parser.parse_args()


def main():
    """CLI Main."""
    load_dotenv()
    args = parse_args()
    print_banner()
    setup_logging(verbose=not args.quiet)

    config = PipelineConfig(
        input_video=args.video,
        output_dir=args.output,
        transcriber=TranscriberConfig(
            model_size=args.model,
            language=args.language,
            device=args.device,
        ),
        analyzer=AnalyzerConfig(
            min_hook_score=args.min_score,
            max_clips=args.max_clips,
        ),
        clipper=ClipperConfig(
            min_clip_duration=args.min_duration,
            max_clip_duration=args.max_duration,
            crop_vertical=not args.no_crop,
            video_quality=args.quality,
            fade_duration=0 if args.no_fade else 0.5,
        ),
        save_analysis=not args.no_save,
        verbose=not args.quiet,
    )

    if is_youtube_url(args.video):
        run_youtube_pipeline(args.video, config)
    else:
        run_pipeline(config)


if __name__ == "__main__":
    main()
