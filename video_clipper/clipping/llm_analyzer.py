"""
LLM Hook Analyzer Module
Optional fallback/enhancement layer using multi-provider LLM APIs:
- Groq (fast, free tier: llama-3.3-70b, mixtral-8x7b)
- Google Gemini (gemini-3.8-flash, gemini-1.5-pro)
- NVIDIA NIM (free trial: meta/llama-3.1-70b-instruct)
- OpenAI-compatible endpoints
"""
import json
import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


def get_gemini_model() -> str:
    """Return configured Gemini model name from GEMINI_MODEL env var or default."""
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


@dataclass
class LLMConfig:
    """Configuration for LLM-based hook detection."""
    # Provider keys (read from env or passed directly)
    groq_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    nvidia_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    # Model preferences per provider
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_model: str = field(default_factory=get_gemini_model)
    nvidia_model: str = "meta/llama-3.1-70b-instruct"
    openai_model: str = "gpt-4o-mini"

    # Preferred provider order
    provider_priority: List[str] = None

    def __post_init__(self):
        if self.provider_priority is None:
            self.provider_priority = ["groq", "gemini", "nvidia", "openai"]

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load API keys from environment variables."""
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            nvidia_api_key=os.getenv("NVIDIA_API_KEY") or os.getenv("NVIDIA_NIM_API_KEY"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )

    @property
    def preferred_provider(self) -> str:
        for p in (self.provider_priority or ["groq", "gemini", "nvidia", "openai"]):
            if getattr(self, f"{p}_api_key", None):
                return p
        return "none"

    def has_any_key(self) -> bool:
        """Check if at least one LLM provider is configured."""
        return bool(
            self.groq_api_key or self.gemini_api_key or
            self.nvidia_api_key or self.openai_api_key
        )


HOOK_DETECTION_SYSTEM_PROMPT = """You are an expert short-form video editor and viral content strategist.
Your job is to analyze video transcripts and identify the absolute BEST moments to clip into 15-60 second standalone clips for TikTok, Instagram Reels, and YouTube Shorts.

For each clip candidate, you must identify:
1. Exact start and end timestamps (in seconds)
2. The hook opener sentence (the first 3-5 seconds that stops the scroll)
3. Why this moment will perform well (psychological trigger, emotional peak, secret, value bomb, controversy)
4. A virality score from 0.0 to 1.0

Rules for clips:
- Duration MUST be between 15 and 60 seconds
- The clip MUST start with a strong hook (question, bold claim, story opener, contradiction)
- The clip MUST deliver on the hook's promise (complete thought / insight)
- Clips should NOT cut off mid-sentence
- Prioritize: high emotion, surprising facts, counter-intuitive advice, actionable frameworks, memorable stories

Output format: Return ONLY a valid JSON array of objects, with no surrounding text or markdown formatting.
Each object must have these exact keys:
[
  {
    "start": 12.5,
    "end": 45.0,
    "hook_text": "Here's the secret nobody tells you about...",
    "reason": "Contradiction hook followed by actionable 3-step framework",
    "score": 0.92
  }
]"""


def _call_groq(transcript_text: str, config: LLMConfig, max_clips: int) -> Optional[str]:
    """Call Groq API for hook detection."""
    try:
        from groq import Groq
        client = Groq(api_key=config.groq_api_key)

        prompt = f"Analyze this transcript and find up to {max_clips} viral clip candidates:\n\n{transcript_text}"

        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": HOOK_DETECTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model=config.groq_model,
            temperature=0.3,
            max_tokens=2048,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        logger.warning(f"Groq API call failed: {e}")
        return None


def _call_gemini(transcript_text: str, config: LLMConfig, max_clips: int) -> Optional[str]:
    """Call Google Gemini API for hook detection."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=config.gemini_api_key)

        model = genai.GenerativeModel(
            model_name=config.gemini_model,
            system_instruction=HOOK_DETECTION_SYSTEM_PROMPT,
        )

        prompt = f"Analyze this transcript and find up to {max_clips} viral clip candidates:\n\n{transcript_text}"
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.3, "max_output_tokens": 2048}
        )
        return response.text
    except Exception as e:
        logger.warning(f"Gemini API call failed: {e}")
        return None


def _call_nvidia(transcript_text: str, config: LLMConfig, max_clips: int) -> Optional[str]:
    """Call NVIDIA NIM API (OpenAI-compatible) for hook detection."""
    try:
        from openai import OpenAI
        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=config.nvidia_api_key,
        )

        prompt = f"Analyze this transcript and find up to {max_clips} viral clip candidates:\n\n{transcript_text}"

        completion = client.chat.completions.create(
            model=config.nvidia_model,
            messages=[
                {"role": "system", "content": HOOK_DETECTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=2048,
        )
        return completion.choices[0].message.content
    except Exception as e:
        logger.warning(f"NVIDIA NIM API call failed: {e}")
        return None


def _call_openai(transcript_text: str, config: LLMConfig, max_clips: int) -> Optional[str]:
    """Call standard OpenAI API for hook detection."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=config.openai_api_key)

        prompt = f"Analyze this transcript and find up to {max_clips} viral clip candidates:\n\n{transcript_text}"

        completion = client.chat.completions.create(
            model=config.openai_model,
            messages=[
                {"role": "system", "content": HOOK_DETECTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=2048,
        )
        return completion.choices[0].message.content
    except Exception as e:
        logger.warning(f"OpenAI API call failed: {e}")
        return None


# Dispatch table
_PROVIDERS = {
    "groq": (_call_groq, lambda c: c.groq_api_key),
    "gemini": (_call_gemini, lambda c: c.gemini_api_key),
    "nvidia": (_call_nvidia, lambda c: c.nvidia_api_key),
    "openai": (_call_openai, lambda c: c.openai_api_key),
}


def _parse_llm_response(raw_response: str) -> List[dict]:
    """Clean and parse LLM JSON response into list of dicts."""
    text = raw_response.strip()

    # Strip markdown code blocks if present
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        data = json.loads(text)
        if isinstance(data, list):
            # Validate each candidate
            valid = []
            for item in data:
                if (
                    isinstance(item, dict) and
                    "start" in item and "end" in item and
                    isinstance(item["start"], (int, float)) and
                    isinstance(item["end"], (int, float)) and
                    item["end"] > item["start"]
                ):
                    valid.append({
                        "start": float(item["start"]),
                        "end": float(item["end"]),
                        "hook_text": str(item.get("hook_text", "")),
                        "reason": str(item.get("reason", "LLM-identified viral moment")),
                        "score": float(item.get("score", 0.7)),
                    })
            return valid
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON response: {e}\nRaw text: {text[:200]}...")

    return []


def analyze_with_llm(
    transcript,
    config: Optional[LLMConfig] = None,
    max_clips: int = 10,
) -> List[dict]:
    """
    Run LLM-powered hook analysis on a transcript.
    Tries providers in configured priority order with automatic fallback.

    Args:
        transcript: Transcript object with segments.
        config: LLMConfig with API keys (loads from env if None).
        max_clips: Maximum candidates to request.

    Returns:
        List of dicts: [{"start": float, "end": float, "hook_text": str, "reason": str, "score": float}]
    """
    if config is None:
        config = LLMConfig.from_env()

    if not config.has_any_key():
        logger.info("No LLM API keys configured — skipping LLM hook analysis.")
        return []

    # Format transcript with timestamps for LLM input
    lines = []
    for s in transcript.segments:
        lines.append(f"[{s.start:.1f}s -> {s.end:.1f}s] {s.text}")
    transcript_text = "\n".join(lines)

    # Try each configured provider in priority order
    for provider_name in config.provider_priority:
        if provider_name not in _PROVIDERS:
            continue

        caller_fn, key_getter = _PROVIDERS[provider_name]
        if not key_getter(config):
            continue

        logger.info(f"Attempting hook analysis with LLM provider: '{provider_name}'...")
        raw_result = caller_fn(transcript_text, config, max_clips)

        if raw_result:
            candidates = _parse_llm_response(raw_result)
            if candidates:
                logger.info(
                    f"LLM provider '{provider_name}' returned {len(candidates)} valid clip candidates."
                )
                return candidates

        logger.warning(f"Provider '{provider_name}' returned no valid candidates, trying fallback...")

    logger.warning("All configured LLM providers failed or returned no candidates.")
    return []


def pick_heatmap_peaks(
    heatmap: list[dict],
    ignore_first_seconds: float = 15.0,
    max_peaks: int = 10,
) -> list[dict]:
    """
    Extract top Most Replayed peaks from a yt-dlp heatmap list,
    ignoring the first *ignore_first_seconds* (which can be inflated).
    """
    if not heatmap:
        return []

    filtered = []
    for entry in heatmap:
        try:
            start = float(entry.get("start_time", 0.0))
            end = float(entry.get("end_time", 0.0))
            value = float(entry.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        if start < ignore_first_seconds or end <= start:
            continue
        filtered.append({"start": start, "end": end, "value": max(0.0, min(1.0, value))})

    if not filtered:
        return []

    # Identify local maxima; fall back to all filtered entries if flat/short
    peaks = []
    for i, item in enumerate(filtered):
        prev_val = filtered[i - 1]["value"] if i > 0 else -1.0
        next_val = filtered[i + 1]["value"] if i < len(filtered) - 1 else -1.0
        if item["value"] >= prev_val and item["value"] >= next_val:
            peaks.append(item)

    if not peaks:
        peaks = list(filtered)

    peaks.sort(key=lambda p: p["value"], reverse=True)
    return peaks[:max_peaks]


def remove_overlapping_clips(
    clips: list[dict],
    min_gap: float = 0.0,
) -> list[dict]:
    """
    Greedily keep highest-scoring clips and drop any candidate that overlaps
    an already-selected clip (within *min_gap* seconds).
    """
    if not clips:
        return []

    sorted_clips = sorted(clips, key=lambda c: float(c.get("score", 0.0)), reverse=True)
    kept = []
    for cand in sorted_clips:
        c_start = float(cand["start"])
        c_end = float(cand["end"])
        overlaps = any(
            not (c_end + min_gap <= float(k["start"]) or c_start >= float(k["end"]) + min_gap)
            for k in kept
        )
        if not overlaps:
            kept.append(cand)
    return kept


def _parse_gemini_clips_json(raw_text: str, duration: float = 0.0) -> list[dict]:
    """Parse and validate structured JSON clips from Gemini response."""
    if not raw_text or not isinstance(raw_text, str):
        return []
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning(f"Invalid JSON from Gemini: {exc}")
        return []

    if isinstance(data, dict) and "clips" in data:
        data = data["clips"]
    if not isinstance(data, list):
        return []

    valid = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
            score = float(item.get("score", 0.7))
        except (KeyError, TypeError, ValueError):
            continue

        if start < 0 or end <= start:
            continue
        if duration > 0 and end > duration:
            end = duration
        clip_len = end - start
        if clip_len < 15.0 or clip_len > 60.0:
            continue

        hook_line = str(item.get("hook_line") or item.get("hook_text") or "").strip()
        reason = str(item.get("reason") or "Engaging moment").strip()
        valid.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "hook_line": hook_line,
            "reason": reason,
            "score": round(max(0.0, min(1.0, score)), 4),
        })
    return valid


def analyze_youtube_with_gemini(
    youtube_url: str,
    duration: float = 0.0,
    max_clips: int = 5,
    heatmap_peaks: Optional[list[dict]] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> list[dict]:
    """
    Send a YouTube URL directly to the Gemini API (google-genai SDK) with
    structured JSON output to identify 15-60s engaging moments.
    """
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is required to analyze YouTube URLs with Gemini.")

    model_name = (model or get_gemini_model()).strip()

    from google import genai
    from google.genai import types
    from pydantic import BaseModel, Field

    class ClipMoment(BaseModel):
        start: float = Field(description="Start timestamp in seconds")
        end: float = Field(description="End timestamp in seconds")
        hook_line: str = Field(description="Opening hook line spoken in the first 3-5 seconds")
        reason: str = Field(description="Why this clip is engaging")
        score: float = Field(description="Engagement score from 0.0 to 1.0")

    heatmap_hint = ""
    if heatmap_peaks:
        peaks_str = ", ".join(f"{p['start']:.0f}s-{p['end']:.0f}s (replay={p['value']:.2f})" for p in heatmap_peaks[:8])
        heatmap_hint = f"\nViewer Most-Replayed peaks (use as hints alongside content): {peaks_str}\n"

    duration_hint = f"Total video duration is {duration:.1f} seconds.\n" if duration > 0 else ""
    request_count = max(max_clips, min(max_clips * 2, 12))

    prompt = (
        f"Watch this YouTube video and identify up to {request_count} of the most engaging, "
        f"standalone moments for short-form vertical clips.\n"
        f"{duration_hint}"
        f"{heatmap_hint}\n"
        "Strict rules:\n"
        "- Each clip MUST be between 15 and 60 seconds long (end - start between 15 and 60).\n"
        "- Start on a strong hook (compelling question, bold claim, or story opener) — never mid-sentence.\n"
        "- End on a complete thought or payoff — never mid-sentence.\n"
        "- Return exact timestamps in seconds, the opening hook_line, reason, and score (0.0 to 1.0)."
    )

    import time
    client = genai.Client(api_key=key)
    use_low_res = duration > 900  # Use low media resolution for videos > 15 min to avoid timeouts
    last_exc = None
    for attempt in range(3):
        try:
            video_part = types.Part.from_uri(
                file_uri=youtube_url,
                mime_type="video/mp4",
                media_resolution=types.PartMediaResolutionLevel.MEDIA_RESOLUTION_LOW if use_low_res else None,
            )
            response = client.models.generate_content(
                model=model_name,
                contents=types.Content(
                    parts=[
                        video_part,
                        types.Part.from_text(text=prompt),
                    ]
                ),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=list[ClipMoment],
                    temperature=0.3,
                ),
            )
            return _parse_gemini_clips_json(getattr(response, "text", "") or "", duration=duration)
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            is_retryable = any(k in msg for k in ("503", "429", "UNAVAILABLE", "DEADLINE_EXCEEDED", "Deadline expired"))
            if is_retryable and attempt < 2:
                use_low_res = True  # Always drop to low resolution on retry
                wait_s = 5 * (attempt + 1)
                logger.warning(f"Gemini transient error ({msg[:80]}), retrying in {wait_s}s (low_res=True)...")
                time.sleep(wait_s)
                continue
            raise
    raise last_exc


def rank_and_deduplicate_clips(
    gemini_clips: list[dict],
    heatmap: list[dict],
    max_clips: int = 5,
    ignore_first_seconds: float = 15.0,
) -> Tuple[list[dict], bool]:
    """
    Combine Gemini scores with YouTube heatmap strength (if available),
    remove overlapping clips, and return (top_clips, used_heatmap).
    """
    valid_heatmap = [
        h for h in (heatmap or [])
        if float(h.get("start_time", 0.0)) >= ignore_first_seconds
        and float(h.get("end_time", 0.0)) > float(h.get("start_time", 0.0))
    ]
    used_heatmap = len(valid_heatmap) > 0

    scored = []
    for clip in gemini_clips:
        c_start = float(clip["start"])
        c_end = float(clip["end"])
        g_score = float(clip.get("score", 0.7))

        if used_heatmap:
            overlapping_vals = [
                float(h.get("value", 0.0))
                for h in valid_heatmap
                if float(h["end_time"]) > c_start and float(h["start_time"]) < c_end
            ]
            h_strength = max(overlapping_vals) if overlapping_vals else 0.0
            combined = 0.65 * g_score + 0.35 * h_strength
            source = "heatmap+gemini"
        else:
            h_strength = 0.0
            combined = g_score
            source = "gemini_only"

        scored.append({
            **clip,
            "gemini_score": round(g_score, 4),
            "heatmap_strength": round(h_strength, 4),
            "score": round(combined, 4),
            "score_source": source,
        })

    deduped = remove_overlapping_clips(scored)
    deduped.sort(key=lambda c: c["score"], reverse=True)
    return deduped[:max_clips], used_heatmap
