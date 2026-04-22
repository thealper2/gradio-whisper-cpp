"""
Video/Sound Transcript Summarizer
==================================
A comprehensive Gradio application that transcribes audio/video files using
whisper.cpp server and optionally summarizes them using Ollama LLMs.

Dependencies:
    pip install gradio requests torch torchaudio ffmpeg-python numpy plotly

External services required:
    - whisper.cpp server  : http://localhost:8080  (default)
    - Ollama server       : http://localhost:11434 (default)

Usage:
    python transcript_summarizer.py
"""

# ── Standard library ──────────────────────────────────────────────────────────
import io
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Generator, Optional

# ── Third-party ───────────────────────────────────────────────────────────────
import gradio as gr
import numpy as np
import plotly.graph_objects as go
import requests
import torch
import torchaudio

# ── Logging configuration ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────

WHISPER_SERVER_URL: str = os.getenv("WHISPER_SERVER_URL", "http://localhost:8080")
OLLAMA_SERVER_URL: str = os.getenv("OLLAMA_SERVER_URL", "http://localhost:11434")

# Supported input formats
SUPPORTED_AUDIO_EXT: list[str] = [".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"]
SUPPORTED_VIDEO_EXT: list[str] = [".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"]
ALL_SUPPORTED_EXT: list[str] = SUPPORTED_AUDIO_EXT + SUPPORTED_VIDEO_EXT

# Whisper language options (ISO 639-1 codes → display names)
WHISPER_LANGUAGES: dict[str, str] = {
    "auto": "Auto Detect",
    "en": "English",
    "tr": "Turkish",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
}

# Summary style prompts
SUMMARY_STYLES: dict[str, str] = {
    "Concise": (
        "Summarize the following transcript in 3-5 concise bullet points. "
        "Focus only on the most important information.\n\nTranscript:\n{transcript}"
    ),
    "Detailed": (
        "Provide a detailed summary of the following transcript. Include main topics, "
        "key points, decisions made, and any action items mentioned.\n\nTranscript:\n{transcript}"
    ),
    "Executive": (
        "Write an executive summary of the following transcript suitable for senior management. "
        "Include: Overview, Key Takeaways, and Recommended Actions.\n\nTranscript:\n{transcript}"
    ),
    "Meeting Notes": (
        "Convert the following transcript into structured meeting notes with sections: "
        "Attendees (if mentioned), Agenda Items, Discussion Points, Decisions, and Next Steps.\n\n"
        "Transcript:\n{transcript}"
    ),
    "Q&A Extract": (
        "Extract all questions and their answers from the following transcript. "
        "Format as Q: [question] / A: [answer] pairs.\n\nTranscript:\n{transcript}"
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def validate_file_extension(file_path: str) -> tuple[bool, str]:
    """
    Validate whether the uploaded file has a supported extension.

    Args:
        file_path: Absolute or relative path to the uploaded file.

    Returns:
        (is_valid, message) tuple.
    """
    if not file_path:
        return False, "No file provided."

    ext = Path(file_path).suffix.lower()
    if ext not in ALL_SUPPORTED_EXT:
        return False, (
            f"Unsupported format '{ext}'. Supported: {', '.join(ALL_SUPPORTED_EXT)}"
        )
    return True, "OK"


def validate_url(url: str) -> tuple[bool, str]:
    """
    Perform a basic URL format check (scheme + host present).

    Args:
        url: URL string to validate.

    Returns:
        (is_valid, message) tuple.
    """
    pattern = re.compile(r"^https?://[^\s/$.?#].[^\s]*$")
    if not pattern.match(url):
        return False, f"Invalid URL format: '{url}'"
    return True, "OK"


def validate_transcript(text: str) -> tuple[bool, str]:
    """
    Ensure the transcript is non-empty and meets a minimum length threshold.

    Args:
        text: The transcript string to validate.

    Returns:
        (is_valid, message) tuple.
    """
    stripped = text.strip()
    if not stripped:
        return False, "Transcript is empty."
    if len(stripped.split()) < 5:
        return False, "Transcript is too short to summarize (< 5 words)."
    return True, "OK"


# ─────────────────────────────────────────────────────────────────────────────
# SERVER HEALTH CHECKS
# ─────────────────────────────────────────────────────────────────────────────


def check_whisper_server(base_url: str, timeout: int = 5) -> tuple[bool, str]:
    """
    Ping the whisper.cpp HTTP server to confirm it is reachable.

    Args:
        base_url: Root URL of the whisper.cpp server (e.g. 'http://localhost:8080').
        timeout:  Request timeout in seconds.

    Returns:
        (is_online, status_message) tuple.
    """
    valid, msg = validate_url(base_url)
    if not valid:
        return False, msg

    try:
        # whisper.cpp server exposes GET / with a simple HTML page
        resp = requests.get(f"{base_url.rstrip('/')}/", timeout=timeout)
        if resp.status_code < 500:
            return True, f"✅ Whisper server online ({resp.status_code})"
        return False, f"❌ Whisper server error ({resp.status_code})"
    except requests.ConnectionError:
        return False, "❌ Whisper server unreachable"
    except requests.Timeout:
        return False, "❌ Whisper server timed out"
    except Exception as exc:  # pylint: disable=broad-except
        return False, f"❌ Unexpected error: {exc}"


def check_ollama_server(base_url: str, timeout: int = 5) -> tuple[bool, str]:
    """
    Ping the Ollama REST API to confirm it is reachable.

    Args:
        base_url: Root URL of the Ollama server (e.g. 'http://localhost:11434').
        timeout:  Request timeout in seconds.

    Returns:
        (is_online, status_message) tuple.
    """
    valid, msg = validate_url(base_url)
    if not valid:
        return False, msg

    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        if resp.status_code == 200:
            return True, "✅ Ollama server online"
        return False, f"❌ Ollama server error ({resp.status_code})"
    except requests.ConnectionError:
        return False, "❌ Ollama server unreachable"
    except requests.Timeout:
        return False, "❌ Ollama server timed out"
    except Exception as exc:  # pylint: disable=broad-except
        return False, f"❌ Unexpected error: {exc}"


def get_ollama_models(base_url: str, timeout: int = 10) -> list[str]:
    """
    Retrieve the list of locally available Ollama model names.

    Args:
        base_url: Root URL of the Ollama server.
        timeout:  Request timeout in seconds.

    Returns:
        List of model name strings, or an empty list on failure.
    """
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        # Each entry in 'models' has a 'name' key
        return [m["name"] for m in data.get("models", [])]
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Could not fetch Ollama models: %s", exc)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PROCESSING
# ─────────────────────────────────────────────────────────────────────────────


def extract_audio_from_video(video_path: str) -> str:
    """
    Extract the audio track from a video file and save it as a 16-kHz mono WAV.

    Uses ffmpeg via subprocess. Raises RuntimeError if extraction fails.

    Args:
        video_path: Path to the source video file.

    Returns:
        Path to the temporary WAV audio file.
    """
    # Create a named temp file so whisper.cpp can read it by path
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()  # close so ffmpeg can write to it

    cmd: list[str] = [
        "ffmpeg",
        "-y",  # overwrite without prompt
        "-i",
        video_path,
        "-vn",  # drop video stream
        "-ar",
        "16000",  # 16 kHz sample rate (whisper optimal)
        "-ac",
        "1",  # mono channel
        "-f",
        "wav",
        tmp.name,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5-minute extraction limit
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg error:\n{result.stderr}")
        logger.info("Audio extracted to %s", tmp.name)
        return tmp.name
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg not found. Install it: https://ffmpeg.org/download.html"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Audio extraction timed out (>5 min).") from exc


def resample_audio(audio_path: str, target_sr: int = 16_000) -> str:
    """
    Resample an audio file to `target_sr` Hz using torchaudio and save as WAV.

    Args:
        audio_path: Path to the source audio file.
        target_sr:  Target sample rate (default 16 000 Hz for Whisper).

    Returns:
        Path to the resampled temporary WAV file.
    """
    waveform, orig_sr = torchaudio.load(audio_path)  # type: ignore[attr-defined]

    if orig_sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_sr, target_sr)  # type: ignore[attr-defined]
        waveform = resampler(waveform)

    # Convert stereo → mono by averaging channels
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    torchaudio.save(tmp.name, waveform, target_sr)  # type: ignore[attr-defined]
    logger.info("Resampled audio saved to %s (sr=%d)", tmp.name, target_sr)
    return tmp.name


def compute_audio_stats(audio_path: str) -> dict[str, Any]:
    """
    Compute basic audio statistics for visualization purposes.

    Args:
        audio_path: Path to the WAV file.

    Returns:
        Dictionary with keys: duration_sec, sample_rate, channels,
        rms_db, peak_db, waveform_data (numpy array of floats).
    """
    try:
        waveform, sr = torchaudio.load(audio_path)  # type: ignore[attr-defined]
        waveform_np: np.ndarray = waveform.numpy()

        # RMS energy → dB
        rms = float(np.sqrt(np.mean(waveform_np**2)))
        rms_db = 20 * np.log10(rms + 1e-9)

        # Peak amplitude → dB
        peak = float(np.max(np.abs(waveform_np)))
        peak_db = 20 * np.log10(peak + 1e-9)

        # Down-sample waveform to ≤4 000 pts for plotting speed
        mono = waveform_np[0] if waveform_np.ndim > 1 else waveform_np
        step = max(1, len(mono) // 4_000)
        waveform_data: np.ndarray = mono[::step]

        return {
            "duration_sec": waveform_np.shape[-1] / sr,
            "sample_rate": sr,
            "channels": waveform_np.shape[0],
            "rms_db": round(rms_db, 2),
            "peak_db": round(peak_db, 2),
            "waveform_data": waveform_data,
        }
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Audio stats computation failed: %s", exc)
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────


def build_waveform_figure(stats: dict[str, Any]) -> go.Figure:
    """
    Build a Plotly waveform chart from audio statistics.

    Args:
        stats: Dictionary returned by `compute_audio_stats`.

    Returns:
        Plotly Figure object.
    """
    waveform: np.ndarray = stats.get("waveform_data", np.array([]))
    duration: float = stats.get("duration_sec", 0.0)
    sr: int = stats.get("sample_rate", 16_000)

    time_axis = np.linspace(0, duration, len(waveform))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=waveform.tolist(),
            mode="lines",
            line={"color": "#00d4aa", "width": 1},
            name="Waveform",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"🎵 Waveform  |  {duration:.1f}s  |  {sr} Hz  |  "
            f"RMS {stats.get('rms_db', 0):.1f} dB  |  "
            f"Peak {stats.get('peak_db', 0):.1f} dB",
            font={"size": 13},
        ),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font={"color": "#e0e0e0"},
        margin={"l": 50, "r": 20, "t": 60, "b": 40},
        height=220,
        xaxis={"gridcolor": "#2a2a4a"},
        yaxis={"gridcolor": "#2a2a4a"},
    )
    return fig


def build_word_frequency_figure(transcript: str, top_n: int = 20) -> go.Figure:
    """
    Build a horizontal bar chart of the top N most frequent words in the transcript.

    Stopwords are filtered out to surface meaningful content words.

    Args:
        transcript: Raw transcript text.
        top_n:      Number of top words to display.

    Returns:
        Plotly Figure object.
    """
    # Basic English + Turkish stopwords
    stopwords: set[str] = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "need",
        "dare",
        "ought",
        "and",
        "or",
        "but",
        "if",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "as",
        "by",
        "from",
        "up",
        "about",
        "into",
        "through",
        "during",
        "that",
        "this",
        "it",
        "i",
        "we",
        "you",
        "he",
        "she",
        "they",
        "my",
        "your",
        "his",
        "her",
        "our",
        "their",
        "what",
        "which",
        "who",
        "not",
        "no",
        "so",
        "just",
        "also",
        "very",
        "well",
        "then",
        "than",
        "there",
        # Turkish
        "bir",
        "ve",
        "bu",
        "da",
        "de",
        "ile",
        "için",
        "olan",
        "ya",
        "ki",
        "mi",
        "mu",
        "mü",
        "mı",
        "ben",
        "sen",
        "o",
        "biz",
        "siz",
        "onlar",
        "ne",
        "nasıl",
        "gibi",
        "ama",
        "çok",
        "daha",
        "her",
        "hiç",
    }

    words = re.findall(r"\b[a-zA-ZğüşıöçĞÜŞİÖÇ]{3,}\b", transcript.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in stopwords:
            freq[w] = freq.get(w, 0) + 1

    # Sort and take top N
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
    if not sorted_words:
        sorted_words = [("(no data)", 0)]

    labels = [w for w, _ in reversed(sorted_words)]
    counts = [c for _, c in reversed(sorted_words)]

    # Color gradient: low → high frequency
    colors = [
        f"rgba(0, {int(50 + 200 * i / max(len(counts) - 1, 1))}, 180, 0.85)"
        for i in range(len(counts))
    ]

    fig = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=counts,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text=f"📊 Top {top_n} Keywords", font={"size": 13}),
        xaxis_title="Frequency",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font={"color": "#e0e0e0"},
        margin={"l": 120, "r": 40, "t": 50, "b": 30},
        height=max(300, 20 * len(labels) + 80),
        xaxis={"gridcolor": "#2a2a4a"},
        yaxis={"gridcolor": "#2a2a4a"},
    )
    return fig


def build_segment_timeline_figure(segments: list[dict[str, Any]]) -> go.Figure:
    """
    Render a Gantt-style timeline of whisper transcript segments.

    Each segment is shown as a horizontal bar spanning its start→end time,
    labelled with a text snippet.

    Args:
        segments: List of segment dicts with keys: start, end, text.

    Returns:
        Plotly Figure object.
    """
    if not segments:
        fig = go.Figure()
        fig.update_layout(
            title="No segments to display",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
            font={"color": "#e0e0e0"},
        )
        return fig

    y_vals: list[int] = list(range(len(segments)))
    starts = [s.get("start", 0) for s in segments]
    ends = [s.get("end", 0) for s in segments]
    widths = [max(e - s, 0.1) for s, e in zip(starts, ends)]
    labels = [s.get("text", "")[:40].strip() for s in segments]

    # Hue rotates through segments for visual separation
    palette = ["#00d4aa", "#0096ff", "#ff6b6b", "#ffd93d", "#c77dff", "#4cc9f0"]

    fig = go.Figure()
    for i, (x0, w, lbl) in enumerate(zip(starts, widths, labels)):
        fig.add_trace(
            go.Bar(
                x=[w],
                y=[i],
                base=[x0],
                orientation="h",
                marker_color=palette[i % len(palette)],
                hovertext=lbl,
                hoverinfo="text",
                showlegend=False,
                width=0.6,
            )
        )

    fig.update_layout(
        title=dict(text="⏱ Segment Timeline", font={"size": 13}),
        xaxis_title="Time (s)",
        yaxis={"ticktext": [f"#{i}" for i in range(len(segments))], "tickvals": y_vals},
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font={"color": "#e0e0e0"},
        barmode="overlay",
        margin={"l": 50, "r": 20, "t": 50, "b": 40},
        height=max(300, 25 * len(segments) + 100),
        xaxis={"gridcolor": "#2a2a4a"},
    )
    return fig


def build_summary_stats_figure(transcript: str, summary: str) -> go.Figure:
    """
    Build a small stats dashboard comparing transcript vs. summary metrics.

    Displays word count, character count, and compression ratio.

    Args:
        transcript: Original transcript text.
        summary:    LLM-generated summary text.

    Returns:
        Plotly Figure object.
    """
    t_words = len(transcript.split())
    s_words = len(summary.split()) if summary else 0
    t_chars = len(transcript)
    s_chars = len(summary) if summary else 0
    ratio = round((1 - s_words / max(t_words, 1)) * 100, 1)

    categories = ["Word Count", "Char Count"]
    transcript_vals = [t_words, t_chars]
    summary_vals = [s_words, s_chars]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Transcript",
                x=categories,
                y=transcript_vals,
                marker_color="#0096ff",
                opacity=0.85,
            ),
            go.Bar(
                name="Summary",
                x=categories,
                y=summary_vals,
                marker_color="#00d4aa",
                opacity=0.85,
            ),
        ]
    )
    fig.update_layout(
        title=dict(
            text=f"📉 Compression: {ratio}% reduction in word count",
            font={"size": 13},
        ),
        barmode="group",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font={"color": "#e0e0e0"},
        margin={"l": 50, "r": 20, "t": 60, "b": 40},
        height=280,
        xaxis={"gridcolor": "#2a2a4a"},
        yaxis={"gridcolor": "#2a2a4a"},
        legend={"bgcolor": "#16213e"},
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# WHISPER TRANSCRIPTION
# ─────────────────────────────────────────────────────────────────────────────


def transcribe_with_whisper(
    audio_path: str,
    server_url: str,
    language: str = "auto",
    translate: bool = False,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """
    Send an audio file to the whisper.cpp HTTP server and return the result.

    The whisper.cpp server must be running with --port 8080 (or custom).
    POST /inference multipart/form-data with the WAV file.

    Args:
        audio_path:  Path to the 16-kHz mono WAV file.
        server_url:  Base URL of the whisper.cpp server.
        language:    ISO 639-1 language code or 'auto'.
        translate:   If True, request English translation output.
        temperature: Sampling temperature (0.0 = greedy).
        max_retries: Number of retry attempts on transient failure.

    Returns:
        Dictionary with keys: text (str), segments (list), language (str).

    Raises:
        RuntimeError: On persistent connection failure or bad response.
    """
    endpoint = f"{server_url.rstrip('/')}/inference"

    # Build multipart form data
    form_data: dict[str, Any] = {
        "temperature": str(temperature),
        "response_format": "verbose_json",  # get segments + timestamps
    }
    if language != "auto":
        form_data["language"] = language
    if translate:
        form_data["task"] = "translate"

    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "Transcription attempt %d/%d → %s", attempt, max_retries, endpoint
            )
            with open(audio_path, "rb") as audio_file:
                files = {"file": ("audio.wav", audio_file, "audio/wav")}
                resp = requests.post(
                    endpoint,
                    files=files,
                    data=form_data,
                    timeout=600,  # 10-minute timeout for long audio
                )

            if resp.status_code == 200:
                try:
                    return resp.json()  # verbose_json includes segments
                except json.JSONDecodeError:
                    # Fallback: plain text response
                    return {
                        "text": resp.text.strip(),
                        "segments": [],
                        "language": language,
                    }

            raise RuntimeError(
                f"Whisper server returned HTTP {resp.status_code}: {resp.text[:200]}"
            )

        except requests.Timeout as exc:
            last_error = exc
            logger.warning("Attempt %d timed out, retrying…", attempt)
            time.sleep(2**attempt)  # exponential back-off

        except requests.ConnectionError as exc:
            last_error = exc
            logger.warning("Connection error on attempt %d: %s", attempt, exc)
            time.sleep(2)

    raise RuntimeError(
        f"Transcription failed after {max_retries} attempts. Last error: {last_error}"
    )


def format_transcript_with_timestamps(result: dict[str, Any]) -> str:
    """
    Format a whisper verbose_json result into a readable timestamped transcript.

    Args:
        result: Dictionary from `transcribe_with_whisper`.

    Returns:
        Formatted string with [HH:MM:SS] prefixed lines.
    """
    segments: list[dict[str, Any]] = result.get("segments", [])
    if not segments:
        return result.get("text", "").strip()

    lines: list[str] = []
    for seg in segments:
        start: float = seg.get("start", 0.0)
        text: str = seg.get("text", "").strip()
        ts = time.strftime("%H:%M:%S", time.gmtime(start))
        lines.append(f"[{ts}] {text}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA SUMMARIZATION
# ─────────────────────────────────────────────────────────────────────────────


def summarize_with_ollama(
    transcript: str,
    model: str,
    style: str,
    server_url: str,
    temperature: float = 0.7,
    stream: bool = True,
) -> Generator[str, None, None]:
    """
    Stream a summarization response from Ollama for the given transcript.

    Uses the Ollama /api/generate streaming endpoint and yields text chunks
    incrementally so the Gradio UI can update in real-time.

    Args:
        transcript:  The full transcript text.
        model:       Ollama model name (e.g. 'llama3', 'mistral').
        style:       Summary style key from SUMMARY_STYLES.
        server_url:  Base URL of the Ollama server.
        temperature: LLM sampling temperature.
        stream:      Whether to stream the response (True recommended).

    Yields:
        Incrementally growing summary string (suitable for gr.Textbox streaming).

    Raises:
        RuntimeError: On connection failure or HTTP error.
    """
    valid, msg = validate_transcript(transcript)
    if not valid:
        yield f"⚠️ {msg}"
        return

    prompt_template = SUMMARY_STYLES.get(style, SUMMARY_STYLES["Concise"])
    prompt = prompt_template.format(transcript=transcript)

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "stream": stream,
    }

    try:
        resp = requests.post(
            f"{server_url.rstrip('/')}/api/generate",
            json=payload,
            stream=stream,
            timeout=(10, 300),  # (connect, read) timeouts
        )
        resp.raise_for_status()
    except requests.ConnectionError as exc:
        raise RuntimeError(f"Cannot connect to Ollama at {server_url}: {exc}") from exc
    except requests.HTTPError as exc:
        raise RuntimeError(f"Ollama returned HTTP error: {exc}") from exc

    accumulated = ""
    for raw_line in resp.iter_lines():
        if not raw_line:
            continue
        try:
            chunk: dict[str, Any] = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        token: str = chunk.get("response", "")
        accumulated += token
        yield accumulated  # yield the growing full response

        if chunk.get("done", False):
            break


# ─────────────────────────────────────────────────────────────────────────────
# STREAM / MICROPHONE RECORDING
# ─────────────────────────────────────────────────────────────────────────────


def save_numpy_audio(audio_data: tuple[int, np.ndarray]) -> str:
    """
    Save a Gradio microphone recording (numpy array) to a temporary WAV file.

    Gradio returns (sample_rate, numpy_array) from its Audio component
    when source='microphone'.

    Args:
        audio_data: Tuple of (sample_rate, waveform_ndarray) from Gradio.

    Returns:
        Path to the saved temporary WAV file.
    """
    sample_rate, waveform_np = audio_data

    # Ensure float32 in [-1, 1]
    if waveform_np.dtype != np.float32:
        waveform_np = waveform_np.astype(np.float32)
        if waveform_np.max() > 1.0:
            waveform_np /= 32768.0  # normalise int16 → float32

    # Convert to tensor and ensure mono
    tensor = torch.from_numpy(waveform_np)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)  # (1, samples)
    elif tensor.shape[0] > tensor.shape[1]:
        tensor = tensor.T  # fix transposed shape

    if tensor.shape[0] > 1:
        tensor = torch.mean(tensor, dim=0, keepdim=True)

    # Resample to 16 kHz if needed
    if sample_rate != 16_000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16_000)  # type: ignore[attr-defined]
        tensor = resampler(tensor)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    torchaudio.save(tmp.name, tensor, 16_000)  # type: ignore[attr-defined]
    logger.info("Microphone audio saved to %s", tmp.name)
    return tmp.name


# ─────────────────────────────────────────────────────────────────────────────
# HIGH-LEVEL PIPELINE FUNCTIONS (called by Gradio event handlers)
# ─────────────────────────────────────────────────────────────────────────────


def run_transcription_pipeline(
    file_obj: Optional[Any],  # gr.File / gr.Audio value
    mic_audio: Optional[tuple[int, np.ndarray]],
    input_mode: str,  # "File Upload" | "Microphone"
    whisper_url: str,
    language_display: str,
    translate: bool,
    temperature: float,
    show_timestamps: bool,
) -> tuple[str, str, Optional[go.Figure], Optional[go.Figure], str]:
    """
    Orchestrate the full transcription pipeline.

    Steps:
      1. Validate inputs.
      2. Extract / resample audio.
      3. Compute waveform stats and build visualizations.
      4. Transcribe via whisper.cpp server.
      5. Format and return results.

    Args:
        file_obj:          Uploaded file path (when input_mode == 'File Upload').
        mic_audio:         Microphone tuple (when input_mode == 'Microphone').
        input_mode:        Which input source the user chose.
        whisper_url:       Whisper.cpp server base URL.
        language_display:  Human-readable language name (mapped to ISO code).
        translate:         Request English translation from Whisper.
        temperature:       Whisper sampling temperature.
        show_timestamps:   Whether to prefix lines with [HH:MM:SS].

    Returns:
        (transcript_text, status_message, waveform_fig, timeline_fig, raw_json)
    """
    status_parts: list[str] = []
    audio_path: Optional[str] = None

    try:
        # ── 1. Resolve audio path ──────────────────────────────────────────
        if input_mode == "Microphone":
            if mic_audio is None:
                return ("", "⚠️ No microphone recording found.", None, None, "")
            audio_path = save_numpy_audio(mic_audio)
            status_parts.append("🎙 Microphone recording captured.")

        else:  # File Upload
            if file_obj is None:
                return ("", "⚠️ No file uploaded.", None, None, "")

            # Gradio returns the temp file path as a string
            file_path: str = file_obj if isinstance(file_obj, str) else file_obj.name
            valid, msg = validate_file_extension(file_path)
            if not valid:
                return ("", f"⚠️ {msg}", None, None, "")

            ext = Path(file_path).suffix.lower()
            if ext in SUPPORTED_VIDEO_EXT:
                status_parts.append("🎬 Extracting audio from video…")
                audio_path = extract_audio_from_video(file_path)
            else:
                # Resample audio to 16 kHz for Whisper
                status_parts.append("🔊 Resampling audio…")
                audio_path = resample_audio(file_path)

        # ── 2. Audio stats + waveform visualization ────────────────────────
        stats = compute_audio_stats(audio_path)
        waveform_fig = build_waveform_figure(stats) if stats else None
        status_parts.append(
            f"📐 Duration: {stats.get('duration_sec', 0):.1f}s | "
            f"SR: {stats.get('sample_rate', 0)} Hz"
        )

        # ── 3. Whisper transcription ───────────────────────────────────────
        # Map display name → ISO code
        lang_code = next(
            (k for k, v in WHISPER_LANGUAGES.items() if v == language_display),
            "auto",
        )
        status_parts.append("⏳ Transcribing… (this may take a while)")
        logger.info(
            "Starting transcription | lang=%s translate=%s", lang_code, translate
        )

        result = transcribe_with_whisper(
            audio_path=audio_path,
            server_url=whisper_url,
            language=lang_code,
            translate=translate,
            temperature=temperature,
        )

        # ── 4. Format transcript ───────────────────────────────────────────
        if show_timestamps:
            transcript = format_transcript_with_timestamps(result)
        else:
            transcript = result.get("text", "").strip()

        if not transcript:
            return ("", "⚠️ Transcription returned empty text.", waveform_fig, None, "")

        # ── 5. Segment timeline ────────────────────────────────────────────
        segments: list[dict[str, Any]] = result.get("segments", [])
        timeline_fig = build_segment_timeline_figure(segments)

        detected_lang = result.get("language", lang_code)
        status_parts.append(
            f"✅ Transcription complete! "
            f"{len(transcript.split())} words | Detected language: {detected_lang}"
        )

        return (
            transcript,
            "\n".join(status_parts),
            waveform_fig,
            timeline_fig,
            json.dumps(result, indent=2, ensure_ascii=False),
        )

    except RuntimeError as exc:
        logger.error("Transcription pipeline error: %s", exc)
        return ("", f"❌ Error: {exc}", None, None, "")

    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Unexpected error in transcription pipeline")
        return ("", f"❌ Unexpected error: {exc}", None, None, "")

    finally:
        # ── Cleanup temp audio file ────────────────────────────────────────
        if audio_path and os.path.exists(audio_path):
            try:
                os.unlink(audio_path)
            except OSError:
                pass


def run_summarization_pipeline(
    transcript: str,
    ollama_url: str,
    model: str,
    style: str,
    temperature: float,
) -> Generator[tuple[str, Optional[go.Figure]], None, None]:
    """
    Generator that streams an Ollama summary and yields updated UI state.

    Yields:
        Tuple of (accumulated_summary_text, stats_figure_or_None).
    """
    valid, msg = validate_transcript(transcript)
    if not valid:
        yield (f"⚠️ {msg}", None)
        return

    if not model:
        yield ("⚠️ No Ollama model selected.", None)
        return

    try:
        last_text = ""
        for summary_so_far in summarize_with_ollama(
            transcript=transcript,
            model=model,
            style=style,
            server_url=ollama_url,
            temperature=temperature,
            stream=True,
        ):
            last_text = summary_so_far
            yield (summary_so_far, None)  # no stats fig until done

        # Build stats figure once streaming is complete
        stats_fig = build_summary_stats_figure(transcript, last_text)
        yield (last_text, stats_fig)

    except RuntimeError as exc:
        yield (f"❌ {exc}", None)
    except Exception as exc:  # pylint: disable=broad-except
        yield (f"❌ Unexpected error: {exc}", None)


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO UI BUILDER
# ─────────────────────────────────────────────────────────────────────────────


def build_ui() -> gr.Blocks:
    """
    Construct and return the complete Gradio Blocks interface.

    Layout overview:
      - Header  : app title + tagline
      - Sidebar : server config + health checks
      - Tab 1   : Transcription (file upload / mic)
      - Tab 2   : Summarization (model, style, streaming)
      - Tab 3   : Visualizations (waveform, keywords, timeline, stats)
      - Tab 4   : Raw JSON output

    Returns:
        Configured gr.Blocks instance (not yet launched).
    """

    # ── Custom CSS for dark, polished theme ───────────────────────────────
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Sora:wght@300;400;600;800&display=swap');

    :root {
        --bg-deep:   #0d0d1a;
        --bg-card:   #13132a;
        --bg-input:  #1a1a35;
        --accent:    #00d4aa;
        --accent2:   #0096ff;
        --accent3:   #c77dff;
        --text:      #e8e8f0;
        --text-muted:#7a7a9a;
        --border:    #2a2a50;
        --danger:    #ff6b6b;
        --warning:   #ffd93d;
    }

    body, .gradio-container {
        background: var(--bg-deep) !important;
        font-family: 'Sora', sans-serif !important;
        color: var(--text) !important;
    }

    /* Header */
    .app-header {
        background: linear-gradient(135deg, #0d0d1a 0%, #13132a 50%, #1a0d2e 100%);
        border-bottom: 1px solid var(--border);
        padding: 24px 32px 20px;
        margin-bottom: 16px;
    }
    .app-title {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        background: linear-gradient(90deg, var(--accent), var(--accent2), var(--accent3));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
    }
    .app-tagline {
        color: var(--text-muted);
        font-size: 0.9rem;
        font-weight: 300;
        margin-top: 4px;
        letter-spacing: 0.4px;
    }

    /* Cards */
    .section-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }

    /* Tabs */
    .tab-nav button {
        font-family: 'Sora', sans-serif !important;
        font-weight: 600 !important;
        color: var(--text-muted) !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 10px 20px !important;
        transition: all 0.2s;
    }
    .tab-nav button.selected {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
        background: var(--bg-card) !important;
    }

    /* Buttons */
    .btn-primary {
        background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
        color: #000 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 12px 28px !important;
        font-size: 0.95rem !important;
        cursor: pointer !important;
        transition: transform 0.15s, box-shadow 0.15s !important;
    }
    .btn-primary:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(0, 212, 170, 0.35) !important;
    }
    .btn-secondary {
        background: var(--bg-input) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        padding: 10px 22px !important;
        cursor: pointer !important;
        transition: border-color 0.2s !important;
    }
    .btn-secondary:hover { border-color: var(--accent) !important; }
    .btn-danger {
        background: transparent !important;
        color: var(--danger) !important;
        border: 1px solid var(--danger) !important;
        border-radius: 8px !important;
        padding: 10px 22px !important;
    }

    /* Inputs */
    input, textarea, select, .gr-input, .gr-textarea {
        background: var(--bg-input) !important;
        border: 1px solid var(--border) !important;
        color: var(--text) !important;
        border-radius: 8px !important;
        font-family: 'Sora', sans-serif !important;
    }
    input:focus, textarea:focus {
        border-color: var(--accent) !important;
        outline: none !important;
    }

    /* Labels */
    label, .gr-label {
        color: var(--text-muted) !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
        text-transform: uppercase !important;
    }

    /* Status box */
    .status-ok  { color: var(--accent) !important; }
    .status-err { color: var(--danger) !important; }

    /* Monospace output */
    .mono-output textarea {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82rem !important;
        line-height: 1.6 !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-deep); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--accent); }
    """

    with gr.Blocks(
        title="🎙 Transcript Summarizer",
        css=custom_css,
        theme=gr.themes.Base(
            primary_hue="teal",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Sora"),
        ),
    ) as demo:
        # ══════════════════════════════════════════════════════════════════
        # HEADER
        # ══════════════════════════════════════════════════════════════════
        gr.HTML("""
        <div class="app-header">
            <h1 class="app-title">🎙 Transcript Summarizer</h1>
            <p class="app-tagline">
                Transcribe audio &amp; video with whisper.cpp · Summarize with Ollama LLMs ·
                Visualize insights in real-time
            </p>
        </div>
        """)

        # ══════════════════════════════════════════════════════════════════
        # SERVER CONFIGURATION ROW
        # ══════════════════════════════════════════════════════════════════
        with gr.Row():
            with gr.Column(scale=4):
                with gr.Accordion("⚙️ Server Configuration", open=False):
                    with gr.Row():
                        whisper_url_input = gr.Textbox(
                            label="Whisper.cpp Server URL",
                            value=WHISPER_SERVER_URL,
                            placeholder="http://localhost:8080",
                            info="URL of your running whisper.cpp HTTP server",
                        )
                        ollama_url_input = gr.Textbox(
                            label="Ollama Server URL",
                            value=OLLAMA_SERVER_URL,
                            placeholder="http://localhost:11434",
                            info="URL of your running Ollama server",
                        )

                    with gr.Row():
                        check_servers_btn = gr.Button(
                            "🔍 Check Server Status", elem_classes="btn-secondary"
                        )
                        refresh_models_btn = gr.Button(
                            "🔄 Refresh Models", elem_classes="btn-secondary"
                        )

                    server_status_box = gr.Textbox(
                        label="Server Status",
                        interactive=False,
                        lines=2,
                        value="Click 'Check Server Status' to verify connections.",
                    )

        # ══════════════════════════════════════════════════════════════════
        # MAIN TABS
        # ══════════════════════════════════════════════════════════════════
        with gr.Tabs(elem_classes="tab-nav") as tabs:
            # ──────────────────────────────────────────────────────────────
            # TAB 1 : TRANSCRIPTION
            # ──────────────────────────────────────────────────────────────
            with gr.TabItem("🎙 Transcription", id="tab_transcription"):
                with gr.Row():
                    # ── Left column: inputs ───────────────────────────────
                    with gr.Column(scale=5):
                        input_mode = gr.Radio(
                            choices=["File Upload", "Microphone"],
                            value="File Upload",
                            label="Input Source",
                        )

                        # File upload widget (shown by default)
                        file_upload = gr.File(
                            label="Upload Audio / Video File",
                            file_types=ALL_SUPPORTED_EXT,
                            visible=True,
                        )

                        # Microphone recording widget (hidden by default)
                        mic_input = gr.Audio(
                            sources=["microphone"],
                            label="Record from Microphone",
                            type="numpy",
                            visible=False,
                        )

                        # Toggle visibility based on mode selection
                        input_mode.change(
                            fn=lambda mode: (
                                gr.update(visible=mode == "File Upload"),
                                gr.update(visible=mode == "Microphone"),
                            ),
                            inputs=[input_mode],
                            outputs=[file_upload, mic_input],
                        )

                        with gr.Row():
                            language_select = gr.Dropdown(
                                choices=list(WHISPER_LANGUAGES.values()),
                                value="Auto Detect",
                                label="Language",
                                info="Language of the spoken audio",
                            )
                            translate_check = gr.Checkbox(
                                label="Translate to English",
                                value=False,
                                info="Force Whisper to output English regardless of source",
                            )

                        with gr.Row():
                            whisper_temp = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                step=0.05,
                                value=0.0,
                                label="Whisper Temperature",
                                info="0 = deterministic, higher = more creative",
                            )
                            show_timestamps = gr.Checkbox(
                                label="Show Timestamps",
                                value=True,
                                info="Prefix each segment with [HH:MM:SS]",
                            )

                        with gr.Row():
                            transcribe_btn = gr.Button(
                                "▶ Transcribe",
                                elem_classes="btn-primary",
                                variant="primary",
                            )
                            clear_transcript_btn = gr.Button(
                                "🗑 Clear", elem_classes="btn-danger"
                            )

                    # ── Right column: output ──────────────────────────────
                    with gr.Column(scale=7):
                        transcript_status = gr.Textbox(
                            label="Pipeline Status",
                            interactive=False,
                            lines=3,
                        )
                        transcript_output = gr.Textbox(
                            label="Transcript",
                            lines=20,
                            interactive=True,  # allow manual edits before summarizing
                            placeholder="Transcript will appear here after processing…",
                            elem_classes="mono-output",
                            buttons=["copy"],
                        )

            # ──────────────────────────────────────────────────────────────
            # TAB 2 : SUMMARIZATION
            # ──────────────────────────────────────────────────────────────
            with gr.TabItem("🧠 Summarization", id="tab_summary"):
                with gr.Row():
                    # ── Left column: LLM settings ─────────────────────────
                    with gr.Column(scale=4):
                        gr.Markdown("### LLM Settings")

                        ollama_model_select = gr.Dropdown(
                            choices=[],
                            value=None,
                            label="Ollama Model",
                            info="Refresh models after starting Ollama",
                            allow_custom_value=True,
                        )

                        summary_style = gr.Radio(
                            choices=list(SUMMARY_STYLES.keys()),
                            value="Concise",
                            label="Summary Style",
                        )

                        ollama_temp = gr.Slider(
                            minimum=0.0,
                            maximum=2.0,
                            step=0.05,
                            value=0.7,
                            label="LLM Temperature",
                            info="Controls creativity of the summary",
                        )

                        gr.Markdown("---")
                        gr.Markdown(
                            "_💡 Tip: Edit the transcript in the **Transcription** tab "
                            "before summarizing to correct any errors._"
                        )

                        with gr.Row():
                            summarize_btn = gr.Button(
                                "✨ Summarize",
                                elem_classes="btn-primary",
                                variant="primary",
                            )
                            clear_summary_btn = gr.Button(
                                "🗑 Clear", elem_classes="btn-danger"
                            )

                    # ── Right column: summary output ──────────────────────
                    with gr.Column(scale=8):
                        summary_output = gr.Textbox(
                            label="Summary (streaming)",
                            lines=22,
                            interactive=False,
                            placeholder="Summary will stream here…",
                            buttons=["copy"],
                        )

            # ──────────────────────────────────────────────────────────────
            # TAB 3 : VISUALIZATIONS
            # ──────────────────────────────────────────────────────────────
            with gr.TabItem("📊 Visualizations", id="tab_viz"):
                gr.Markdown(
                    "_Visualizations are generated automatically after transcription & summarization._"
                )

                with gr.Row():
                    waveform_plot = gr.Plot(label="Audio Waveform")
                    segment_timeline_plot = gr.Plot(label="Segment Timeline")

                with gr.Row():
                    keyword_freq_plot = gr.Plot(label="Keyword Frequency")
                    summary_stats_plot = gr.Plot(label="Transcript vs Summary Stats")

                refresh_viz_btn = gr.Button(
                    "🔄 Refresh Visualizations", elem_classes="btn-secondary"
                )

            # ──────────────────────────────────────────────────────────────
            # TAB 4 : RAW JSON
            # ──────────────────────────────────────────────────────────────
            with gr.TabItem("🗂 Raw JSON", id="tab_json"):
                gr.Markdown("### Raw Whisper Output (verbose_json)")
                gr.Markdown(
                    "_Contains segment-level timestamps, token probabilities, "
                    "and detected language._"
                )
                raw_json_output = gr.Code(
                    label="whisper.cpp verbose_json",
                    language="json",
                    lines=30,
                    interactive=False,
                )

        # ══════════════════════════════════════════════════════════════════
        # STATE STORAGE (shared between tabs)
        # ══════════════════════════════════════════════════════════════════
        waveform_fig_state = gr.State(value=None)  # go.Figure | None
        timeline_fig_state = gr.State(value=None)  # go.Figure | None
        summary_fig_state = gr.State(value=None)  # go.Figure | None

        # ══════════════════════════════════════════════════════════════════
        # EVENT HANDLERS
        # ══════════════════════════════════════════════════════════════════

        # ── Server health check ───────────────────────────────────────────
        def on_check_servers(w_url: str, o_url: str) -> str:
            """Check both whisper.cpp and Ollama and return a status string."""
            w_ok, w_msg = check_whisper_server(w_url)
            o_ok, o_msg = check_ollama_server(o_url)
            return f"Whisper: {w_msg}\nOllama:  {o_msg}"

        check_servers_btn.click(
            fn=on_check_servers,
            inputs=[whisper_url_input, ollama_url_input],
            outputs=[server_status_box],
        )

        # ── Refresh Ollama model list ─────────────────────────────────────
        def on_refresh_models(o_url: str) -> gr.Dropdown:
            """Fetch available Ollama models and update the dropdown."""
            models = get_ollama_models(o_url)
            if not models:
                return gr.update(
                    choices=[], value=None, info="No models found — is Ollama running?"
                )
            return gr.update(choices=models, value=models[0])

        refresh_models_btn.click(
            fn=on_refresh_models,
            inputs=[ollama_url_input],
            outputs=[ollama_model_select],
        )

        # ── Transcription ─────────────────────────────────────────────────
        def on_transcribe(
            file_obj, mic_audio, mode, w_url, lang, translate, temp, timestamps
        ):
            """
            Wrapper around run_transcription_pipeline that also stores figures in state.
            Returns 7 values: transcript, status, waveform_fig, timeline_fig, raw_json,
            waveform_state, timeline_state.
            """
            transcript, status, w_fig, t_fig, raw = run_transcription_pipeline(
                file_obj=file_obj,
                mic_audio=mic_audio,
                input_mode=mode,
                whisper_url=w_url,
                language_display=lang,
                translate=translate,
                temperature=temp,
                show_timestamps=timestamps,
            )
            return transcript, status, w_fig, t_fig, raw, w_fig, t_fig

        transcribe_btn.click(
            fn=on_transcribe,
            inputs=[
                file_upload,
                mic_input,
                input_mode,
                whisper_url_input,
                language_select,
                translate_check,
                whisper_temp,
                show_timestamps,
            ],
            outputs=[
                transcript_output,
                transcript_status,
                waveform_plot,
                segment_timeline_plot,
                raw_json_output,
                waveform_fig_state,
                timeline_fig_state,
            ],
        )

        # Clear transcript fields
        clear_transcript_btn.click(
            fn=lambda: ("", ""),
            outputs=[transcript_output, transcript_status],
        )

        # ── Summarization (streaming) ─────────────────────────────────────
        def on_summarize_stream(transcript, o_url, model, style, temp):
            """Yield (summary_text, stats_fig) as streaming progresses."""
            for summary_text, stats_fig in run_summarization_pipeline(
                transcript=transcript,
                ollama_url=o_url,
                model=model,
                style=style,
                temperature=temp,
            ):
                yield summary_text, stats_fig

        summarize_btn.click(
            fn=on_summarize_stream,
            inputs=[
                transcript_output,
                ollama_url_input,
                ollama_model_select,
                summary_style,
                ollama_temp,
            ],
            outputs=[summary_output, summary_fig_state],
        )

        # Clear summary
        clear_summary_btn.click(
            fn=lambda: "",
            outputs=[summary_output],
        )

        # ── Visualization refresh ─────────────────────────────────────────
        def on_refresh_viz(transcript, summary, w_fig, t_fig, s_fig):
            """
            Rebuild keyword-frequency and summary-stats charts on demand.
            Passes through waveform and timeline figures from state.
            """
            kw_fig = build_word_frequency_figure(transcript) if transcript else None
            ss_fig = (
                build_summary_stats_figure(transcript, summary) if transcript else s_fig
            )
            return w_fig, t_fig, kw_fig, ss_fig

        refresh_viz_btn.click(
            fn=on_refresh_viz,
            inputs=[
                transcript_output,
                summary_output,
                waveform_fig_state,
                timeline_fig_state,
                summary_fig_state,
            ],
            outputs=[
                waveform_plot,
                segment_timeline_plot,
                keyword_freq_plot,
                summary_stats_plot,
            ],
        )

        # Auto-build keyword chart after summarization finishes
        summarize_btn.click(
            fn=lambda transcript: build_word_frequency_figure(transcript),
            inputs=[transcript_output],
            outputs=[keyword_freq_plot],
        )

        # ══════════════════════════════════════════════════════════════════
        # FOOTER
        # ══════════════════════════════════════════════════════════════════
        gr.HTML("""
        <div style="
            text-align:center; padding:20px 0 10px;
            color:#3a3a6a; font-size:0.78rem; letter-spacing:0.3px;
            border-top: 1px solid #1a1a35; margin-top: 24px;
        ">
            Transcript Summarizer &nbsp;·&nbsp;
            Powered by <strong>whisper.cpp</strong> + <strong>Ollama</strong> +
            <strong>PyTorch</strong> + <strong>Gradio</strong>
        </div>
        """)

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    """
    Build and launch the Gradio application.

    Environment variables:
        WHISPER_SERVER_URL  : Override the default whisper.cpp server URL.
        OLLAMA_SERVER_URL   : Override the default Ollama server URL.
        APP_PORT            : HTTP port for the Gradio app (default 7860).
        APP_SHARE           : Set to '1' to create a public Gradio share link.
    """
    port = int(os.getenv("APP_PORT", "7860"))
    share = os.getenv("APP_SHARE", "0") == "1"

    logger.info("Starting Transcript Summarizer on port %d (share=%s)", port, share)
    logger.info("  whisper.cpp → %s", WHISPER_SERVER_URL)
    logger.info("  Ollama      → %s", OLLAMA_SERVER_URL)

    app = build_ui()
    app.launch(
        server_port=port,
        share=share,
        show_error=True,
        favicon_path=None,
    )


if __name__ == "__main__":
    main()
