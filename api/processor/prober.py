"""Media inspection and validation using ffprobe."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Optional, Union

from .config import (
    ACCEPTED_AUDIO_EXTENSIONS,
    ACCEPTED_EXTENSIONS,
    ACCEPTED_VIDEO_EXTENSIONS,
    MAX_DURATION_SECONDS,
    MAX_FILE_SIZE_BYTES,
)
from .exceptions import (
    DurationExceededError,
    InvalidInputFormatError,
    NoAudioStreamError,
    ProcessorError,
)


@dataclass
class MediaInfo:
    """Metadata extracted from media file inspection."""
    path: Path
    duration: float
    is_video: bool
    format_name: str
    extension: str
    has_audio: bool
    audio_channels: int = 2
    audio_sample_rate: int = 44100


def probe_media(file_path: Union[str, Path]) -> MediaInfo:
    """
    Probe the input media file using ffprobe.
    
    Validates:
    - File existence and size (<= 2GB)
    - File extension (accepted video/audio formats)
    - Presence of at least one audio stream
    - Duration <= 1500 seconds (25 minutes)
    """
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError("Input file not found.")

    file_size = path.stat().st_size
    if file_size > MAX_FILE_SIZE_BYTES:
        raise ProcessorError(
            f"File size ({file_size / (1024 * 1024):.1f} MB) exceeds maximum limit of 2 GB"
        )

    ext = path.suffix.lower()
    if ext not in ACCEPTED_EXTENSIONS:
        raise InvalidInputFormatError(
            f"Unsupported format '{ext}'. Accepted extensions: {sorted(ACCEPTED_EXTENSIONS)}"
        )

    # Run ffprobe to get stream and format details in JSON
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        probe_data = json.loads(result.stdout)
    except subprocess.CalledProcessError:
        raise ProcessorError("ffprobe failed to inspect media file.")
    except Exception as e:
        raise ProcessorError("Failed to parse media inspection output.")

    streams = probe_data.get("streams", [])
    format_data = probe_data.get("format", {})

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise NoAudioStreamError("No audio stream found in media file.")

    # Identify whether the file is a video: check video streams (excluding attached images like covers)
    video_streams = [
        s for s in streams
        if s.get("codec_type") == "video"
        and s.get("disposition", {}).get("attached_pic", 0) != 1
    ]
    is_video = (len(video_streams) > 0) or (ext in ACCEPTED_VIDEO_EXTENSIONS)

    # Determine duration: prefer format duration, fallback to stream duration
    duration_str = format_data.get("duration")
    if duration_str is None:
        # Check audio streams
        for a_str in audio_streams:
            if a_str.get("duration"):
                duration_str = a_str.get("duration")
                break

    if duration_str is None:
        raise ProcessorError("Could not determine media duration.")

    try:
        duration = float(duration_str)
    except ValueError:
        raise ProcessorError(f"Invalid duration value '{duration_str}'.")

    if duration > MAX_DURATION_SECONDS:
        raise DurationExceededError(
            f"File duration ({duration:.2f}s) exceeds maximum limit of {MAX_DURATION_SECONDS}s (25 minutes)"
        )

    first_audio = audio_streams[0]
    sample_rate = int(first_audio.get("sample_rate", 44100))
    channels = int(first_audio.get("channels", 2))

    return MediaInfo(
        path=path,
        duration=duration,
        is_video=is_video,
        format_name=format_data.get("format_name", ""),
        extension=ext,
        has_audio=True,
        audio_channels=channels,
        audio_sample_rate=sample_rate,
    )
