"""cleanaudio audio and video processing package."""

from .config import (
    DEFAULT_SEPARATION_MODEL,
    MAX_DURATION_SECONDS,
    MAX_FILE_SIZE_BYTES,
)
from .exceptions import (
    DurationExceededError,
    InvalidInputFormatError,
    NoAudioLeft,
    NoAudioStreamError,
    ProcessorError,
)
from .pipeline import process_media
from .prober import MediaInfo, probe_media

__all__ = [
    "process_media",
    "probe_media",
    "MediaInfo",
    "ProcessorError",
    "NoAudioLeft",
    "NoAudioStreamError",
    "DurationExceededError",
    "InvalidInputFormatError",
    "DEFAULT_SEPARATION_MODEL",
    "MAX_DURATION_SECONDS",
    "MAX_FILE_SIZE_BYTES",
]
