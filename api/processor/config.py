"""Configuration constants for cleanaudio processor."""

import os
from pathlib import Path
from typing import Set

# Limits
MAX_DURATION_SECONDS: float = 1500.0  # 25 minutes
MAX_FILE_SIZE_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GB

# Supported formats
ACCEPTED_VIDEO_EXTENSIONS: Set[str] = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
}

ACCEPTED_AUDIO_EXTENSIONS: Set[str] = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
}

ACCEPTED_EXTENSIONS: Set[str] = ACCEPTED_VIDEO_EXTENSIONS | ACCEPTED_AUDIO_EXTENSIONS

# Audio extraction parameters
TARGET_SAMPLE_RATE: int = 44100
TARGET_CHANNELS: int = 2

# Stem separation model constant
# BS-Roformer or MDX-Net model compatible with audio-separator
# Kim_Vocal_2.onnx is an MDX-Net ONNX model offering fast, high-quality vocal/instrumental separation
DEFAULT_SEPARATION_MODEL: str = "Kim_Vocal_2.onnx"

# Evaluation candidate models
CANDIDATE_SEPARATION_MODELS = [
    "Kim_Vocal_2.onnx",                           # Kim Vocal 2 (balanced speech/vocal isolation, fast CPU/GPU)
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt",  # BS-Roformer Viperx (highest SDR, GPU recommended)
    "UVR-MDX-NET-Voc_FT.onnx",                     # MDX-Net Vocal Fine-Tuned (fast ONNX, lightweight)
]

# BandIt v2 3-stem cinematic separation (speech, music, sfx)
BANDIT_SAMPLE_RATE: int = 48000
BANDIT_CHUNK_SECONDS: float = 8.0
BANDIT_OVERLAP_SECONDS: float = 1.0
BANDIT_CKPT_FILENAME: str = "bandit_v2_multi.ckpt"
BANDIT_CKPT_URL: str = (
    "https://huggingface.co/noblebarkrr/mvsepless_resources/resolve/main/bandit_v2/bandit_v2_multi.ckpt"
)


def get_model_cache_dir() -> Path:
    """Returns directory for cached separation checkpoints."""
    env_dir = os.getenv("CLEANAUDIO_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "cleanaudio" / "models").resolve()

# Chunking for long audio to bound memory usage
# Audio longer than CHUNK_THRESHOLD_SECONDS will be processed in overlapping chunks
CHUNK_THRESHOLD_SECONDS: float = 45.0   # 45 seconds
CHUNK_DURATION_SECONDS: float = 30.0    # 30 seconds per chunk
CHUNK_OVERLAP_SECONDS: float = 3.0      # 3 seconds crossfade overlap

# inaSpeechSegmenter gating parameters
# Minimum segment length to filter out spurious singing vibrato and transient spikes
SPEECH_MIN_DURATION_SECONDS: float = 0.35

# Gap bridging: connect natural short pauses (< 250 ms) within continuous speech
SPEECH_BRIDGE_GAP_SECONDS: float = 0.25

# Attack/Pre-roll padding (60 ms) to avoid clipping initial plosives (/p/, /t/, /k/) without bleeding preceding music
SPEECH_PAD_START_SECONDS: float = 0.06

# Hangover padding (80 ms) to avoid cutting trailing syllables without capturing following music
SPEECH_PAD_END_SECONDS: float = 0.08

# Speech/singing crossfade in seconds (40 ms smooth raised-cosine window)
SPEECH_CROSSFADE_SECONDS: float = 0.04

# Comfort blend: strictly 0.0 to prevent any original background music from leaking into the output
SPEECH_COMFORT_BLEND: float = 0.0

# Loudness normalization (EBU R128 standard / loudnorm)
LOUDNORM_I: float = -16.0
LOUDNORM_TP: float = -1.5
LOUDNORM_LRA: float = 11.0

# Silence threshold for NoAudioLeft detection (RMS or peak amplitude below this is considered silent)
SILENCE_THRESHOLD_AMPLITUDE: float = 1e-4
