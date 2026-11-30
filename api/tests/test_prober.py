"""Unit tests for media probing and validation (ffprobe)."""

from pathlib import Path
import pytest

from processor.exceptions import (
    DurationExceededError,
    InvalidInputFormatError,
    NoAudioStreamError,
    ProcessorError,
)
from processor.prober import probe_media


def test_probe_valid_audio(synthetic_sine_noise_wav):
    info = probe_media(synthetic_sine_noise_wav)
    assert info.has_audio is True
    assert info.is_video is False
    assert info.duration == pytest.approx(3.0, abs=0.2)
    assert info.audio_channels == 2
    assert info.audio_sample_rate == 44100
    assert info.extension == ".wav"


def test_probe_valid_video(synthetic_mp4_video):
    info = probe_media(synthetic_mp4_video)
    assert info.has_audio is True
    assert info.is_video is True
    assert info.duration == pytest.approx(3.0, abs=0.2)
    assert info.extension == ".mp4"


def test_probe_rejects_no_audio_stream(synthetic_no_audio_video):
    with pytest.raises(NoAudioStreamError, match="No audio stream found"):
        probe_media(synthetic_no_audio_video)


def test_probe_rejects_over_25_minutes(synthetic_over_25min_audio):
    with pytest.raises(DurationExceededError, match="exceeds maximum limit of 1500"):
        probe_media(synthetic_over_25min_audio)


def test_probe_rejects_unsupported_extension(tmp_path):
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("not a media file")
    with pytest.raises(InvalidInputFormatError, match="Unsupported format"):
        probe_media(txt_file)


def test_probe_rejects_nonexistent_file(tmp_path):
    missing_file = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FileNotFoundError):
        probe_media(missing_file)
