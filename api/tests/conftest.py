"""Pytest fixtures for generating synthetic audio and video test files."""

import subprocess
from pathlib import Path
import tempfile
import numpy as np
import pytest
import soundfile as sf


@pytest.fixture(scope="session")
def test_temp_dir():
    """Session-scoped temporary directory for fixtures."""
    with tempfile.TemporaryDirectory(prefix="cleanaudio_test_") as tmp:
        yield Path(tmp)


@pytest.fixture
def synthetic_sine_noise_wav(tmp_path):
    """
    Generates a 3-second 44.1 kHz stereo WAV file with a 440 Hz sine wave + Gaussian noise.
    """
    sr = 44100
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sine = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    noise = 0.05 * np.random.normal(0, 1, len(t))
    combined = (sine + noise).astype(np.float32)
    stereo_audio = np.column_stack([combined, combined])

    wav_path = tmp_path / "sine_noise_sample.wav"
    sf.write(str(wav_path), stereo_audio, sr, subtype="PCM_16")
    return wav_path


@pytest.fixture
def synthetic_mp4_video(tmp_path, synthetic_sine_noise_wav):
    """
    Generates a 3-second MP4 video muxed with the synthetic sine+noise audio.
    """
    mp4_path = tmp_path / "sample_video.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", "testsrc=duration=3:size=320x240:rate=25",
        "-i", str(synthetic_sine_noise_wav),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        str(mp4_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return mp4_path


@pytest.fixture
def synthetic_no_audio_video(tmp_path):
    """
    Generates a 1-second MP4 video that contains ONLY a video stream (no audio stream).
    """
    no_audio_path = tmp_path / "no_audio.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", "testsrc=duration=1:size=160x120:rate=10",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-an",
        str(no_audio_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return no_audio_path


@pytest.fixture
def synthetic_over_25min_audio(tmp_path):
    """
    Generates a media file with duration > 1500 seconds (1505 seconds / ~25.08 minutes).
    Uses anullsrc silent MP3 for instant generation with minimal disk footprint (~23MB).
    """
    long_mp3 = tmp_path / "over_25min.mp3"
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", "anullsrc=r=44100:cl=stereo",
        "-t", "1505",
        "-c:a", "libmp3lame",
        "-b:a", "128k",
        str(long_mp3),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return long_mp3
