"""Unit tests for audio operations, crossfading, silence detection, and muxing."""

from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from processor.audio_ops import (
    apply_speech_mask,
    export_audio_to_format,
    extract_audio_to_wav,
    load_audio,
    loudness_normalize,
    mix_stems,
    mux_video_with_audio,
    save_audio,
    verify_not_silent,
)
from processor.exceptions import NoAudioLeft


def test_extract_audio_to_wav(synthetic_mp4_video, tmp_path):
    extracted_wav = tmp_path / "extracted.wav"
    out = extract_audio_to_wav(synthetic_mp4_video, extracted_wav)
    assert out.exists()

    data, sr = sf.read(str(out))
    assert sr == 44100
    assert data.ndim == 2
    assert data.shape[1] == 2
    assert len(data) > 0


def test_verify_not_silent():
    # Normal signal should pass
    active_audio = np.array([0.5, -0.3, 0.4, -0.2], dtype=np.float32)
    verify_not_silent(active_audio)

    # All zeros should raise NoAudioLeft
    silent_audio = np.zeros((44100, 2), dtype=np.float32)
    with pytest.raises(NoAudioLeft):
        verify_not_silent(silent_audio)

    # Empty array should raise NoAudioLeft
    empty_audio = np.array([], dtype=np.float32)
    with pytest.raises(NoAudioLeft):
        verify_not_silent(empty_audio)


def test_apply_speech_mask_50ms_crossfade():
    sr = 44100
    duration = 2.0
    num_samples = int(duration * sr)
    # Audio with constant amplitude 1.0
    vocal = np.ones((num_samples, 2), dtype=np.float32)

    # Speech interval from 0.5s to 1.5s
    speech_intervals = [(0.5, 1.5)]
    crossfade_sec = 0.05
    fade_samples = int(crossfade_sec * sr)

    masked = apply_speech_mask(vocal, speech_intervals, sample_rate=sr, crossfade_seconds=crossfade_sec)

    # Non-speech region (e.g. at 0.1s) must be muted (amplitude 0)
    non_speech_idx = int(0.1 * sr)
    assert np.allclose(masked[non_speech_idx], 0.0, atol=1e-5)

    # Deep speech region (e.g. at 1.0s) must be preserved (amplitude 1.0)
    speech_idx = int(1.0 * sr)
    assert np.allclose(masked[speech_idx], 1.0, atol=1e-5)

    # The transition from silence to speech should ramp up smoothly (no abrupt jump)
    edge_idx = int(0.5 * sr)
    start_fade = edge_idx - fade_samples // 2
    end_fade = edge_idx + fade_samples // 2

    # Check that amplitude is strictly increasing during transition
    ramp = masked[start_fade:end_fade, 0]
    assert ramp[0] < ramp[-1]
    # Check intermediate values between 0 and 1
    mid_val = ramp[len(ramp) // 2]
    assert 0.1 < mid_val < 0.9


def test_mix_stems():
    stem1 = np.ones((100, 2), dtype=np.float32) * 0.2
    stem2 = np.ones((100, 2), dtype=np.float32) * 0.3
    mixed = mix_stems(stem1, stem2)
    assert mixed.shape == (100, 2)
    assert np.allclose(mixed, 0.5, atol=1e-5)


def test_loudness_normalize(synthetic_sine_noise_wav, tmp_path):
    normalized = tmp_path / "normalized.wav"
    out = loudness_normalize(synthetic_sine_noise_wav, normalized)
    assert out.exists()
    assert out.stat().st_size > 0


def test_mux_video_with_audio(synthetic_mp4_video, synthetic_sine_noise_wav, tmp_path):
    out_video = tmp_path / "muxed.mp4"
    out = mux_video_with_audio(synthetic_mp4_video, synthetic_sine_noise_wav, out_video)
    assert out.exists()
    assert out.stat().st_size > 0


def test_suppress_vocal_bleed_zero_vocal():
    from processor.audio_ops import suppress_vocal_bleed
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    inst = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    vocal = np.zeros_like(inst)
    cleaned = suppress_vocal_bleed(inst, vocal, sr=sr)
    # When no vocal is present, instrumental track is fully preserved (excluding boundary windowing)
    interior = slice(2048, -2048)
    assert np.allclose(cleaned[interior], inst[interior], atol=1e-3)
    rms_ratio = np.sqrt(np.mean(cleaned**2)) / np.sqrt(np.mean(inst**2))
    assert 0.99 < rms_ratio < 1.01


def test_suppress_vocal_bleed_suppresses_vocal_bleed():
    from scipy import signal
    from processor.audio_ops import suppress_vocal_bleed
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # Bass note (60 Hz) + vocal bleed (1000 Hz)
    inst = (0.4 * np.sin(2 * np.pi * 60 * t) + 0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    vocal = (0.6 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    cleaned = suppress_vocal_bleed(inst, vocal, sr=sr)
    # Overall energy must be reduced because 1000 Hz vocal bleed is purged
    assert np.sqrt(np.mean(cleaned**2)) < np.sqrt(np.mean(inst**2))
    # Bass note should remain largely intact
    f, _, z_orig = signal.stft(inst, fs=sr, nperseg=2048)
    _, _, z_clean = signal.stft(cleaned, fs=sr, nperseg=2048)
    bass_bin = np.argmin(np.abs(f - 60))
    vocal_bin = np.argmin(np.abs(f - 1000))
    # Bass power preserved > 85%
    assert np.mean(np.abs(z_clean[bass_bin, :])**2) / np.mean(np.abs(z_orig[bass_bin, :])**2) > 0.85
    # Vocal bleed power attenuated by at least 12 dB
    atten_vocal = 10 * np.log10(np.mean(np.abs(z_clean[vocal_bin, :])**2) / np.mean(np.abs(z_orig[vocal_bin, :])**2))
    assert atten_vocal < -12.0
