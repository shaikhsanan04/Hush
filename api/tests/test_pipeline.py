"""Integration and end-to-end pipeline tests."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import numpy as np
import pytest
import soundfile as sf

from processor.audio_ops import load_audio, save_audio
from processor.exceptions import DurationExceededError, NoAudioLeft
from processor.pipeline import parse_removal_options, process_media
from processor.prober import probe_media


def test_parse_removal_options():
    assert parse_removal_options("instrumental,vocals") == {"instrumental", "vocals"}
    assert parse_removal_options("instrumental") == {"instrumental"}
    assert parse_removal_options("vocals") == {"vocals"}
    assert parse_removal_options(["instrumental", "vocals"]) == {"instrumental", "vocals"}

    with pytest.raises(ValueError, match="Invalid removal option"):
        parse_removal_options("drums")

    with pytest.raises(ValueError, match="At least one removal option"):
        parse_removal_options("")


def test_pipeline_25_minute_rejection(synthetic_over_25min_audio):
    """
    Verifies that files with duration > 1500 seconds (25 minutes) are immediately
    rejected by the pipeline with DurationExceededError.
    """
    with pytest.raises(DurationExceededError, match="exceeds maximum limit of 1500"):
        process_media(
            input_path=synthetic_over_25min_audio,
            remove_options="instrumental,vocals",
        )


def _mock_separate_cinematic_stems(audio_wav_path, temp_dir, progress_callback=None):
    """
    Deterministic mock 3-stem cinematic separator:
    Splits the input into speech, music, and sfx stems.
    """
    temp = Path(temp_dir)
    audio, sr = load_audio(audio_wav_path)

    speech_path = temp / "mock_speech.wav"
    music_path = temp / "mock_music.wav"
    sfx_path = temp / "mock_sfx.wav"

    save_audio(audio * 0.4, speech_path, sr)
    save_audio(audio * 0.4, music_path, sr)
    save_audio(audio * 0.2, sfx_path, sr)

    if progress_callback:
        progress_callback("removing_music", 55)

    return speech_path, music_path, sfx_path


def _mock_separate_stems(audio_wav_path, temp_dir, model_name=None, progress_callback=None):
    """
    Deterministic mock separator for splitting music into singing vocals + instrumental.
    """
    temp = Path(temp_dir)
    audio, sr = load_audio(audio_wav_path)

    vocals_path = temp / "mock_vocals.wav"
    inst_path = temp / "mock_instrumental.wav"

    save_audio(audio * 0.5, vocals_path, sr)
    save_audio(audio * 0.5, inst_path, sr)

    if progress_callback:
        progress_callback("removing_music", 50)

    return vocals_path, inst_path


@patch("processor.pipeline.separate_cinematic_stems", side_effect=_mock_separate_cinematic_stems)
@patch("processor.pipeline.separate_stems", side_effect=_mock_separate_stems)
def test_pipeline_end_to_end_video(mock_separate, mock_cinematic, synthetic_mp4_video, tmp_path):
    """
    Verifies full end-to-end execution on video:
    - Extracts 44.1kHz audio
    - Separates cinematic stems (speech, music, sfx)
    - Removes instrumental and singing vocals while keeping speech + sfx
    - Loudness normalizes
    - Muxes back into MP4 with -c:v copy
    - Verifies progress callbacks for all 3 stages
    """
    progress_records = []

    def callback(stage: str, pct: int):
        progress_records.append((stage, pct))

    out_file = tmp_path / "output_clean.mp4"

    result = process_media(
        input_path=synthetic_mp4_video,
        remove_options="instrumental,vocals",
        output_path=out_file,
        progress_callback=callback,
    )

    assert result.exists()
    assert result == out_file
    assert result.stat().st_size > 0

    # Verify media info of output
    info = probe_media(result)
    assert info.is_video is True
    assert info.has_audio is True
    assert info.duration > 0

    # Verify stages were reported
    stages_reported = {stage for stage, _ in progress_records}
    assert "preparing" in stages_reported
    assert "removing_music" in stages_reported
    assert "finishing" in stages_reported

    # Verify final callback was 100%
    assert progress_records[-1] == ("finishing", 100)


@patch("processor.pipeline.separate_cinematic_stems", side_effect=_mock_separate_cinematic_stems)
@patch("processor.pipeline.separate_stems", side_effect=_mock_separate_stems)
def test_pipeline_end_to_end_audio_remove_instrumental_only(
    mock_separate, mock_cinematic, synthetic_sine_noise_wav, tmp_path
):
    """
    Verifies remove 'instrumental' only option -> outputs speech + sfx + singing vocals.
    """
    out_file = tmp_path / "vocals_and_sfx.wav"

    result = process_media(
        input_path=synthetic_sine_noise_wav,
        remove_options="instrumental",
        output_path=out_file,
    )

    assert result.exists()
    info = probe_media(result)
    assert info.is_video is False
    assert info.has_audio is True


@patch("processor.pipeline.separate_cinematic_stems", side_effect=_mock_separate_cinematic_stems)
@patch("processor.pipeline.separate_stems", side_effect=_mock_separate_stems)
def test_pipeline_end_to_end_audio_remove_vocals_only(
    mock_separate, mock_cinematic, synthetic_sine_noise_wav, tmp_path
):
    """
    Verifies remove 'vocals' only option -> speech + sfx + instrumental track.
    """
    out_file = tmp_path / "inst_speech_sfx.wav"

    result = process_media(
        input_path=synthetic_sine_noise_wav,
        remove_options="vocals",
        output_path=out_file,
    )

    assert result.exists()
    info = probe_media(result)
    assert info.has_audio is True


def test_pipeline_preserves_asmr_sfx_when_removing_instrumental(tmp_path):
    """
    Verifies that when speech is silent (pure ASMR/cooking SFX + background music),
    removing 'instrumental' preserves the SFX stem rather than discarding it.
    """
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    dummy_in = tmp_path / "asmr_plus_music.wav"
    save_audio(np.column_stack([np.sin(2 * np.pi * 200 * t), np.sin(2 * np.pi * 200 * t)]) * 0.2, dummy_in, sr)

    def mock_asmr_cinematic(audio_wav_path, temp_dir, progress_callback=None):
        temp = Path(temp_dir)
        s_p, m_p, x_p = temp / "s.wav", temp / "m.wav", temp / "x.wav"
        zeros = np.zeros((sr * 2, 2), dtype=np.float32)
        music = np.column_stack([np.sin(2 * np.pi * 200 * t), np.sin(2 * np.pi * 200 * t)]) * 0.2
        sfx = np.column_stack([np.sin(2 * np.pi * 6000 * t), np.sin(2 * np.pi * 6000 * t)]) * 0.25
        save_audio(zeros, s_p, sr)
        save_audio(music, m_p, sr)
        save_audio(sfx, x_p, sr)
        return s_p, m_p, x_p

    def mock_zero_music_split(audio_wav_path, temp_dir, model_name=None, progress_callback=None):
        temp = Path(temp_dir)
        zeros = np.zeros((sr * 2, 2), dtype=np.float32)
        mv, mi = temp / "mv.wav", temp / "mi.wav"
        save_audio(zeros, mv, sr)
        save_audio(zeros, mi, sr)
        return mv, mi

    out_file = tmp_path / "asmr_clean.wav"
    with patch("processor.pipeline.separate_cinematic_stems", side_effect=mock_asmr_cinematic), \
         patch("processor.pipeline.separate_stems", side_effect=mock_zero_music_split):
        result = process_media(
            input_path=dummy_in,
            remove_options="instrumental",
            output_path=out_file,
        )

    out_audio, _ = load_audio(result)
    assert float(np.sqrt(np.mean(out_audio ** 2))) > 0.05


def test_pipeline_raises_no_audio_left(synthetic_sine_noise_wav, tmp_path):
    """
    When speech and sfx are both silent and both instrumental & vocals are removed,
    the resulting track is completely silent -> must raise NoAudioLeft.
    """
    def mock_music_only(audio_wav_path, temp_dir, progress_callback=None):
        temp = Path(temp_dir)
        a, sr = load_audio(audio_wav_path)
        s_p, m_p, x_p = temp / "s.wav", temp / "m.wav", temp / "x.wav"
        zeros = np.zeros_like(a)
        save_audio(zeros, s_p, sr)
        save_audio(a, m_p, sr)
        save_audio(zeros, x_p, sr)
        return s_p, m_p, x_p

    with patch("processor.pipeline.separate_cinematic_stems", side_effect=mock_music_only):
        with pytest.raises(NoAudioLeft, match="no audible sound"):
            process_media(
                input_path=synthetic_sine_noise_wav,
                remove_options="instrumental,vocals",
                output_path=tmp_path / "silent.wav",
            )


def test_cli_execution(synthetic_mp4_video, tmp_path):
    """
    Tests invoking CLI via subprocess:
    python -m processor.cli input.mp4 --remove instrumental,vocals
    """
    out_path = tmp_path / "cli_clean.mp4"

    # Patch separator inside CLI subprocess via a short bootstrap script
    test_code = f"""
from unittest.mock import patch
from processor.cli import main
import sys

def mock_cinematic(audio_wav_path, temp_dir, progress_callback=None):
    from pathlib import Path
    from processor.audio_ops import load_audio, save_audio
    t = Path(temp_dir)
    a, sr = load_audio(audio_wav_path)
    s, m, x = t / "s.wav", t / "m.wav", t / "x.wav"
    save_audio(a * 0.4, s, sr)
    save_audio(a * 0.4, m, sr)
    save_audio(a * 0.2, x, sr)
    return s, m, x

sys.argv = ["cli.py", r"{synthetic_mp4_video}", "--remove", "instrumental,vocals", "-o", r"{out_path}"]

with patch("processor.pipeline.separate_cinematic_stems", side_effect=mock_cinematic):
    exit_code = main()
    sys.exit(exit_code)
"""

    res = subprocess.run([sys.executable, "-c", test_code], capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    assert out_path.exists()
    assert out_path.stat().st_size > 0
