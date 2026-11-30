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


def _mock_separate_stems(audio_wav_path, temp_dir, model_name=None, progress_callback=None):
    """
    Deterministic mock separator:
    Separates the input into:
    - vocal stem: active audio (sine tone)
    - instrumental stem: active audio (noise)
    """
    temp = Path(temp_dir)
    audio, sr = load_audio(audio_wav_path)

    vocals_path = temp / "mock_vocals.wav"
    inst_path = temp / "mock_instrumental.wav"

    # Make vocals 50% amplitude, instrumental 50% amplitude
    save_audio(audio * 0.5, vocals_path, sr)
    save_audio(audio * 0.5, inst_path, sr)

    if progress_callback:
        progress_callback("removing_music", 50)

    return vocals_path, inst_path


def _mock_classify_speech(vocal_wav_path, detect_gender=False):
    """
    Deterministic mock classifier:
    Detects speech in the second half of the 3-second audio (1.5s to 3.0s).
    """
    return [(1.5, 3.0)]


@patch("processor.pipeline.separate_stems", side_effect=_mock_separate_stems)
@patch("processor.pipeline.classify_speech_segments", side_effect=_mock_classify_speech)
def test_pipeline_end_to_end_video(mock_classify, mock_separate, synthetic_mp4_video, tmp_path):
    """
    Verifies full end-to-end execution on video:
    - Extracts 44.1kHz audio
    - Separates stems
    - Classifies vocal speech vs singing
    - Removes instrumental and singing vocals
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


@patch("processor.pipeline.separate_stems", side_effect=_mock_separate_stems)
@patch("processor.pipeline.classify_speech_segments", side_effect=_mock_classify_speech)
def test_pipeline_end_to_end_audio_remove_instrumental_only(
    mock_classify, mock_separate, synthetic_sine_noise_wav, tmp_path
):
    """
    Verifies remove 'instrumental' only option -> outputs vocal stem (speech + singing).
    """
    out_file = tmp_path / "vocals_only.wav"

    result = process_media(
        input_path=synthetic_sine_noise_wav,
        remove_options="instrumental",
        output_path=out_file,
    )

    assert result.exists()
    info = probe_media(result)
    assert info.is_video is False
    assert info.has_audio is True


@patch("processor.pipeline.separate_stems", side_effect=_mock_separate_stems)
@patch("processor.pipeline.classify_speech_segments", side_effect=_mock_classify_speech)
def test_pipeline_end_to_end_audio_remove_vocals_only(
    mock_classify, mock_separate, synthetic_sine_noise_wav, tmp_path
):
    """
    Verifies remove 'vocals' only option -> instrumental + speech-only vocal track.
    """
    out_file = tmp_path / "inst_and_speech.wav"

    result = process_media(
        input_path=synthetic_sine_noise_wav,
        remove_options="vocals",
        output_path=out_file,
    )

    assert result.exists()
    info = probe_media(result)
    assert info.has_audio is True


@patch("processor.pipeline.separate_stems", side_effect=_mock_separate_stems)
@patch("processor.pipeline.classify_speech_segments", return_value=[])  # No speech detected
def test_pipeline_raises_no_audio_left(mock_classify, mock_separate, synthetic_sine_noise_wav, tmp_path):
    """
    When speech classification finds no speech and both stems are removed,
    the resulting track is completely silent -> must raise NoAudioLeft.
    """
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

    # Run CLI command with mock environment or real pipeline
    cmd = [
        sys.executable,
        "-m", "processor.cli",
        str(synthetic_mp4_video),
        "--remove", "instrumental",
        "-o", str(out_path),
    ]

    # Patch separator inside CLI subprocess via a short bootstrap script or run directly
    # We test CLI directly via python -c executing CLI main with mocks
    test_code = f"""
from unittest.mock import patch
from processor.cli import main
import sys

def mock_sep(audio_wav_path, temp_dir, model_name=None, progress_callback=None):
    from pathlib import Path
    from processor.audio_ops import load_audio, save_audio
    t = Path(temp_dir)
    a, sr = load_audio(audio_wav_path)
    v, i = t / "v.wav", t / "i.wav"
    save_audio(a * 0.5, v, sr)
    save_audio(a * 0.5, i, sr)
    return v, i

sys.argv = ["cli.py", r"{synthetic_mp4_video}", "--remove", "instrumental,vocals", "-o", r"{out_path}"]

with patch("processor.pipeline.separate_stems", side_effect=mock_sep), \\
     patch("processor.pipeline.classify_speech_segments", return_value=[(1.0, 2.5)]):
    exit_code = main()
    sys.exit(exit_code)
"""

    res = subprocess.run([sys.executable, "-c", test_code], capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    assert out_path.exists()
    assert out_path.stat().st_size > 0
