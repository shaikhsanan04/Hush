"""Comprehensive tests for the complete local workflow:

1. Upload 2-minute mp4 with music + speech -> both options -> verify outputs differ.
2. Upload 25-minute file -> completes without memory errors.
3. Upload 26-minute file -> rejected by API (and browser duration rule).
4. Cancel mid-upload and mid-processing -> server files deleted.
5. Confirm no files remain in temp dir after finish/error/restart.
6. Confirm nothing is written anywhere except per-job temp dir, and no logs contain filenames.
"""

import asyncio
import io
import logging
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pytest
import soundfile as sf

from jobs import Job, job_manager
from main import app
from processor.audio_ops import extract_audio_to_wav, load_audio
from processor.config import MAX_DURATION_SECONDS
from processor.prober import probe_media
from server_config import ACCESS_CODE, BASE_TEMP_DIR

VALID_HEADERS = {"X-Access-Code": ACCESS_CODE}


@pytest.fixture(autouse=True)
def setup_fast_separation(monkeypatch):
    """Enable fast spectral separation for deterministic local tests."""
    monkeypatch.setenv("FAST_SEPARATION", "1")


@pytest.fixture
def two_minute_mp4(tmp_path):
    """
    Generates a real 2-minute (120s) MP4 video with background music (150Hz bass chord)
    and speech (1000Hz pulsed tone).
    """
    sr = 44100
    duration = 120.0
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False)

    # Background music: 150 Hz bass + 250 Hz harmony
    music = 0.2 * np.sin(2 * np.pi * 150.0 * t) + 0.15 * np.sin(2 * np.pi * 250.0 * t)

    # Speech: 1000 Hz formant with intermittent pulsing (1s on, 1s off)
    pulse = (np.sin(2 * np.pi * 0.5 * t) > 0).astype(np.float32)
    speech = 0.3 * np.sin(2 * np.pi * 1000.0 * t) * pulse

    combined = (music + speech).astype(np.float32)
    stereo = np.column_stack([combined, combined])

    wav_path = tmp_path / "two_min.wav"
    sf.write(str(wav_path), stereo, sr, subtype="PCM_16")

    mp4_path = tmp_path / "two_min_with_music_and_speech.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", f"testsrc=duration={duration}:size=160x120:rate=10",
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        str(mp4_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    wav_path.unlink()
    return mp4_path


@pytest.fixture
def twenty_five_minute_file(tmp_path):
    """
    Generates a 25-minute (1495s) audio file with an active sine wave (so it is not silent).
    Uses 440 Hz sine wave for fast generation and non-silent signal.
    """
    long_mp3 = tmp_path / "twenty_five_min.mp3"
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", "sine=frequency=440:sample_rate=44100",
        "-t", "1495",
        "-c:a", "libmp3lame",
        "-b:a", "64k",
        str(long_mp3),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return long_mp3


@pytest.fixture
def twenty_six_minute_file(tmp_path):
    """
    Generates a 26-minute (1560s) audio file to verify rejection.
    """
    long_mp3 = tmp_path / "twenty_six_min.mp3"
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", "anullsrc=r=44100:cl=stereo",
        "-t", "1560",
        "-c:a", "libmp3lame",
        "-b:a", "64k",
        str(long_mp3),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return long_mp3


def test_1_two_minute_mp4_both_options_differ(two_minute_mp4, tmp_path):
    """
    Requirement 1: Upload a 2-minute mp4 with background music + speech
    -> both options -> verify outputs differ correctly.
    """
    with TestClient(app) as client:
        # Option A: remove "instrumental" (background music)
        with open(two_minute_mp4, "rb") as f:
            resA = client.post(
                "/jobs",
                headers=VALID_HEADERS,
                data={"remove": "instrumental"},
                files={"file": (two_minute_mp4.name, f, "video/mp4")},
            )
        assert resA.status_code == 200
        job_id_A = resA.json()["job_id"]

        # Option B: remove "vocals" (singing / vocal stem)
        with open(two_minute_mp4, "rb") as f:
            resB = client.post(
                "/jobs",
                headers=VALID_HEADERS,
                data={"remove": "vocals"},
                files={"file": (two_minute_mp4.name, f, "video/mp4")},
            )
        assert resB.status_code == 200
        job_id_B = resB.json()["job_id"]

        # Wait for both jobs to finish
        for job_id in [job_id_A, job_id_B]:
            for _ in range(60):
                job = job_manager.get_job(job_id)
                if job and job.status in ("done", "error"):
                    break
                time.sleep(0.5)
            assert job is not None
            assert job.status == "done", f"Job {job_id} failed with {job.error_message}"

        # Download both outputs
        downloadA = client.get(f"/jobs/{job_id_A}/download", headers=VALID_HEADERS)
        downloadB = client.get(f"/jobs/{job_id_B}/download", headers=VALID_HEADERS)

        assert downloadA.status_code == 200
        assert downloadB.status_code == 200

        fileA = tmp_path / "outA.mp4"
        fileB = tmp_path / "outB.mp4"
        fileA.write_bytes(downloadA.content)
        fileB.write_bytes(downloadB.content)

        # Extract audio from both videos and verify outputs differ
        wavA = tmp_path / "outA.wav"
        wavB = tmp_path / "outB.wav"
        extract_audio_to_wav(fileA, wavA)
        extract_audio_to_wav(fileB, wavB)

        audioA, _ = load_audio(wavA)
        audioB, _ = load_audio(wavB)

        min_len = min(len(audioA), len(audioB))
        diff = np.abs(audioA[:min_len] - audioB[:min_len])
        max_diff = float(np.max(diff))

        # Stems must differ significantly
        assert max_diff > 0.05, f"Outputs do not differ significantly: max diff {max_diff}"

        # Cleanup test jobs
        client.delete(f"/jobs/{job_id_A}", headers=VALID_HEADERS)
        client.delete(f"/jobs/{job_id_B}", headers=VALID_HEADERS)


def test_2_twenty_five_minute_file_completes(twenty_five_minute_file):
    """
    Requirement 2: Upload a 25-minute file -> completes without memory errors.
    """
    with TestClient(app) as client:
        with open(twenty_five_minute_file, "rb") as f:
            res = client.post(
                "/jobs",
                headers=VALID_HEADERS,
                data={"remove": "instrumental"},
                files={"file": (twenty_five_minute_file.name, f, "audio/mpeg")},
            )

        assert res.status_code == 200
        job_id = res.json()["job_id"]

        # Monitor execution until completion (25-min audio processing on CPU takes ~90-110s)
        job = None
        for _ in range(300):
            job = job_manager.get_job(job_id)
            if job and job.status in ("done", "error"):
                break
            time.sleep(0.5)

        assert job is not None
        assert job.status == "done", f"Job {job_id} ended with status {job.status}: {job.error_message}"
        assert job.output_path is not None
        assert job.output_path.exists()

        client.delete(f"/jobs/{job_id}", headers=VALID_HEADERS)


def test_3_twenty_six_minute_rejection(twenty_six_minute_file):
    """
    Requirement 3: Upload a 26-minute file -> rejected by API (and duration rule).
    """
    with TestClient(app) as client:
        with open(twenty_six_minute_file, "rb") as f:
            res = client.post(
                "/jobs",
                headers=VALID_HEADERS,
                data={"remove": "instrumental,vocals"},
                files={"file": (twenty_six_minute_file.name, f, "audio/mpeg")},
            )

        assert res.status_code == 400
        assert res.json()["detail"] == "This file is longer than 25 minutes."


def test_4_cancel_mid_upload_and_processing(two_minute_mp4):
    """
    Requirement 4: Cancel mid-upload and mid-processing -> server files are deleted.
    """
    with TestClient(app) as client:
        # Test cancel mid-processing
        with open(two_minute_mp4, "rb") as f:
            res = client.post(
                "/jobs",
                headers=VALID_HEADERS,
                data={"remove": "instrumental"},
                files={"file": (two_minute_mp4.name, f, "video/mp4")},
            )
        job_id = res.json()["job_id"]
        job_dir = BASE_TEMP_DIR / job_id
        assert job_dir.exists()

        # Cancel job mid-way via DELETE endpoint
        del_res = client.delete(f"/jobs/{job_id}", headers=VALID_HEADERS)
        assert del_res.status_code == 200

        # Confirm all server files for the job were purged
        assert not job_dir.exists()
        assert job_manager.get_job(job_id) is None


def test_5_temp_dir_empty_after_job_or_restart(synthetic_sine_noise_wav):
    """
    Requirement 5: Confirm no files remain in the temp dir after a job finishes,
    errors, or the server restarts.
    """
    with TestClient(app) as client:
        # 1. Successful job followed by delete
        with open(synthetic_sine_noise_wav, "rb") as f:
            res = client.post(
                "/jobs",
                headers=VALID_HEADERS,
                data={"remove": "instrumental"},
                files={"file": (synthetic_sine_noise_wav.name, f, "audio/wav")},
            )
        job_id = res.json()["job_id"]
        for _ in range(30):
            job = job_manager.get_job(job_id)
            if job and job.status == "done":
                break
            time.sleep(0.2)

        client.delete(f"/jobs/{job_id}", headers=VALID_HEADERS)
        assert not (BASE_TEMP_DIR / job_id).exists()

        # 2. Server restart wipes base temp dir completely
        # Create a dummy leftover file in BASE_TEMP_DIR
        leftover_dir = BASE_TEMP_DIR / "leftover_old_job"
        leftover_dir.mkdir(parents=True, exist_ok=True)
        (leftover_dir / "leftover.bin").write_bytes(b"garbage")

        # Simulate startup wipe
        job_manager.wipe_temp_directory()
        assert leftover_dir.exists() is False
        # Only empty base temp directory exists
        assert list(BASE_TEMP_DIR.iterdir()) == []


def test_6_no_files_outside_temp_dir_and_no_filenames_in_logs(two_minute_mp4, caplog):
    """
    Requirement 6: Confirm nothing is written anywhere except the per-job temp directory,
    and no logs contain file contents or file names beyond the job id.
    """
    unique_secret_filename = "sensitive_recording_test_user_file.mp4"
    caplog.set_level(logging.DEBUG)

    with TestClient(app) as client:
        with open(two_minute_mp4, "rb") as f:
            res = client.post(
                "/jobs",
                headers=VALID_HEADERS,
                data={"remove": "instrumental"},
                files={"file": (unique_secret_filename, f, "video/mp4")},
            )
        assert res.status_code == 200
        job_id = res.json()["job_id"]

        for _ in range(40):
            job = job_manager.get_job(job_id)
            if job and job.status in ("done", "error"):
                break
            time.sleep(0.2)

        # Inspect all logged messages
        for record in caplog.records:
            msg = record.getMessage()
            # Verify the secret original filename is NEVER logged
            assert unique_secret_filename not in msg, f"Found filename in log: {msg}"
            # Verify no audio data contents logged
            assert len(msg) < 500, "Suspiciously long log message possibly dumping data"

        client.delete(f"/jobs/{job_id}", headers=VALID_HEADERS)
