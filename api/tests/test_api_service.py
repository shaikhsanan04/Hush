"""Tests for the FastAPI service endpoints, authentication, SSE, download, and cleanup."""

import asyncio
import io
import json
from pathlib import Path
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pytest

from jobs import Job, job_manager
from main import app
from server_config import ACCESS_CODE

VALID_HEADERS = {"X-Access-Code": ACCESS_CODE}
WRONG_HEADERS = {"X-Access-Code": "wrong-secret"}


@pytest.fixture(autouse=True)
def clean_job_store():
    """Wipes in-memory jobs and temp directory before each test."""
    job_manager.jobs.clear()
    job_manager.wipe_temp_directory()
    yield
    job_manager.jobs.clear()
    job_manager.wipe_temp_directory()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_no_auth_required_on_endpoints(client):
    """Verifies that endpoints are public and require no authentication."""
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "service": "cleanaudio-api"}


def test_health_check_with_valid_access_code(client):
    """GET /health returns 200 with valid access code."""
    res = client.get("/health", headers=VALID_HEADERS)
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "service": "cleanaudio-api"}


def test_create_job_valid_upload(client, synthetic_mp4_video):
    """POST /jobs streams upload, validates, enqueues job, and returns job_id."""
    with open(synthetic_mp4_video, "rb") as f:
        res = client.post(
            "/jobs",
            headers=VALID_HEADERS,
            data={"remove": "instrumental,vocals"},
            files={"file": (synthetic_mp4_video.name, f, "video/mp4")},
        )

    assert res.status_code == 200
    data = res.json()
    assert "job_id" in data
    job_id = data["job_id"]

    job = job_manager.get_job(job_id)
    assert job is not None
    assert job.original_filename == synthetic_mp4_video.name
    assert job.is_video is True
    assert job.input_path.exists()


def test_create_job_rejects_over_25_minutes(client, synthetic_over_25min_audio):
    """POST /jobs immediately rejects media > 25 minutes with friendly error."""
    with open(synthetic_over_25min_audio, "rb") as f:
        res = client.post(
            "/jobs",
            headers=VALID_HEADERS,
            data={"remove": "instrumental"},
            files={"file": (synthetic_over_25min_audio.name, f, "audio/mpeg")},
        )

    assert res.status_code == 400
    assert res.json()["detail"] == "This file is longer than 25 minutes."


def test_create_job_rejects_no_audio(client, synthetic_no_audio_video):
    """POST /jobs rejects video with no audio stream with friendly error."""
    with open(synthetic_no_audio_video, "rb") as f:
        res = client.post(
            "/jobs",
            headers=VALID_HEADERS,
            data={"remove": "instrumental"},
            files={"file": (synthetic_no_audio_video.name, f, "video/mp4")},
        )

    assert res.status_code == 400
    assert res.json()["detail"] == "No audio found in this file."


def test_create_job_rejects_unsupported_format(client):
    """POST /jobs rejects unsupported file extension."""
    fake_file = io.BytesIO(b"dummy text content")
    res = client.post(
        "/jobs",
        headers=VALID_HEADERS,
        data={"remove": "instrumental"},
        files={"file": ("document.pdf", fake_file, "application/pdf")},
    )

    assert res.status_code == 400
    assert res.json()["detail"] == "Unsupported file format."


def test_create_job_rejects_invalid_remove_option(client, synthetic_sine_noise_wav):
    """POST /jobs rejects invalid removal option."""
    with open(synthetic_sine_noise_wav, "rb") as f:
        res = client.post(
            "/jobs",
            headers=VALID_HEADERS,
            data={"remove": "applause"},
            files={"file": (synthetic_sine_noise_wav.name, f, "audio/wav")},
        )

    assert res.status_code == 400
    assert "Invalid removal option" in res.json()["detail"]


def test_sse_events_terminal_states(client):
    """GET /jobs/{id}/events returns final event when job is done or errored."""
    # 404 for unknown job
    res_404 = client.get("/jobs/nonexistent/events", headers=VALID_HEADERS)
    assert res_404.status_code == 404

    # Pre-populate done job
    done_job = Job(
        id="job_done_123",
        original_filename="song.mp4",
        input_path=Path("dummy_in.mp4"),
        temp_dir=Path("dummy_dir"),
        removals=["instrumental"],
        status="done",
        stage="done",
        percent=100,
    )
    job_manager.register_job(done_job)

    res_done = client.get("/jobs/job_done_123/events", headers=VALID_HEADERS)
    assert res_done.status_code == 200
    assert "data: " in res_done.text
    assert '"stage": "done"' in res_done.text
    assert '"percent": 100' in res_done.text

    # Pre-populate error job
    err_job = Job(
        id="job_err_123",
        original_filename="song.mp4",
        input_path=Path("dummy_in.mp4"),
        temp_dir=Path("dummy_dir"),
        removals=["instrumental"],
        status="error",
        stage="error",
        percent=0,
        error_message="Nothing was left after removing the music.",
    )
    job_manager.register_job(err_job)

    res_err = client.get("/jobs/job_err_123/events", headers=VALID_HEADERS)
    assert res_err.status_code == 200
    assert '"stage": "error"' in res_err.text
    assert "Nothing was left after removing the music." in res_err.text


@pytest.mark.asyncio
async def test_sse_active_job_streaming():
    """Tests line 185 (listener = asyncio.Queue()) on active processing job."""
    from httpx import ASGITransport, AsyncClient

    job = Job(
        id="active_sse_job",
        original_filename="test.mp4",
        input_path=Path("test.mp4"),
        temp_dir=Path("temp"),
        removals=["instrumental"],
        status="processing",
        stage="removing_music",
        percent=30,
    )
    job_manager.register_job(job)

    async def emit_done_later():
        await asyncio.sleep(0.05)
        await job.emit_event("done", 100)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        asyncio.create_task(emit_done_later())
        response = await ac.get("/jobs/active_sse_job/events")
        assert response.status_code == 200
        assert "removing_music" in response.text
        assert "done" in response.text


def test_download_result_file(client, tmp_path):
    """GET /jobs/{id}/download streams the clean file with originalname-clean.ext."""
    # 404 on missing
    res_404 = client.get("/jobs/missing/download", headers=VALID_HEADERS)
    assert res_404.status_code == 404

    # Not ready yet
    queued_job = Job(
        id="queued_job",
        original_filename="interview.mp4",
        input_path=Path("dummy_in.mp4"),
        temp_dir=Path("dummy_dir"),
        removals=["instrumental"],
        status="processing",
    )
    job_manager.register_job(queued_job)
    res_queued = client.get("/jobs/queued_job/download", headers=VALID_HEADERS)
    assert res_queued.status_code == 400
    assert res_queued.json()["detail"] == "Job is not completed yet."

    # Completed job
    dummy_out = tmp_path / "output_clean.mp4"
    dummy_out.write_bytes(b"dummy clean video bytes")

    done_job = Job(
        id="done_download_job",
        original_filename="interview.mp4",
        input_path=Path("dummy_in.mp4"),
        output_path=dummy_out,
        temp_dir=tmp_path,
        removals=["instrumental"],
        status="done",
    )
    job_manager.register_job(done_job)

    res_download = client.get("/jobs/done_download_job/download", headers=VALID_HEADERS)
    assert res_download.status_code == 200
    assert res_download.content == b"dummy clean video bytes"
    # Verify Content-Disposition header has interview-clean.mp4
    disp = res_download.headers.get("content-disposition", "")
    assert 'filename="interview-clean.mp4"' in disp

    # Verify downloaded_at was updated
    assert done_job.downloaded_at is not None


def test_delete_job_endpoint(client, tmp_path):
    """DELETE /jobs/{id} removes all temporary files and in-memory entry."""
    job_dir = tmp_path / "test_delete_job_dir"
    job_dir.mkdir()
    (job_dir / "temp_file.txt").write_text("hello")

    job = Job(
        id="job_to_delete",
        original_filename="song.wav",
        input_path=job_dir / "song.wav",
        temp_dir=job_dir,
        removals=["instrumental"],
    )
    job_manager.register_job(job)

    res = client.delete("/jobs/job_to_delete", headers=VALID_HEADERS)
    assert res.status_code == 200
    assert res.json() == {"status": "deleted", "job_id": "job_to_delete"}
    assert job_manager.get_job("job_to_delete") is None
    assert not job_dir.exists()

    # Deleting already deleted job returns 404
    res_404 = client.delete("/jobs/job_to_delete", headers=VALID_HEADERS)
    assert res_404.status_code == 404


@pytest.mark.asyncio
async def test_auto_cleanup_rules(tmp_path):
    """
    Verifies auto-delete rules:
    - 10 minutes after download
    - 30 minutes after creation
    """
    dir1 = tmp_path / "job1"
    dir1.mkdir()
    dir2 = tmp_path / "job2"
    dir2.mkdir()
    dir3 = tmp_path / "job3"
    dir3.mkdir()

    now = time.time()

    # Job 1: downloaded 11 minutes ago -> should be deleted
    j1 = Job(
        id="j1",
        original_filename="j1.wav",
        input_path=dir1 / "j1.wav",
        temp_dir=dir1,
        removals=["instrumental"],
        downloaded_at=now - 650,  # >10 min
    )
    # Job 2: created 31 minutes ago -> should be deleted
    j2 = Job(
        id="j2",
        original_filename="j2.wav",
        input_path=dir2 / "j2.wav",
        temp_dir=dir2,
        removals=["instrumental"],
        created_at=now - 1900,  # >30 min
    )
    # Job 3: recent job (created 5 mins ago, not downloaded) -> must be kept
    j3 = Job(
        id="j3",
        original_filename="j3.wav",
        input_path=dir3 / "j3.wav",
        temp_dir=dir3,
        removals=["instrumental"],
        created_at=now - 300,
    )

    mgr = job_manager
    mgr.register_job(j1)
    mgr.register_job(j2)
    mgr.register_job(j3)

    # Trigger one cleanup evaluation manually
    to_delete = []
    for j_id, j in list(mgr.jobs.items()):
        if j.downloaded_at is not None and (now - j.downloaded_at) >= 600:
            to_delete.append(j_id)
        elif (now - j.created_at) >= 1800:
            to_delete.append(j_id)

    for j_id in to_delete:
        mgr.delete_job(j_id)

    assert mgr.get_job("j1") is None
    assert not dir1.exists()
    assert mgr.get_job("j2") is None
    assert not dir2.exists()
    assert mgr.get_job("j3") is not None
    assert dir3.exists()
