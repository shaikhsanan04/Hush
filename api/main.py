"""FastAPI service for cleanaudio.

Pure in-memory job handling, background worker queue, streaming uploads,
SSE progress stream, and auto-cleanup.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import shutil
import time
from typing import List, Optional, Union
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from jobs import Job, job_manager
from processor.config import ACCEPTED_EXTENSIONS, MAX_DURATION_SECONDS, MAX_FILE_SIZE_BYTES
from processor.exceptions import (
    DurationExceededError,
    InvalidInputFormatError,
    NoAudioStreamError,
    ProcessorError,
)
from processor.pipeline import parse_removal_options
from processor.prober import probe_media
from server_config import ACCESS_CODE, WEB_ORIGIN


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager: wipes temp directory and starts background worker."""
    job_manager.wipe_temp_directory()
    await job_manager.start()
    yield
    await job_manager.stop()


app = FastAPI(
    title="cleanaudio API",
    description="Ephemeral audio cleaning service with zero user persistence and no authentication.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS configuration limited to web app origin
cors_origins = [o.strip() for o in os.getenv("WEB_ORIGIN", WEB_ORIGIN).split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    """Service health check endpoint."""
    return {"status": "ok", "service": "cleanaudio-api"}


@app.post("/jobs")
async def create_job(
    file: UploadFile = File(...),
    remove: Union[List[str], str] = Form("instrumental,vocals"),
):
    """
    Multipart upload endpoint.
    - Streams upload to a temp file (never loaded fully into memory).
    - Validates size <= 2 GB and duration <= 25 min right after upload.
    - Enqueues job to background worker.
    - Returns {job_id}.
    """
    # Parse removal options
    try:
        # Handle JSON formatted list string e.g. '["instrumental", "vocals"]'
        if isinstance(remove, str) and remove.startswith("[") and remove.endswith("]"):
            try:
                remove = json.loads(remove)
            except Exception:
                pass
        removals = parse_removal_options(remove)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid removal option. Choose 'instrumental', 'vocals', or both.",
        )

    # Validate file extension
    original_filename = file.filename or "uploaded_media"
    ext = Path(original_filename).suffix.lower()
    if not ext or ext not in ACCEPTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format.",
        )

    job_id = uuid.uuid4().hex
    job_temp_dir = job_manager.create_job_temp_dir(job_id)
    temp_input_path = job_temp_dir / f"input{ext}"

    # Stream upload in 1MB chunks to disk to bound memory usage
    CHUNK_SIZE = 1024 * 1024
    total_bytes = 0

    try:
        with open(temp_input_path, "wb") as f:
            while chunk := await file.read(CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    f.close()
                    shutil.rmtree(job_temp_dir, ignore_errors=True)
                    raise HTTPException(
                        status_code=400,
                        detail="This file is larger than 2 GB.",
                    )
                f.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        shutil.rmtree(job_temp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {e}")

    if total_bytes == 0:
        shutil.rmtree(job_temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Validate media immediately after upload using ffprobe
    try:
        media_info = probe_media(temp_input_path)
    except DurationExceededError:
        shutil.rmtree(job_temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="This file is longer than 25 minutes.")
    except NoAudioStreamError:
        shutil.rmtree(job_temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="No audio found in this file.")
    except InvalidInputFormatError:
        shutil.rmtree(job_temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Unsupported file format.")
    except Exception as e:
        shutil.rmtree(job_temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Failed to inspect media file: {e}")

    # Create and register in-memory job
    job = Job(
        id=job_id,
        original_filename=original_filename,
        input_path=temp_input_path,
        temp_dir=job_temp_dir,
        removals=list(removals),
        is_video=media_info.is_video,
        duration=media_info.duration,
        created_at=time.time(),
    )
    job_manager.register_job(job)
    await job_manager.enqueue_job(job_id)

    return {"job_id": job_id}


@app.get("/jobs/{job_id}/events")
async def job_events(job_id: str):
    """
    Server-Sent Events (SSE) progress stream.
    Emits {stage, percent} and final "done" or "error" event.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def sse_stream():
        # Terminal states: emit and close immediately
        if job.status == "done":
            yield f"data: {json.dumps({'stage': 'done', 'percent': 100})}\n\n"
            return
        if job.status == "error":
            yield f"data: {json.dumps({'stage': 'error', 'error': job.error_message or 'Processing failed.'})}\n\n"
            return

        listener = asyncio.Queue()
        job.add_listener(listener)
        try:
            # Emit current state
            initial_event = {"stage": job.stage, "percent": job.percent}
            if job.error_message:
                initial_event["error"] = job.error_message
            yield f"data: {json.dumps(initial_event)}\n\n"

            while True:
                event = await listener.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("stage") in ("done", "error"):
                    break
        finally:
            job.remove_listener(listener)

    return StreamingResponse(
        sse_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/jobs/{job_id}/download")
def download_job_result(job_id: str):
    """
    Streams the result file with clean filename (originalname-clean.ext).
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job.status == "error":
        raise HTTPException(status_code=400, detail=job.error_message or "Job failed.")

    if job.status != "done" or job.output_path is None or not job.output_path.exists():
        raise HTTPException(status_code=400, detail="Job is not completed yet.")

    # Record download timestamp for 10-minute auto-deletion rule
    job.downloaded_at = time.time()

    orig_stem = Path(job.original_filename).stem
    out_ext = job.output_path.suffix
    download_filename = f"{orig_stem}-clean{out_ext}"

    return FileResponse(
        path=str(job.output_path),
        filename=download_filename,
        media_type="application/octet-stream",
    )


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    """
    Deletes everything for the specified job immediately.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    job_manager.delete_job(job_id)
    return {"status": "deleted", "job_id": job_id}
