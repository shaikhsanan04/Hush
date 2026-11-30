"""In-memory job management, background worker queue, and cleanup tasks."""

import asyncio
from dataclasses import dataclass, field
import logging
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Set

from processor.config import MAX_DURATION_SECONDS
from processor.exceptions import (
    DurationExceededError,
    NoAudioLeft,
    NoAudioStreamError,
    ProcessorError,
)
from processor.pipeline import process_media
from server_config import (
    BASE_TEMP_DIR,
    CLEANUP_AFTER_CREATION_SECONDS,
    CLEANUP_AFTER_DOWNLOAD_SECONDS,
    CLEANUP_CHECK_INTERVAL_SECONDS,
)

logger = logging.getLogger(__name__)


@dataclass
class Job:
    """In-memory representation of an audio cleaning job."""
    id: str
    original_filename: str
    input_path: Path
    temp_dir: Path
    removals: List[str]
    is_video: bool = False
    duration: float = 0.0
    output_path: Optional[Path] = None
    status: str = "queued"          # "queued", "processing", "done", "error"
    stage: str = "queued"           # "queued", "preparing", "removing_music", "finishing", "done", "error"
    percent: int = 0
    created_at: float = field(default_factory=time.time)
    downloaded_at: Optional[float] = None
    error_message: Optional[str] = None
    cancelled: bool = False
    listeners: Set[asyncio.Queue] = field(default_factory=set)

    def add_listener(self, queue: asyncio.Queue) -> None:
        self.listeners.add(queue)

    def remove_listener(self, queue: asyncio.Queue) -> None:
        self.listeners.discard(queue)

    async def emit_event(self, stage: str, percent: int, error: Optional[str] = None) -> None:
        """Broadcasts event payload to all active SSE listener queues."""
        self.stage = stage
        self.percent = percent
        if error:
            self.error_message = error

        payload = {"stage": stage, "percent": percent}
        if error is not None:
            payload["error"] = error

        for listener in list(self.listeners):
            try:
                await listener.put(payload)
            except Exception as e:
                logger.warning(f"Failed to deliver event to listener for job {self.id}: {e}")


class JobManager:
    """Manages ephemeral in-memory jobs, single worker queue, and auto-cleanup."""

    def __init__(self, base_temp_dir: Path = BASE_TEMP_DIR):
        self.base_temp_dir = base_temp_dir
        self.jobs: Dict[str, Job] = {}
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.worker_task: Optional[asyncio.Task] = None
        self.cleanup_task: Optional[asyncio.Task] = None
        self._running: bool = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def wipe_temp_directory(self) -> None:
        """Wipes the base temporary directory on startup."""
        if self.base_temp_dir.exists():
            shutil.rmtree(self.base_temp_dir, ignore_errors=True)
        self.base_temp_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Temporary directory wiped: {self.base_temp_dir}")

    def create_job_temp_dir(self, job_id: str) -> Path:
        """Creates a dedicated temp directory for a specific job."""
        job_dir = self.base_temp_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def register_job(self, job: Job) -> None:
        """Registers a job in memory."""
        self.jobs[job.id] = job

    def get_job(self, job_id: str) -> Optional[Job]:
        """Retrieves a job by ID from memory."""
        return self.jobs.get(job_id)

    async def enqueue_job(self, job_id: str) -> None:
        """Enqueues a job for background processing."""
        await self.queue.put(job_id)

    def delete_job(self, job_id: str) -> bool:
        """Deletes everything for a job (disk files and in-memory record)."""
        job = self.jobs.pop(job_id, None)
        if job:
            job.cancelled = True
            shutil.rmtree(job.temp_dir, ignore_errors=True)
            logger.info(f"Job {job_id} completely deleted.")
            return True
        return False

    async def start(self) -> None:
        """Starts the single worker task and periodic cleanup task."""
        self._running = True
        self._loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.worker_task = asyncio.create_task(self._worker_loop(), name="job_worker")
        self.cleanup_task = asyncio.create_task(self._cleanup_loop(), name="job_cleanup")
        logger.info("Background job worker and cleanup tasks started.")

    async def stop(self) -> None:
        """Stops the worker and cleanup tasks."""
        self._running = False
        if self.worker_task:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            self.worker_task = None
        if self.cleanup_task:
            self.cleanup_task.cancel()
            try:
                await self.cleanup_task
            except asyncio.CancelledError:
                pass
            self.cleanup_task = None

    async def _worker_loop(self) -> None:
        """Processes jobs from the queue one at a time."""
        while self._running:
            try:
                job_id = await self.queue.get()
            except asyncio.CancelledError:
                break

            try:
                job = self.get_job(job_id)
                if not job or job.cancelled:
                    continue

                await self._process_single_job(job)
            except Exception as e:
                logger.error(f"Unexpected worker error on job {job_id}: {e}", exc_info=True)
            finally:
                self.queue.task_done()

    async def _process_single_job(self, job: Job) -> None:
        """Runs the processor pipeline for a single job."""
        job.status = "processing"
        await job.emit_event("preparing", 0)

        loop = asyncio.get_running_loop()

        def progress_callback(stage: str, percent: int) -> None:
            if not job.cancelled and self._running:
                loop.call_soon_threadsafe(
                    lambda: asyncio.create_task(job.emit_event(stage, percent))
                )

        target_ext = ".mp4" if job.is_video else job.input_path.suffix
        cleaned_output = job.temp_dir / f"output_clean{target_ext}"

        def run_sync() -> Path:
            return process_media(
                input_path=job.input_path,
                remove_options=job.removals,
                output_path=cleaned_output,
                temp_dir=job.temp_dir,
                progress_callback=progress_callback,
            )

        async def ticker():
            """Continuously advances percent smoothly so progress bar never stays frozen."""
            while not job.cancelled and self._running and job.status == "processing":
                await asyncio.sleep(2.0)
                if job.cancelled or job.status != "processing":
                    break
                if job.stage == "removing_music" and job.percent < 72:
                    await job.emit_event("removing_music", job.percent + 1)
                elif job.stage == "finishing" and job.percent < 96:
                    await job.emit_event("finishing", job.percent + 1)

        ticker_task = asyncio.create_task(ticker())

        try:
            out_file = await asyncio.to_thread(run_sync)
            ticker_task.cancel()
            # Remove raw upload as soon as processing finishes
            job.input_path.unlink(missing_ok=True)
            job.output_path = out_file
            job.status = "done"
            await job.emit_event("done", 100)
            logger.info(f"Job {job.id} completed successfully.")
        except NoAudioLeft:
            ticker_task.cancel()
            shutil.rmtree(job.temp_dir, ignore_errors=True)
            msg = "Nothing was left after removing the music."
            job.status = "error"
            await job.emit_event("error", 0, error=msg)
            logger.warning(f"Job {job.id} failed: {msg}")
        except DurationExceededError:
            ticker_task.cancel()
            shutil.rmtree(job.temp_dir, ignore_errors=True)
            msg = "This file is longer than 25 minutes."
            job.status = "error"
            await job.emit_event("error", 0, error=msg)
            logger.warning(f"Job {job.id} failed: {msg}")
        except NoAudioStreamError:
            ticker_task.cancel()
            shutil.rmtree(job.temp_dir, ignore_errors=True)
            msg = "No audio found in this file."
            job.status = "error"
            await job.emit_event("error", 0, error=msg)
            logger.warning(f"Job {job.id} failed: {msg}")
        except ProcessorError as e:
            ticker_task.cancel()
            shutil.rmtree(job.temp_dir, ignore_errors=True)
            msg = str(e)
            job.status = "error"
            await job.emit_event("error", 0, error=msg)
            logger.warning(f"Job {job.id} failed: {msg}")
        except Exception as e:
            ticker_task.cancel()
            shutil.rmtree(job.temp_dir, ignore_errors=True)
            msg = "Processing failed."
            job.status = "error"
            await job.emit_event("error", 0, error=msg)
            logger.error(f"Job {job.id} failed with error: {e}")

    async def _cleanup_loop(self) -> None:
        """Periodically auto-deletes expired jobs."""
        while self._running:
            try:
                await asyncio.sleep(CLEANUP_CHECK_INTERVAL_SECONDS)
                now = time.time()
                to_delete: List[str] = []

                for job_id, job in list(self.jobs.items()):
                    # Rule 1: 10 minutes after download completes
                    if job.downloaded_at is not None and (now - job.downloaded_at) >= CLEANUP_AFTER_DOWNLOAD_SECONDS:
                        to_delete.append(job_id)
                        continue

                    # Rule 2: 30 minutes after creation no matter what
                    if (now - job.created_at) >= CLEANUP_AFTER_CREATION_SECONDS:
                        to_delete.append(job_id)
                        continue

                for job_id in to_delete:
                    logger.info(f"Auto-deleting expired job {job_id}")
                    self.delete_job(job_id)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in cleanup loop: {e}", exc_info=True)


# Global singleton instance
job_manager = JobManager()
