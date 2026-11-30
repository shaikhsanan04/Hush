"""Configuration for FastAPI service."""

import os
from pathlib import Path
import tempfile

# Access code for API authentication
ACCESS_CODE: str = os.getenv("ACCESS_CODE", "dev-secret")

# Web app origin for CORS
WEB_ORIGIN: str = os.getenv("WEB_ORIGIN", "http://localhost:4321,http://127.0.0.1:4321")

# Base temporary directory for ephemeral job storage
BASE_TEMP_DIR: Path = Path(os.getenv("CLEANAUDIO_TEMP_DIR", tempfile.gettempdir())) / "cleanaudio_jobs"

# Auto-cleanup time limits (in seconds)
CLEANUP_AFTER_DOWNLOAD_SECONDS: float = 10 * 60.0  # 10 minutes
CLEANUP_AFTER_CREATION_SECONDS: float = 30 * 60.0  # 30 minutes
CLEANUP_CHECK_INTERVAL_SECONDS: float = 30.0        # periodic check every 30 seconds
