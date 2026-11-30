"""Authentication dependency for checking the X-Access-Code header."""

import os
from typing import Optional
from fastapi import Header, HTTPException
from server_config import ACCESS_CODE


def verify_access_code(x_access_code: Optional[str] = Header(None, alias="X-Access-Code")) -> str:
    """
    Validates that the incoming request contains the X-Access-Code header
    matching the ACCESS_CODE environment variable.
    Raises HTTP 401 on missing or mismatched access code.
    """
    expected = os.getenv("ACCESS_CODE", ACCESS_CODE)
    if not x_access_code or x_access_code != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing access code.",
        )
    return x_access_code
