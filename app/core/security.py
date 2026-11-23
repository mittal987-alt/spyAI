"""
Security, Authentication, and Access Control Module.
"""
from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import get_settings

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    api_key_header: Annotated[str | None, Security(API_KEY_HEADER)],
) -> str | None:
    """
    Verify API key when configured in environment.
    If MODELAUTOPSY_API_KEY is not set, requests are allowed (development mode).
    Uses constant-time comparison to prevent timing attacks.
    """
    settings = get_settings()
    configured_key = settings.MODELAUTOPSY_API_KEY

    if not configured_key:
        return None

    if not api_key_header:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing required API key header 'X-API-Key'.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if not hmac.compare_digest(api_key_header, configured_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key provided.",
        )

    return api_key_header
