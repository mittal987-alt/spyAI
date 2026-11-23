"""
app/api/v1/endpoints/health.py
Health and status endpoints — /api/v1/health, /api/v1/status
"""
from __future__ import annotations

import platform
import sys
import time
from typing import Any

from fastapi import APIRouter

START_TIME = time.time()

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness probe")
async def health() -> dict[str, str]:
    """Returns 200 OK when the service is alive."""
    return {"status": "ok"}


@router.get("/status", summary="Detailed service status")
async def status() -> dict[str, Any]:
    """Returns runtime metadata useful for diagnostics."""
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "python_version": sys.version,
        "platform": platform.system(),
        "service": "ModelAutopsy AI",
        "api_version": "v1",
    }
