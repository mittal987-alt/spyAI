"""
FastAPI Dependencies for ModelAutopsy AI.
Provides database sessions, authentication, and service injection.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Security, status
from sqlalchemy.orm import Session

from app.core.security import verify_api_key
from app.database.session import get_db

DbSession = Annotated[Session, Depends(get_db)]
AuthenticatedUser = Annotated[str | None, Depends(verify_api_key)]


def require_api_key_if_configured(key: AuthenticatedUser) -> str | None:
    """Dependency enforcing API key check on mutating endpoints."""
    return key
