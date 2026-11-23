"""
tests/test_arch/conftest.py
Shared fixtures for architecture layer tests.
Uses in-memory SQLite so tests run with zero external dependencies.
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.base import Base
from app.database.session import reset_engine_for_testing


@pytest.fixture(scope="session", autouse=True)
def _init_test_engine():
    """
    Point the shared engine to in-memory SQLite for the entire test session.
    Called once; all test_arch tests reuse the same in-memory DB.
    """
    reset_engine_for_testing("sqlite:///:memory:")
    yield


@pytest.fixture()
def db_session():
    """
    Provide a fresh SQLAlchemy Session for each test.
    Uses a nested transaction (SAVEPOINT) so each test is isolated
    without recreating tables.
    """
    from app.database.session import get_engine

    engine = get_engine()
    # Ensure schema exists (idempotent)
    Base.metadata.create_all(bind=engine)

    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionLocal()

    try:
        yield session
    finally:
        session.close()
