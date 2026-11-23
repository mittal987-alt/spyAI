"""
SQLAlchemy 2.x Engine and Session Management with Connection Pooling.
Supports both enterprise PostgreSQL and lightweight SQLite environments.
"""
from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool, StaticPool

from app.core.config import get_settings

logger = logging.getLogger("modelautopsy.database")

_engine = None
_session_factory = None


def get_engine():
    global _engine
    if _engine is not None:
        return _engine

    settings = get_settings()
    url = settings.DATABASE_URL

    if url.startswith("sqlite"):
        is_memory = ":memory:" in url
        connect_args = {"check_same_thread": False}
        poolclass = StaticPool if is_memory else None

        _engine = create_engine(
            url,
            connect_args=connect_args,
            poolclass=poolclass,
            echo=settings.DB_ECHO,
        )

        # Enforce foreign key constraints in SQLite
        @event.listens_for(_engine, "connect")
        def set_sqlite_pragma(dbapi_connection, _):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    else:
        # PostgreSQL with enterprise connection pooling
        _engine = create_engine(
            url,
            poolclass=QueuePool,
            pool_size=settings.DB_POOL_SIZE,
            max_overflow=settings.DB_MAX_OVERFLOW,
            pool_timeout=settings.DB_POOL_TIMEOUT,
            pool_pre_ping=True,  # Test connections for liveness
            echo=settings.DB_ECHO,
        )

    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        engine = get_engine()
        _session_factory = sessionmaker(
            bind=engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """FastAPI Dependency for database session lifecycle."""
    session_factory = get_session_factory()
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def transaction() -> Generator[Session, None, None]:
    """Context manager for atomic unit of work."""
    session_factory = get_session_factory()
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine_for_testing(test_url: str = "sqlite:///:memory:") -> None:
    """Reset engine and session factory for isolated test runs."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = create_engine(
        test_url,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _session_factory = sessionmaker(
        bind=_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
