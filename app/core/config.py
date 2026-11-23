"""
Centralized Enterprise Configuration via Pydantic Settings.
Supports development, testing, and production environments with strict validation.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment
    MODELAUTOPSY_ENV: Literal["development", "testing", "production"] = "development"
    PROJECT_NAME: str = "ModelAutopsy AI"
    VERSION: str = "2.0.0"

    # Directories
    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
    REPORTS_DIR: Path = PROJECT_ROOT / "reports"

    # Database
    # Defaults to unified SQLite locally; switches cleanly to PostgreSQL in production via env var
    DATABASE_URL: str = Field(
        default=f"sqlite:///{ (PROJECT_ROOT / 'modelautopsy.db').as_posix() }",
        description="SQLAlchemy database connection URL (PostgreSQL or SQLite)",
    )
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_POOL_TIMEOUT: int = 30
    DB_ECHO: bool = False

    # Redis & Background Tasks
    REDIS_URL: str = Field(default="redis://localhost:6379/0")
    CELERY_BROKER_URL: str = Field(default="redis://localhost:6379/0")
    CELERY_RESULT_BACKEND: str = Field(default="redis://localhost:6379/0")
    ASYNC_PROCESSING_ENABLED: bool = Field(default=False)

    # Security
    MODELAUTOPSY_API_KEY: str | None = Field(default=None)
    CORS_ALLOWED_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    ALLOWED_HOSTS: list[str] = ["localhost", "127.0.0.1", "testserver"]
    WEBHOOK_ALLOW_LOCAL: bool = False

    # Limits & Constraints
    MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
    MAX_DATASET_ROWS: int = 50000
    MAX_DATASET_COLUMNS: int = 200
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW_SECONDS: int = 60

    # Webhook Settings
    WEBHOOK_TIMEOUT_SECONDS: int = 10
    WEBHOOK_MAX_RETRIES: int = 3
    WEBHOOK_MAX_PAYLOAD_BYTES: int = 1024 * 1024  # 1 MB

    # LLM Settings
    LLM_MODEL_NAME: str = "gpt-4o-mini"
    OPENAI_API_KEY: str | None = None
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_TIMEOUT: float = 30.0

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: Literal["text", "json"] = "text"

    @field_validator("CORS_ALLOWED_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: str | list[str]) -> list[str]:
        if isinstance(v, str):
            return [i.strip() for i in v.split(",") if i.strip()]
        return v

    @field_validator("ALLOWED_HOSTS", mode="before")
    @classmethod
    def assemble_allowed_hosts(cls, v: str | list[str]) -> list[str]:
        if isinstance(v, str):
            return [i.strip() for i in v.split(",") if i.strip()]
        return v

    @property
    def is_production(self) -> bool:
        return self.MODELAUTOPSY_ENV == "production"

    @property
    def is_testing(self) -> bool:
        return self.MODELAUTOPSY_ENV == "testing"

    def validate_security(self) -> list[str]:
        warnings: list[str] = []
        if self.is_production:
            if "*" in self.CORS_ALLOWED_ORIGINS:
                raise ValueError("Wildcard '*' CORS origin is strictly prohibited in production.")
            if "*" in self.ALLOWED_HOSTS:
                warnings.append("ALLOWED_HOSTS contains wildcard '*'. Restrict to explicit hostnames.")
            if self.WEBHOOK_ALLOW_LOCAL:
                warnings.append("WEBHOOK_ALLOW_LOCAL is enabled in production (SSRF vulnerability).")
            if not self.MODELAUTOPSY_API_KEY:
                warnings.append("MODELAUTOPSY_API_KEY is not set. Sensitive endpoints remain unauthenticated.")
        return warnings


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return settings
