"""
Model Registry Validation Schemas.
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class RegisterModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    stage: str = Field(default="Development")
    framework: str = Field(default="PyTorch")
    description: str = Field(default="")
    artifact_uri: str = Field(default="")
    metrics: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class PromoteStageRequest(BaseModel):
    stage: str = Field(min_length=1, max_length=32)
