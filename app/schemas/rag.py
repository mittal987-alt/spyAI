"""
RAG Evaluation and Golden Dataset Schemas.
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class JudgePanelRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5000)
    answer: str = Field(min_length=1, max_length=10000)
    context: str = Field(default="", max_length=20000)
    provider: str = Field(default="auto")
    model: str | None = None


class RAGEvaluationRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5000)
    answer: str = Field(min_length=1, max_length=10000)
    retrieved_documents: list[str] = Field(default_factory=list)
    relevant_document_ids: list[str] = Field(default_factory=list)
    k: int = Field(default=5, ge=1, le=50)


class GoldenDatasetSaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=500)
    cases: list[dict[str, Any]] = Field(default_factory=list)
