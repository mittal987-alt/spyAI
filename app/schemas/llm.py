"""
LLM and Telemetry Validation Schemas.
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class LLMGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=10000)
    system_prompt: str = Field(default="", max_length=2000)
    provider: str = Field(default="auto")
    model: str | None = None
    api_key: str | None = None


class LLMTraceResponse(BaseModel):
    trace_id: str
    request_id: str
    provider: str
    model: str
    prompt: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    spans: list[dict[str, Any]]
    created_at: str
    success: bool
    error: str = ""


class LLMTraceStatsResponse(BaseModel):
    total_calls: int
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    success_rate: float
    by_provider: list[dict[str, Any]]
