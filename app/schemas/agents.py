"""
Autonomous Remediation and Self-Healing Validation Schemas.
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class HardenPromptRequest(BaseModel):
    original_prompt: str = Field(min_length=1, max_length=10000)
    attack_vector: str = Field(default="prompt_injection")
    exploit_sample: str = Field(default="", max_length=5000)
    provider: str = Field(default="auto")
    model: str | None = None


class CheckRetrainingRequest(BaseModel):
    psi: float = Field(default=0.0)
    ks_p_value: float = Field(default=1.0)
    accuracy_drop_pct: float = Field(default=0.0)


class TriggerRetrainingRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=500)
    metrics: dict[str, Any] | None = None
