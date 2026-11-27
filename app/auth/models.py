"""
app/auth/models.py
Enterprise RBAC Roles, User Schemas, and Cryptographic Audit Models.
"""
from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class UserRole(str, Enum):
    ADMIN = "admin"
    MLOPS_ENGINEER = "mlops_engineer"
    LLM_EVALUATOR = "llm_evaluator"
    VIEWER = "viewer"


# Role permissions map for fine-grained authorization
ROLE_PERMISSIONS: dict[UserRole, set[str]] = {
    UserRole.ADMIN: {
        "admin:all",
        "models:read", "models:write", "models:deploy", "models:rollback",
        "rca:read", "rca:write",
        "experiments:read", "experiments:write", "recovery:execute",
        "rag:read", "rag:write",
        "prompts:read", "prompts:write", "prompts:rollback",
        "security:read", "security:write",
        "audit:read", "audit:verify",
        "users:manage", "apikeys:manage",
    },
    UserRole.MLOPS_ENGINEER: {
        "models:read", "models:write", "models:deploy", "models:rollback",
        "rca:read", "rca:write",
        "experiments:read", "experiments:write", "recovery:execute",
        "rag:read", "prompts:read", "security:read",
        "audit:read", "apikeys:manage",
    },
    UserRole.LLM_EVALUATOR: {
        "rag:read", "rag:write",
        "prompts:read", "prompts:write", "prompts:rollback",
        "security:read", "security:write",
        "models:read", "rca:read", "experiments:read",
        "audit:read",
    },
    UserRole.VIEWER: {
        "models:read", "rca:read", "experiments:read",
        "rag:read", "prompts:read", "security:read",
        "audit:read",
    },
}


class User(BaseModel):
    user_id: str
    username: str
    email: str
    role: UserRole
    full_name: str = ""
    is_active: bool = True
    created_at: str


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=200)
    email: str = Field(min_length=5, max_length=150)
    role: UserRole = UserRole.VIEWER
    full_name: str = Field(default="", max_length=150)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    role: str
    username: str


class RefreshTokenRequest(BaseModel):
    refresh_token: str


class CreateApiKeyRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    role: UserRole = UserRole.MLOPS_ENGINEER
    expires_in_days: int = Field(default=90, ge=1, le=365)


class ApiKeyResponse(BaseModel):
    key_id: str
    name: str
    api_key: str  # Displayed ONLY once on creation
    prefix: str
    role: str
    created_at: str
    expires_at: str


class AuditLogRecord(BaseModel):
    log_id: str
    timestamp: str
    actor: str
    role: str
    action: str
    target_type: str
    target_id: str
    details: dict[str, Any]
    client_ip: str
    prev_hash: str
    current_hash: str


class AuditChainVerificationResult(BaseModel):
    is_valid: bool
    total_records: int
    verified_at: str
    genesis_hash: str
    latest_hash: str
    tampered_indices: list[int]
    message: str
