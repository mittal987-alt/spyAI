"""
app/auth/router.py
Phase 9 — Enterprise Auth & RBAC REST API
Endpoints: login, refresh, users CRUD, API key management, audit ledger.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app.auth.dependencies import CurrentUser, RequireAdmin, require_permission
from app.auth.jwt import create_token_pair, decode_jwt
from app.auth.models import (
    ApiKeyResponse,
    AuditChainVerificationResult,
    AuditLogRecord,
    CreateApiKeyRequest,
    CreateUserRequest,
    LoginRequest,
    RefreshTokenRequest,
    TokenResponse,
    User,
    UserRole,
)
from app.auth.store import (
    create_api_key,
    create_audit_entry,
    create_user,
    get_user_by_username,
    list_users,
    query_audit_logs,
    verify_audit_chain,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication & RBAC"])


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return getattr(request.client, "host", "unknown")


# ---------------------------------------------------------------------------
# Auth: Login & Refresh
# ---------------------------------------------------------------------------

@router.post("/login", response_model=TokenResponse, summary="Authenticate and obtain JWT tokens")
def login(payload: LoginRequest, request: Request):
    """Authenticate with username and password. Returns access + refresh JWT token pair."""
    result = get_user_by_username(payload.username)
    if not result:
        create_audit_entry(
            actor=payload.username,
            role="unknown",
            action="auth.login.failed",
            target_type="user",
            target_id=payload.username,
            details={"reason": "user_not_found"},
            client_ip=_get_client_ip(request),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    user, password_hash = result
    from app.auth.jwt import verify_password
    if not verify_password(payload.password, password_hash):
        create_audit_entry(
            actor=user.username,
            role=user.role.value,
            action="auth.login.failed",
            target_type="user",
            target_id=user.user_id,
            details={"reason": "invalid_password"},
            client_ip=_get_client_ip(request),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    tokens = create_token_pair(
        user_id=user.user_id,
        username=user.username,
        role=user.role.value,
    )
    create_audit_entry(
        actor=user.username,
        role=user.role.value,
        action="auth.login.success",
        target_type="user",
        target_id=user.user_id,
        details={"role": user.role.value},
        client_ip=_get_client_ip(request),
    )
    return TokenResponse(**tokens)


@router.post("/refresh", response_model=TokenResponse, summary="Refresh access token using a refresh token")
def refresh_token(payload: RefreshTokenRequest, request: Request):
    """Exchange a valid refresh token for a new access + refresh token pair."""
    claims = decode_jwt(payload.refresh_token)
    if claims.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provided token is not a refresh token.",
        )
    tokens = create_token_pair(
        user_id=claims["sub"],
        username=claims["username"],
        role=claims["role"],
    )
    create_audit_entry(
        actor=claims["username"],
        role=claims["role"],
        action="auth.token.refreshed",
        target_type="user",
        target_id=claims["sub"],
        client_ip=_get_client_ip(request),
    )
    return TokenResponse(**tokens)


@router.get("/me", response_model=User, summary="Return the authenticated user's profile")
def get_current_user_profile(current_user: CurrentUser):
    """Returns the caller's user profile and assigned RBAC role."""
    return current_user


@router.get("/me/permissions", summary="List the caller's RBAC permissions")
def get_my_permissions(current_user: CurrentUser):
    """Returns the full permission set for the caller's role."""
    from app.auth.models import ROLE_PERMISSIONS
    perms = sorted(ROLE_PERMISSIONS.get(current_user.role, set()))
    return {
        "role": current_user.role.value,
        "permissions": perms,
        "total": len(perms),
    }


# ---------------------------------------------------------------------------
# User Management (Admin only)
# ---------------------------------------------------------------------------

@router.get("/users", response_model=list[User], summary="List all registered users (Admin)")
def list_all_users(current_user: RequireAdmin):
    """Returns a list of all user accounts. Admin role required."""
    return list_users()


@router.post("/users", response_model=User, status_code=201, summary="Create a new user account (Admin)")
def create_new_user(payload: CreateUserRequest, current_user: RequireAdmin, request: Request):
    """Create a new user account with the given role and credentials. Admin only."""
    existing = get_user_by_username(payload.username)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{payload.username}' already exists.",
        )
    user = create_user(
        username=payload.username,
        email=payload.email,
        password=payload.password,
        role=payload.role,
        full_name=payload.full_name,
    )
    create_audit_entry(
        actor=current_user.username,
        role=current_user.role.value,
        action="admin.user.created",
        target_type="user",
        target_id=user.user_id,
        details={"username": user.username, "role": user.role.value},
        client_ip=_get_client_ip(request),
    )
    return user


# ---------------------------------------------------------------------------
# API Key Management
# ---------------------------------------------------------------------------

@router.post("/apikeys", response_model=ApiKeyResponse, status_code=201, summary="Issue a scoped API key")
def issue_api_key(payload: CreateApiKeyRequest, current_user: CurrentUser, request: Request):
    """Issues a new scoped API key. The raw key is shown ONLY once. Store it securely."""
    import datetime
    full_api_key, key_id = create_api_key(
        name=payload.name,
        role=payload.role,
        expires_in_days=payload.expires_in_days,
    )
    prefix = full_api_key.split(".")[0]
    now = datetime.datetime.now(datetime.timezone.utc)
    expires = now + datetime.timedelta(days=payload.expires_in_days)

    create_audit_entry(
        actor=current_user.username,
        role=current_user.role.value,
        action="auth.apikey.created",
        target_type="api_key",
        target_id=key_id,
        details={"name": payload.name, "role": payload.role.value, "expires_in_days": payload.expires_in_days},
        client_ip=_get_client_ip(request),
    )
    return ApiKeyResponse(
        key_id=key_id,
        name=payload.name,
        api_key=full_api_key,
        prefix=prefix,
        role=payload.role.value,
        created_at=now.isoformat(),
        expires_at=expires.isoformat(),
    )


# ---------------------------------------------------------------------------
# Audit Log Endpoints
# ---------------------------------------------------------------------------

@router.get("/audit", response_model=dict, summary="Query the cryptographic audit ledger")
def query_audit_log(
    current_user: CurrentUser,
    actor: str | None = None,
    action: str | None = None,
    target_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
):
    """Query paginated audit records with optional filters. All roles have read access."""
    records, total = query_audit_logs(
        actor=actor,
        action=action,
        target_type=target_type,
        limit=min(limit, 200),
        offset=offset,
    )
    return {
        "total": total,
        "records": [r.model_dump() for r in records],
        "offset": offset,
        "limit": limit,
    }


@router.post("/audit/verify", response_model=AuditChainVerificationResult, summary="Verify cryptographic integrity of audit ledger")
def verify_audit_integrity(current_user: CurrentUser):
    """
    Cryptographically verifies the entire SHA-256 chained audit ledger from Genesis to head.
    Returns a tamper report identifying any corrupted records.
    """
    result = verify_audit_chain()
    return result


@router.get("/roles", summary="List all RBAC roles and their permissions")
def list_roles():
    """Returns all available RBAC roles with their associated permission sets."""
    from app.auth.models import ROLE_PERMISSIONS
    return {
        "roles": {
            role.value: sorted(perms)
            for role, perms in ROLE_PERMISSIONS.items()
        }
    }
