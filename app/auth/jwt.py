"""
app/auth/jwt.py
Zero-dependency, pure-Python JWT (RFC 7519) and NIST-grade PBKDF2 password hashing.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

from fastapi import HTTPException, status

JWT_SECRET: str = os.getenv("MODELAUTOPSY_JWT_SECRET", "modelautopsy-super-secret-jwt-key-change-in-prod-2026")
JWT_ALGORITHM: str = "HS256"
DEFAULT_ACCESS_TOKEN_EXPIRE_SECONDS: int = 3600  # 1 hour
DEFAULT_REFRESH_TOKEN_EXPIRE_SECONDS: int = 86400 * 7  # 7 days


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    padding = "=" * (4 - (len(s) % 4)) if len(s) % 4 != 0 else ""
    return base64.urlsafe_b64decode((s + padding).encode("ascii"))


def hash_password(password: str) -> str:
    """NIST-approved PBKDF2-HMAC-SHA256 password hashing with cryptographic salt."""
    salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${key.hex()}"


def verify_password(password: str, hashed: str) -> bool:
    """Constant-time verification of password against salt$hex PBKDF2 hash."""
    try:
        salt, key_hex = hashed.split("$", 1)
        expected_key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
        return secrets.compare_digest(expected_key.hex(), key_hex)
    except Exception:
        return False


def encode_jwt(payload: dict[str, Any], secret: str = JWT_SECRET, expires_in_seconds: int = DEFAULT_ACCESS_TOKEN_EXPIRE_SECONDS) -> str:
    """Encodes a payload into an RFC 7519 compliant HMAC-SHA256 JSON Web Token."""
    now = int(time.time())
    payload_copy = dict(payload)
    if "exp" not in payload_copy:
        payload_copy["exp"] = now + expires_in_seconds
    if "iat" not in payload_copy:
        payload_copy["iat"] = now
    if "iss" not in payload_copy:
        payload_copy["iss"] = "modelautopsy-ai"

    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    header_json = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_json = json.dumps(payload_copy, separators=(",", ":"), sort_keys=True).encode("utf-8")

    header_b64 = _b64url_encode(header_json)
    payload_b64 = _b64url_encode(payload_json)

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url_encode(signature)

    return f"{header_b64}.{payload_b64}.{sig_b64}"


def decode_jwt(token: str, secret: str = JWT_SECRET) -> dict[str, Any]:
    """Decodes, verifies signature, and checks expiration of a JSON Web Token."""
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed JWT token format.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    header_b64, payload_b64, sig_b64 = parts

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(sig_b64)

    if not secrets.compare_digest(expected_sig, actual_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid JWT signature.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload_bytes = _b64url_decode(payload_b64)
        claims = json.loads(payload_bytes.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not decode JWT payload.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    # Validate expiration
    exp = claims.get("exp")
    if exp and int(time.time()) > int(exp):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="JWT token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return claims


def create_token_pair(user_id: str, username: str, role: str) -> dict[str, Any]:
    """Generates short-lived access token and long-lived refresh token."""
    access_token = encode_jwt(
        {"sub": user_id, "username": username, "role": role, "type": "access"},
        expires_in_seconds=DEFAULT_ACCESS_TOKEN_EXPIRE_SECONDS,
    )
    refresh_token = encode_jwt(
        {"sub": user_id, "username": username, "role": role, "type": "refresh"},
        expires_in_seconds=DEFAULT_REFRESH_TOKEN_EXPIRE_SECONDS,
    )
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": DEFAULT_ACCESS_TOKEN_EXPIRE_SECONDS,
        "role": role,
        "username": username,
    }
