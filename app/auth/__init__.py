"""app/auth/__init__.py"""
from app.auth.jwt import encode_jwt, decode_jwt, hash_password, verify_password, create_token_pair
from app.auth.models import User, UserRole, ROLE_PERMISSIONS
from app.auth.store import initialize_auth_db, create_audit_entry
from app.auth.dependencies import get_current_user, CurrentUser, RequireAdmin, RequireMLOps, require_permission

__all__ = [
    "encode_jwt", "decode_jwt", "hash_password", "verify_password", "create_token_pair",
    "User", "UserRole", "ROLE_PERMISSIONS",
    "initialize_auth_db", "create_audit_entry",
    "get_current_user", "CurrentUser", "RequireAdmin", "RequireMLOps", "require_permission",
]
