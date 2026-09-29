"""Authentication: password hashing and JWT issue/verify.

bcrypt is used directly rather than through passlib. passlib 1.7.4 reads
`bcrypt.__about__.__version__`, which bcrypt 4.1+ removed, and the resulting
warning/breakage is a well-known trap. The direct API is three lines and has
no such problem.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import bcrypt
from jose import JWTError, jwt

from polaris.config import settings
from polaris.db.models import UserRole

# bcrypt truncates silently at 72 bytes; we reject longer input instead.
MAX_PASSWORD_BYTES = 72
MIN_PASSWORD_LENGTH = 8


class AuthError(Exception):
    """Raised for any authentication or token failure."""


def hash_password(password: str) -> str:
    raw = password.encode("utf-8")
    if len(raw) > MAX_PASSWORD_BYTES:
        raise AuthError(
            f"Password must be at most {MAX_PASSWORD_BYTES} bytes when UTF-8 encoded."
        )
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    return bcrypt.hashpw(raw, bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    try:
        raw = password.encode("utf-8")[:MAX_PASSWORD_BYTES]
        return bcrypt.checkpw(raw, hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(
    subject: str, role: UserRole, user_id: int,
    expires_minutes: int | None = None,
) -> tuple[str, int]:
    """Signed JWT plus its lifetime in seconds."""
    minutes = expires_minutes or settings.access_token_expire_minutes
    now = datetime.now(timezone.utc)
    expiry = now + timedelta(minutes=minutes)
    payload = {
        "sub": subject,
        "uid": user_id,
        "role": role.value,
        "iat": int(now.timestamp()),
        "exp": int(expiry.timestamp()),
        "iss": settings.app_name,
    }
    token = jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)
    return token, minutes * 60


def decode_access_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, settings.secret_key,
                             algorithms=[settings.jwt_algorithm],
                             issuer=settings.app_name)
    except JWTError as exc:
        raise AuthError(f"Invalid or expired token: {exc}") from exc
    if not payload.get("sub"):
        raise AuthError("Token is missing its subject claim.")
    return payload
