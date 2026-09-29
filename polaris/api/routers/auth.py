"""Registration, login, and the current-user endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from polaris.api.deps import CurrentUser, DbSession
from polaris.api.schemas import LoginRequest, TokenResponse, UserCreate, UserOut
from polaris.api.security import (
    AuthError, create_access_token, hash_password, verify_password,
)
from polaris.db.models import User, UserRole
from polaris.logging_conf import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserOut,
             status_code=status.HTTP_201_CREATED,
             summary="Create an account")
def register(payload: UserCreate, db: DbSession) -> User:
    """Self-service registration for navigator and analyst roles.

    The admin role cannot be granted here; it is seeded by
    `python -m scripts.seed_db` from BOOTSTRAP_ADMIN_* settings.
    """
    existing = db.scalar(select(User).where(User.email == payload.email.lower()))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "EMAIL_TAKEN",
                    "message": "An account with that email already exists."},
        )
    try:
        hashed = hash_password(payload.password)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "WEAK_PASSWORD", "message": str(exc)},
        ) from exc

    user = User(email=payload.email.lower(), full_name=payload.full_name,
                hashed_password=hashed, role=UserRole(payload.role))
    db.add(user)
    db.commit()
    db.refresh(user)
    log.info("Registered user %s (%s)", user.email, user.role.value)
    return user


@router.post("/login", response_model=TokenResponse, summary="Exchange credentials for a JWT")
def login(payload: LoginRequest, db: DbSession) -> TokenResponse:
    user = db.scalar(select(User).where(User.email == payload.email.lower()))
    # Same error whether the email is unknown or the password is wrong, so the
    # endpoint cannot be used to enumerate registered accounts.
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "BAD_CREDENTIALS",
                    "message": "Incorrect email or password."},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "ACCOUNT_DISABLED",
                    "message": "This account has been disabled."},
        )

    token, expires_in = create_access_token(user.email, user.role, user.id)
    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user)
    return TokenResponse(access_token=token, expires_in=expires_in,
                         user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut, summary="The authenticated user")
def me(user: CurrentUser) -> User:
    return user
