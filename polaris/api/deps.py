"""Shared FastAPI dependencies: auth, pagination, and common lookups."""

from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Annotated

from fastapi import Depends, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from polaris.api.schemas import Meta
from polaris.api.security import AuthError, decode_access_token
from polaris.db.base import get_db
from polaris.db.models import DataSource, PredictionLog, User, UserRole, Vessel
from polaris.logging_conf import get_logger
from polaris.routing.vessels import VesselProfile
from polaris.services.inference import InferenceService, get_inference_service

log = get_logger(__name__)

# auto_error=False so unauthenticated access to public endpoints is possible;
# the protected endpoints raise 401 themselves with a useful message.
bearer_scheme = HTTPBearer(auto_error=False, description="JWT from POST /auth/login")

DbSession = Annotated[Session, Depends(get_db)]


def get_service() -> InferenceService:
    return get_inference_service()


Inference = Annotated[InferenceService, Depends(get_service)]


def get_current_user(
    db: DbSession,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> User:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "NOT_AUTHENTICATED",
                    "message": "Send an Authorization: Bearer <token> header. "
                               "Get a token from POST /api/v1/auth/login."},
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_access_token(credentials.credentials)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "INVALID_TOKEN", "message": str(exc)},
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = db.scalar(select(User).where(User.email == payload["sub"]))
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "USER_INACTIVE",
                    "message": "This account no longer exists or has been disabled."},
        )
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_admin(user: CurrentUser) -> User:
    if user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "FORBIDDEN",
                    "message": "This endpoint requires the admin role."},
        )
    return user


AdminUser = Annotated[User, Depends(require_admin)]


def optional_user(
    db: DbSession,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> User | None:
    """Identify the caller if a token is present, but never require one."""
    if credentials is None:
        return None
    try:
        payload = decode_access_token(credentials.credentials)
    except AuthError:
        return None
    return db.scalar(select(User).where(User.email == payload["sub"]))


OptionalUser = Annotated[User | None, Depends(optional_user)]


# ----------------------------------------------------------------- helpers ---
def build_meta(
    data_source: DataSource | str,
    model_version: str | None = None,
    notes: str | None = None,
) -> Meta:
    value = data_source.value if isinstance(data_source, DataSource) else str(data_source)
    return Meta(
        data_source=value,
        synthetic=(value == "synthetic"),
        model_version=model_version,
        generated_at=datetime.now(timezone.utc),
        notes=notes,
    )


def require_date_in_store(service: InferenceService, when: date | None) -> None:
    """Refuse a departure the data cannot describe, instead of faking one.

    `parse_date_or_latest` and `forecast()` snap any date to the nearest day
    in the store, which is right for a map and wrong for a passage. The store
    covers 2021-2023. A September 2026 departure used to be planned on
    31 December 2023 ice - the wrong year and the wrong season, summer pack
    for a winter sailing - while the console computed its ETA from the date
    the navigator typed. Nothing on the screen said the ice was not the ice
    they asked for. A route answer is only worth anything if it is about the
    day in question, so a date outside the window is a 422 that names the
    window.
    """
    if when is None:
        return
    first, last = service.store.dates[0], service.store.dates[-1]
    if not (first <= when <= last):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "DATE_OUTSIDE_DATA",
                    "message": (f"No sea-ice data exists for {when.isoformat()}. "
                                f"The analysis covers {first.isoformat()} to "
                                f"{last.isoformat()}; planning on another day's "
                                f"ice would put the wrong season under the route."),
                    "detail": {"requested": when.isoformat(),
                               "available_from": first.isoformat(),
                               "available_to": last.isoformat()}})


def require_distinct_cells(a, b, labels: tuple[str, str] = ("origin", "destination")) -> None:
    """Refuse a passage whose two ends fall in the same 25 km grid cell.

    This used to reach the scorer with a one-cell path and come back as an
    HTTP 500. It is a request error, and the navigator should be told so in
    words rather than handed a stack trace.
    """
    from polaris.grid import get_grid
    grid = get_grid()
    ra = tuple(int(v) for v in grid.lonlat_to_rowcol(a.lon, a.lat))
    rb = tuple(int(v) for v in grid.lonlat_to_rowcol(b.lon, b.lat))
    if ra == rb:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "SAME_CELL",
                    "message": (f"The {labels[0]} and {labels[1]} fall in the same "
                                f"25 km grid cell, so there is no passage to plan."),
                    "detail": {"cell": list(ra)}})


def resolve_vessel(db: Session, ship_id: str) -> tuple[Vessel, VesselProfile]:
    vessel = db.scalar(select(Vessel).where(Vessel.ship_id == ship_id))
    if vessel is None:
        available = db.scalars(select(Vessel.ship_id)).all()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "VESSEL_NOT_FOUND",
                    "message": f"No vessel with ship_id {ship_id!r}.",
                    "detail": {"available": list(available)}},
        )
    return vessel, VesselProfile.from_orm(vessel)


def parse_date_or_latest(service: InferenceService, when: date | None) -> tuple[date, int]:
    """Snap a requested date to the nearest day present in the store."""
    store = service.store
    if when is None:
        return store.dates[-1], len(store) - 1
    index = store.nearest_index(when)
    return store.dates[index], index


class Timer:
    """Wall-clock timer for the `computation_ms` field."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.ms = (time.perf_counter() - self._start) * 1000.0

    @property
    def elapsed_ms(self) -> float:
        return getattr(self, "ms", (time.perf_counter() - self._start) * 1000.0)


def log_prediction(
    db: Session, endpoint: str, latency_ms: float,
    model_kind: str | None = None, model_version: str | None = None,
    user: User | None = None, request_summary: dict | None = None,
    data_source: str | None = None, success: bool = True, error: str | None = None,
) -> None:
    """Append to the audit trail. Never allowed to break the request."""
    try:
        db.add(PredictionLog(
            endpoint=endpoint, model_kind=model_kind, model_version=model_version,
            user_id=user.id if user else None,
            request_summary=request_summary or {}, latency_ms=latency_ms,
            data_source=data_source, success=success, error=error,
        ))
        db.commit()
    except Exception as exc:
        db.rollback()
        log.warning("Could not write the prediction log: %s", exc)


StridePar = Annotated[int, Query(ge=1, le=16,
                                 description="Grid subsampling factor for raster "
                                             "responses. 1 = native 332x316.")]
LeadDayPar = Annotated[int, Query(ge=0, le=7,
                                  description="0 = observed field, 1..7 = forecast lead day.")]
