"""Voyage execution: monitor a chosen route through the forecast, propose
replacements from the ship's current position, and change the active route
only on the navigator's decision.

  POST /voyages                   start monitoring a chosen route
  GET  /voyages/{id}              the voyage as it stands
  POST /voyages/{id}/advance      sail forward in simulated time
  POST /voyages/{id}/decision     approve or reject the proposal on the table

Sessions live in memory for the life of the server process. See
`polaris.voyage.store`.
"""

from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, HTTPException, status

from polaris.api.deps import (
    DbSession, Inference, build_meta, require_date_in_store,
    require_distinct_cells, resolve_vessel,
)
from polaris.api.schemas import (
    VoyageAdvance, VoyageCreate, VoyageDecision, VoyageState,
)
from polaris.grid import get_grid
from polaris.logging_conf import get_logger
from polaris.voyage import store
from polaris.voyage.engine import Voyage, VoyageError
from polaris.voyage.forecast import issued_forecast

log = get_logger(__name__)
router = APIRouter(prefix="/voyages", tags=["voyages"])

NOTES = ("Voyage execution is a hindcast simulation. The hazards it finds are "
         "the existing sea-ice, drift and posterior forecasts, read at the "
         "times the vessel reaches each part of its route. Under daily_reissue "
         "the forecast is re-run each voyage day on that day's ARCHIVED "
         "observation and fixes up to that day; no observation is invented and "
         "nothing later than the simulated day is used. Past a forecast's "
         "horizon the route is reported unassessed. The active route changes "
         "only on an explicit navigator decision. Sessions are held in memory "
         "and end when the server restarts.")


def _state(voyage: Voyage, source) -> VoyageState:
    return VoyageState(**voyage.snapshot(), meta=build_meta(
        source, getattr(voyage.fc, "model_version", None), notes=NOTES))


def _load(voyage_id: str) -> Voyage:
    voyage = store.get(voyage_id)
    if voyage is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "VOYAGE_NOT_FOUND",
                    "message": (f"No voyage {voyage_id!r}. Voyages are held in memory "
                                f"and end when the server restarts.")})
    return voyage


@router.post("", response_model=VoyageState, status_code=status.HTTP_201_CREATED,
             summary="Start monitoring a voyage along a chosen route")
def create_voyage(payload: VoyageCreate, service: Inference,
                  db: DbSession) -> VoyageState:
    """Accept a chosen route as the active route and start monitoring it.

    The route is checked before it is accepted: geometry first, then every
    hard constraint at the times the hull will reach each part of it. If it
    fails, the voyage opens with the failure stated and - where one exists -
    a replacement proposed for the navigator. It is never silently swapped.
    """
    grid = get_grid()
    for label, point in (("origin", payload.origin),
                         ("destination", payload.destination)):
        if not grid.contains_lonlat(point.lon, point.lat):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error": "OUT_OF_DOMAIN",
                        "message": f"The {label} is outside the Antarctic grid."})
    require_distinct_cells(payload.origin, payload.destination)
    require_date_in_store(service, payload.departure_date)
    _, profile = resolve_vessel(db, payload.ship_id)

    forecast = issued_forecast(service, payload.departure_date)
    archive_end = service.store.dates[-1]

    def reissue(day: int):
        """The forecast re-run on the archived observation of voyage day
        `day`, or None if the archive does not reach that day."""
        issue = forecast.departure + timedelta(days=day)
        if issue > archive_end:
            return None
        return issued_forecast(service, forecast.departure, issue_date=issue)

    try:
        # No lock needed: nobody else can see this voyage until it is stored.
        voyage = Voyage(
            vessel=profile, objective=payload.objective, forecast=forecast,
            segments=payload.segments,
            origin=(payload.origin.lon, payload.origin.lat),
            destination=(payload.destination.lon, payload.destination.lat),
            voyage_id=store.new_id(),
            reissue=reissue if payload.forecast_policy == "daily_reissue" else None)
        if payload.start_hours > 0:
            voyage.advance(payload.start_hours)
        store.put(voyage)
    except VoyageError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "ROUTE_NOT_SAILABLE", "message": str(exc)}) from exc
    return _state(voyage, service.forecast(payload.departure_date).data_source)


@router.get("/{voyage_id}", response_model=VoyageState,
            summary="The voyage as it stands")
def get_voyage(voyage_id: str, service: Inference) -> VoyageState:
    voyage = _load(voyage_id)
    return _state(voyage, service.forecast(voyage.fc.departure).data_source)


@router.post("/{voyage_id}/advance", response_model=VoyageState,
             summary="Sail forward in simulated time")
def advance_voyage(voyage_id: str, payload: VoyageAdvance,
                   service: Inference) -> VoyageState:
    """Advance the voyage clock, checking the route ahead every few hours.

    Stops at any point that needs a navigator decision, and at arrival. A
    time earlier than the current clock is not an error and does nothing:
    the part of the voyage already sailed is history.
    """
    voyage = _load(voyage_id)
    with store.lock_for(voyage):
        voyage.advance(payload.to_hours)
    return _state(voyage, service.forecast(voyage.fc.departure).data_source)


@router.post("/{voyage_id}/decision", response_model=VoyageState,
             summary="Approve or reject the reroute proposal")
def decide_voyage(voyage_id: str, payload: VoyageDecision,
                  service: Inference) -> VoyageState:
    """The navigator's decision. The only thing that changes the active route."""
    voyage = _load(voyage_id)
    try:
        with store.lock_for(voyage):
            voyage.decide(payload.proposal_id, payload.approve)
    except VoyageError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "NO_SUCH_PROPOSAL", "message": str(exc)}) from exc
    return _state(voyage, service.forecast(voyage.fc.departure).data_source)
