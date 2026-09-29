"""Vessel registry and the ice-performance model behind the routing numbers."""

from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from polaris.api.deps import DbSession, resolve_vessel
from polaris.api.schemas import VesselCreate, VesselOut
from polaris.db.models import IceClass, Vessel
from polaris.routing.vessels import ICE_CLASS_LIMITS, performance_table

router = APIRouter(prefix="/ships", tags=["ships"])


@router.get("", response_model=list[VesselOut], summary="Registered vessels")
def list_ships(db: DbSession, demo_only: bool = False) -> list[VesselOut]:
    """The vessel registry: seeded reference profiles plus anything the
    operator has added.

    Seeded entries (`is_demo=True`) are modelled profiles calibrated from
    published particulars. Naming a real charter would imply an operational
    endorsement we do not have, so they are labelled as class profiles and
    the reference vessel is named in `notes`."""
    stmt = select(Vessel).order_by(Vessel.name)
    if demo_only:
        stmt = stmt.where(Vessel.is_demo.is_(True))
    out = []
    for vessel in db.scalars(stmt).all():
        item = VesselOut.model_validate(vessel)
        item.max_sic = ICE_CLASS_LIMITS[vessel.ice_class]
        out.append(item)
    return out


def _slug(name: str) -> str:
    """A stable, URL-safe ship_id derived from the vessel name."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").upper()
    return f"USER-{cleaned[:48]}" if cleaned else "USER-VESSEL"


@router.post("", response_model=VesselOut, status_code=status.HTTP_201_CREATED,
             summary="Register a vessel")
def create_ship(payload: VesselCreate, db: DbSession) -> VesselOut:
    """Add an operator's own vessel to the registry.

    The seeded fleet exists so the console is useful on first load, but the
    product is only real if a master can enter their own hull and route with
    it. Created vessels are `is_demo=False`, which is also what protects the
    seeded profiles from deletion.

    `max_sic` is taken from the ice class rather than accepted from the
    client: it is a class rating, not an operator preference, and letting it
    be set by hand would let a caller route a 1A hull through nine-tenths ice.
    """
    ship_id = (payload.ship_id or _slug(payload.name)).strip()
    if db.scalar(select(Vessel).where(Vessel.ship_id == ship_id)) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "VESSEL_EXISTS",
                    "message": f"A vessel with ship_id {ship_id!r} is already "
                               f"registered.",
                    "detail": {"ship_id": ship_id}},
        )

    ice_class = IceClass(payload.ice_class)
    vessel = Vessel(
        ship_id=ship_id, name=payload.name, flag=payload.flag,
        ice_class=ice_class, length_m=payload.length_m,
        draft_m=payload.draft_m, service_speed_kn=payload.service_speed_kn,
        base_fuel_tph=payload.base_fuel_tph,
        max_sic=ICE_CLASS_LIMITS[ice_class],
        is_demo=False, notes=payload.notes,
    )
    db.add(vessel)
    db.commit()
    db.refresh(vessel)

    item = VesselOut.model_validate(vessel)
    item.max_sic = ICE_CLASS_LIMITS[ice_class]
    return item


@router.delete("/{ship_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Remove an operator-registered vessel")
def delete_ship(ship_id: str, db: DbSession) -> None:
    """Delete a vessel the operator added.

    Seeded profiles are refused: the demonstration routes and scenarios are
    built on them, and silently removing one would break those rather than
    fail visibly here.
    """
    vessel, _ = resolve_vessel(db, ship_id)
    if vessel.is_demo:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "VESSEL_IS_SEEDED",
                    "message": "Seeded reference profiles cannot be deleted.",
                    "detail": {"ship_id": ship_id}},
        )
    db.delete(vessel)
    db.commit()


@router.get("/{ship_id}", response_model=VesselOut, summary="One vessel")
def get_ship(ship_id: str, db: DbSession) -> VesselOut:
    vessel, _ = resolve_vessel(db, ship_id)
    item = VesselOut.model_validate(vessel)
    item.max_sic = ICE_CLASS_LIMITS[vessel.ice_class]
    return item


@router.get("/{ship_id}/performance",
            summary="Speed and fuel across the concentration range")
def performance(ship_id: str, db: DbSession) -> dict:
    """The curve behind every duration and fuel figure the router returns.

    Exposed so a client can plot it and a reviewer can check it. It is a
    parametric model calibrated from published ice-class descriptions, not
    from trial data for a specific ship.
    """
    vessel, profile = resolve_vessel(db, ship_id)
    return {
        "ship_id": vessel.ship_id,
        "name": vessel.name,
        "ice_class": vessel.ice_class.value,
        "max_sic": profile.max_sic,
        "service_speed_kn": profile.service_speed_kn,
        "base_fuel_tph": profile.base_fuel_tph,
        "curve": performance_table(profile),
        "model": {
            "speed": ("speed_factor = 1 - (1 - 0.25) * (SIC/max_sic)^resilience, "
                      f"resilience={profile.resilience}"),
            "power": "power_factor = 1 + 0.85 * (SIC/max_sic)^1.4",
            "fuel": "tonnes/km = base_fuel_tph * power_factor / (speed_kmh * speed_factor)",
            "co2": ("tonnes = fuel tonnes * 3.206, the IMO factor for diesel/gas "
                    "oil (MEPC.364(79)); heavy fuel oil is banned south of 60 S "
                    "(MARPOL Annex I, regulation 43)"),
        },
        "caveat": ("Parametric estimate for decision support. Not a certified "
                   "naval-architecture calculation."),
    }
