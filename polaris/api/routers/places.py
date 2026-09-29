"""Gazetteer: the ports and stations a voyage can be planned between.

Each entry carries the navigable point the router should actually be given,
because a station's published coordinate is on land and routing to it fails.
See `polaris.data.gazetteer` for how that point is derived.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from polaris.data import gazetteer

router = APIRouter(prefix="/places", tags=["places"])


@router.get("", summary="Ports and stations, with their sea approaches")
def list_places(
    kind: str | None = Query(None, description="port or station."),
    routable_only: bool = Query(
        False, description="Drop places with no navigable approach."),
) -> dict:
    """Every place a passage can start from or end at.

    `approach` is what the router is given. `entry_kind` says what the
    distance to it means: `berth_approach` is the last few tens of kilometres
    a ship cannot sail to a station, `domain_entry` is the open-ocean passage
    from a gateway port to the edge of the 25 km analysis domain, which this
    project does not ice-route because there is no ice in it, and
    `inland_resupply` is an inland station's sea end (Maitri): the ship stops
    at the shelf edge and the rest is overland. `sea_access` stays false for
    those; no vessel sails to them.
    """
    if kind and kind not in {"port", "station"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "BAD_KIND",
                    "message": "kind must be port or station."})
    items = gazetteer.places(kind=kind, sea_access_only=routable_only)
    return {
        "count": len(items),
        "places": items,
        "note": ("Coordinates are published positions at two-decimal "
                 "precision, well inside one 25 km grid cell. They are for "
                 "planning, not navigation."),
    }
