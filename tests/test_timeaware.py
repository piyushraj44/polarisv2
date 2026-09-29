"""Routes judged against the ice at the time the ship reaches it.

A corridor planned on day-1 ice can be illegal by day 4, when the ship gets
there. These tests pin the two tools that catch that and the rule that the
planner may not return such a corridor as one of its three safe options.
"""

from __future__ import annotations

import numpy as np
import pytest

from polaris.grid import get_grid
from polaris.routing.timeaware import (
    ice_at_arrival, lead_for, projected_field, worst_field,
)


def _fields(n=8, band=None, from_lead=0, sic=0.9):
    shape = get_grid().shape
    out = {}
    for k in range(n):
        f = np.zeros(shape, dtype=np.float32)
        if band is not None and k >= from_lead:
            f[:, band[0]:band[1]] = sic
        out[k] = f
    return out


def _segment(row, col, hours=10.0, km=25.0):
    lon, lat = get_grid().rowcol_to_lonlat(np.array([row]), np.array([col]))
    return {"to_lon": float(lon[0]), "to_lat": float(lat[0]),
            "hours": hours, "distance_km": km}


def test_lead_for_maps_hours_to_forecast_days_and_stops_at_the_horizon():
    assert lead_for(0.0, 7) == 0
    assert lead_for(23.9, 7) == 0
    assert lead_for(24.0, 7) == 1
    assert lead_for(191.9, 7) == 7
    assert lead_for(192.0, 7) is None        # past the forecast: no opinion


def test_a_cell_that_closes_later_is_caught_at_the_time_the_ship_arrives():
    """Open on days 0-2, 0.9 from day 3. A hull reaching it at T+80 h meets
    0.9 - above a PC5's 0.85 - though day-1 ice was open water."""
    fields = _fields(band=(130, 131), from_lead=3)
    route = [_segment(150, 129, hours=40.0), _segment(150, 130, hours=40.0)]
    check = ice_at_arrival(route, fields, limit=0.85)
    assert len(check["violations"]) == 1
    v = check["violations"][0]
    assert v["lead_day"] == 3 and v["sic"] == pytest.approx(0.9)
    # The same cell reached on day 1 is legal.
    early = [_segment(150, 129, hours=10.0), _segment(150, 130, hours=10.0)]
    assert ice_at_arrival(early, fields, limit=0.85)["violations"] == []


def test_segments_beyond_the_forecast_are_unassessed_not_clear():
    fields = _fields(n=2)                       # lead 0 and lead 1 only
    route = [_segment(150, 129, hours=30.0), _segment(150, 130, hours=30.0, km=40)]
    check = ice_at_arrival(route, fields, limit=0.85)
    assert check["unassessed_km"] == pytest.approx(40.0)


def test_the_projected_field_holds_each_cell_at_its_arrival_lead():
    fields = _fields(band=(0, 400), from_lead=3)       # everything ices on day 3
    lon, lat = get_grid().rowcol_to_lonlat(np.array([150]), np.array([100]))
    proj = projected_field(fields, float(lon[0]), float(lat[0]), 0.0, speed_kmh=22.0)
    # Near the ship (arrives day 0) the water is open; far away (arrives on
    # day 3 or later) it carries the day-3 ice.
    assert proj[150, 100] == 0.0
    assert proj[150, 300] == pytest.approx(0.9)


def test_the_worst_field_is_the_maximum_over_the_window():
    fields = _fields(band=(10, 20), from_lead=5, sic=0.7)
    assert float(worst_field(fields, 0, 4).max()) == 0.0
    assert float(worst_field(fields, 0, 7).max()) == pytest.approx(0.7)


def test_no_corridor_the_api_returns_meets_over_limit_ice_at_arrival(client):
    """Spec: fast, balanced and safe must all be safe. Across real legs and
    hulls, every non-advisory option is legal at the times it is sailed."""
    from polaris.routing.timeaware import ice_at_arrival, lead_fields
    from polaris.services.inference import get_inference_service
    from datetime import date

    svc = get_inference_service()
    legs = [((76.0, -60.0), (76.3, -68.9)), ((143.51, -46.87), (77.37, -68.6))]
    checked = 0
    for ship in ("POLARIS-DEMO-1", "POLARIS-DEMO-3", "POLARIS-DEMO-4"):
        limit = client.get(f"/api/v1/ships/{ship}").json()["max_sic"]
        for (olon, olat), (dlon, dlat) in legs:
            for when in ("2023-09-15", "2023-12-15"):
                res = client.post("/api/v1/routes/optimize", json={
                    "origin": {"lon": olon, "lat": olat},
                    "destination": {"lon": dlon, "lat": dlat},
                    "ship_id": ship, "departure_date": when, "lead_day": 1,
                    "include_segments": True, "include_baseline": False}).json()
                if res.get("relaxation", {}).get("found"):
                    continue
                fields, _ = lead_fields(svc, date.fromisoformat(when))
                for opt in res["options"]:
                    check = ice_at_arrival(opt["segments"], fields, limit)
                    assert check["violations"] == [], (
                        f"{ship} {when} {opt['profile']} meets "
                        f"{check['violations'][0]}")
                    checked += 1
    assert checked > 0


def test_every_offered_approach_is_a_legal_request(client):
    """Port Louis's approach sat at 39.4 S: inside the grid, outside the
    request schema, so every leg from it came back 422."""
    from polaris.api.schemas import Waypoint
    places = client.get("/api/v1/places?routable_only=true").json()["places"]
    for p in places:
        a = p["approach"]
        Waypoint(lon=a["lon"], lat=a["lat"])          # raises if illegal
        assert a["lat"] <= -40.0, p["place_id"]
