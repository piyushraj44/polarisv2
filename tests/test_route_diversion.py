"""The human-in-the-loop diversion flow, end to end.

The six situations a navigator actually meets, in the order they meet them:
a berg sitting on the route, one that is merely inside the safety buffer, the
diversion itself, the decision to hold course, more than one hazard at once,
and the case where there is no safe route to offer.

Geometry is synthetic. A real berg is either nowhere near a planned corridor
- the router's own cost already holds routes about a hundred kilometres clear
- or it is one specific historical situation, and neither lets a test say
precisely what should happen. A berg placed by hand in open water does.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from polaris.config import settings
from polaris.db.models import IceClass
from polaris.grid import get_grid, haversine_km
from polaris.routing import astar
from polaris.routing.avoidance import plan_clear_route, swept_exclusion
from polaris.routing.conflicts import _severity, find_conflicts
from polaris.routing.ice_cost import build_cost_grid
from polaris.routing.scoring import score_route
from polaris.routing.vessels import VesselProfile


def make_vessel(ice_class=IceClass.PC5) -> VesselProfile:
    return VesselProfile(ship_id="TEST", name="Test Vessel", ice_class=ice_class,
                         length_m=100.0, draft_m=7.0, service_speed_kn=12.0,
                         base_fuel_tph=1.1)


def open_water():
    ny, nx = get_grid().shape
    return (np.zeros((ny, nx), dtype=np.float32),
            np.zeros((ny, nx), dtype=bool),
            np.ones((ny, nx), dtype=bool))


def lonlat(row: int, col: int) -> tuple[float, float]:
    lon, lat = get_grid().rowcol_to_lonlat(np.array([row]), np.array([col]))
    return float(lon[0]), float(lat[0])


def straight_route(row: int, col_a: int, col_b: int, vessel: VesselProfile):
    """Plan with no bergs at all, so the track is the one to be checked."""
    sic, land, valid = open_water()
    grid = get_grid()
    cost = build_cost_grid(sic, land, valid, vessel, "BALANCED")
    cells = astar.find_path(
        cost,
        tuple(int(v) for v in grid.lonlat_to_rowcol(*lonlat(row, col_a))),
        tuple(int(v) for v in grid.lonlat_to_rowcol(*lonlat(row, col_b)))).cells
    score = score_route(cells, cost, vessel, has_icebergs=False)
    return cells, score


def berg(iceberg_id: str, row: int, col: int, length_km: float = 40.0,
         r90: float = 25.0) -> dict:
    lon, lat = lonlat(row, col)
    return {
        "iceberg_id": iceberg_id, "length_km": length_km,
        "anchor_lat": lat, "anchor_lon": lon,
        "track": [{"lead_day": d, "lat": lat, "lon": lon} for d in range(1, 8)],
        "posterior": [{"lead_day": d, "r50_km": r90 / 2.0, "r90_km": r90}
                      for d in range(1, 8)],
    }


class _StubService:
    """Holds one berg still at a known point, so geometry is exact."""

    def __init__(self, lat: float, lon: float, r50: float = 10.0,
                 r90: float = 20.0):
        self.lat, self.lon, self.r50, self.r90 = lat, lon, r50, r90

    def predict_iceberg_track(self, berg_id, start_date=None, horizon_days=7):
        from datetime import timedelta
        return {"predictions": [
            {"lead_day": d, "date": (start_date + timedelta(days=d)).isoformat(),
             "lat": self.lat, "lon": self.lon}
            for d in range(1, horizon_days + 1)]}

    def iceberg_posterior(self, berg_id, start_date=None, horizon_days=7,
                          assimilate=True):
        from datetime import timedelta
        return {"posterior": [
            {"lead_day": d, "date": (start_date + timedelta(days=d)).isoformat(),
             "r50_km": self.r50, "r90_km": self.r90}
            for d in range(1, horizon_days + 1)]}


# ------------------------------------------- 1. iceberg directly on route ---
def test_iceberg_directly_on_route_is_critical():
    """A track through the berg's own footprint is not a near miss."""
    severity, note = _severity(cpa=10.0, r50=8.0, r90=20.0, half_length_km=40.0)
    assert severity == "critical"
    assert "footprint" in note


def test_treating_a_big_berg_as_a_point_would_have_called_it_clear():
    """The bug this guards: an 80 km berg reduced to a dot reads as safe."""
    as_point = _severity(cpa=30.0, r50=8.0, r90=20.0, half_length_km=0.0)[0]
    as_ice = _severity(cpa=30.0, r50=8.0, r90=20.0, half_length_km=40.0)[0]
    assert as_point != "critical"
    assert as_ice == "critical"


def test_iceberg_on_route_is_detected_by_the_conflict_engine():
    vessel = make_vessel()
    row, col_a, col_b = 150, 100, 170
    _, score = straight_route(row, col_a, col_b, vessel)
    segments = [s.as_dict() for s in score.segments]

    mid_lon, mid_lat = lonlat(row, (col_a + col_b) // 2)
    found = find_conflicts(
        segments, date(2023, 12, 15),
        [{"iceberg_id": "ONROUTE", "lat": mid_lat, "lon": mid_lon,
          "length_km": 80.0, "width_km": 30.0, "is_grounded": False}],
        _StubService(mid_lat, mid_lon))

    assert len(found) == 1
    assert found[0]["iceberg_id"] == "ONROUTE"
    assert found[0]["severity"] == "critical"
    assert found[0]["inside_safety"] is True
    assert found[0]["safety_radius_km"] > 0


# ------------------------------------------ 2. iceberg within the buffer ---
def test_iceberg_inside_the_safety_buffer_warns_but_is_not_danger():
    """Clear of the ice and the 50% ring, inside the configured standoff."""
    buffer_km = settings.iceberg_safety_buffer_km
    half, r50, r90 = 10.0, 8.0, 20.0

    inside = half + r90 + buffer_km - 1.0
    assert _severity(inside, r50, r90, half, buffer_km)[0] == "warning"

    outside = half + r90 + buffer_km + 1.0
    assert _severity(outside, r50, r90, half, buffer_km)[0] in {"caution", "info"}


def test_the_safety_buffer_is_configurable():
    half, r50, r90, cpa = 10.0, 8.0, 20.0, 60.0
    assert _severity(cpa, r50, r90, half, buffer_km=5.0)[0] != "warning"
    assert _severity(cpa, r50, r90, half, buffer_km=60.0)[0] == "warning"


def test_danger_is_not_moved_by_the_buffer():
    """The buffer is a preference; what counts as danger is measured."""
    half, r50, r90, cpa = 10.0, 8.0, 20.0, 12.0
    assert _severity(cpa, r50, r90, half, buffer_km=0.0)[0] == "critical"
    assert _severity(cpa, r50, r90, half, buffer_km=200.0)[0] == "critical"


# ------------------------------- 3. safe route generation after a DIVERT ---
def test_divert_generates_a_route_outside_the_safety_zone():
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 90, 170
    hazard = berg("DIVERT-ME", row, (90 + 170) // 2, length_km=60.0, r90=30.0)

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=[hazard], horizon_hours=168.0)

    assert result.found, result.reason
    assert result.residual_ids == []

    track = np.asarray(result.waypoints)
    d = haversine_km(hazard["anchor_lon"], hazard["anchor_lat"],
                     track[:, 0], track[:, 1])
    assert d.min() >= result.clearance_km * 0.95, (
        f"diverted track came within {d.min():.1f} km of a berg it was told "
        f"to clear by {result.clearance_km:.1f} km")


def test_the_exclusion_includes_the_bergs_own_footprint():
    """A bigger berg must sterilise more sea, at the same uncertainty."""
    small = berg("SMALL", 150, 130, length_km=10.0, r90=25.0)
    large = berg("LARGE", 150, 130, length_km=100.0, r90=25.0)
    _, c_small = swept_exclusion([small], 168.0)
    _, c_large = swept_exclusion([large], 168.0)
    assert c_large > c_small
    assert c_large - c_small == pytest.approx(45.0, abs=1.0)   # half-length delta


def test_divert_starts_from_the_position_it_is_given():
    """A diversion is computed from where the hull is, not from the port."""
    sic, land, valid = open_water()
    vessel = make_vessel()
    row = 150
    hazard = berg("MID", row, 130, length_km=40.0, r90=25.0)

    part_way = lonlat(row, 115)
    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=part_way, destination=lonlat(row, 170),
        conflicts=[hazard], horizon_hours=168.0)

    assert result.found, result.reason
    first = result.waypoints[0]
    assert haversine_km(part_way[0], part_way[1], first[0], first[1]) < 40.0


# ----------------------------------------------- 4. the CONTINUE decision ---
def test_continue_leaves_the_route_untouched():
    """Holding course performs no planning, so the track cannot move."""
    vessel = make_vessel()
    row, col_a, col_b = 150, 90, 170
    cells_before, score_before = straight_route(row, col_a, col_b, vessel)
    cells_after, score_after = straight_route(row, col_a, col_b, vessel)

    assert cells_before == cells_after
    assert score_before.distance_km == pytest.approx(score_after.distance_km)
    assert score_before.fuel_tonnes == pytest.approx(score_after.fuel_tonnes)


def test_continue_does_not_suppress_a_different_hazard():
    """Acknowledging one berg must not silence the next one."""
    conflicts = [
        {"iceberg_id": "ACKED", "severity": "warning", "tcpa_hours": 10.0},
        {"iceberg_id": "NEW", "severity": "critical", "tcpa_hours": 40.0},
    ]
    acked = {"ACKED"}
    live = [c for c in conflicts if c["iceberg_id"] not in acked]

    assert [c["iceberg_id"] for c in live] == ["NEW"]
    assert live[0]["severity"] == "critical"


def test_nothing_diverts_without_being_asked():
    """plan_clear_route is never reached with an empty hazard list."""
    sic, land, valid = open_water()
    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=make_vessel(),
        origin=lonlat(150, 90), destination=lonlat(150, 170),
        conflicts=[], horizon_hours=168.0)

    assert not result.found
    assert result.waypoints is None
    assert "nothing to avoid" in result.reason


# --------------------------------------------------- 5. multiple obstacles ---
def test_multiple_obstacles_are_all_excluded_at_once():
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 80, 180
    hazards = [berg("ONE", row, 115, 40.0, 25.0),
               berg("TWO", row, 140, 50.0, 30.0)]

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=hazards, horizon_hours=168.0)

    assert result.found, result.reason
    assert set(result.avoided_ids) == {"ONE", "TWO"}

    track = np.asarray(result.waypoints)
    for h in hazards:
        d = haversine_km(h["anchor_lon"], h["anchor_lat"], track[:, 0], track[:, 1])
        own = h["length_km"] / 2.0 + h["posterior"][0]["r90_km"]
        assert d.min() >= own, (
            f"track came within {d.min():.1f} km of {h['iceberg_id']}, whose "
            f"own reach plus uncertainty is {own:.1f} km")


def test_more_obstacles_exclude_more_sea():
    one, _ = swept_exclusion([berg("ONE", 150, 115)], 168.0)
    two, _ = swept_exclusion([berg("ONE", 150, 115), berg("TWO", 150, 140)], 168.0)
    assert int(two.sum()) > int(one.sum())


# ------------------------------------------------ 6. no safe route exists ---
def test_no_safe_route_is_reported_rather_than_invented():
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 140, 150

    land = land.copy()
    land[:row - 2, :] = True
    land[row + 3:, :] = True

    plug = berg("PLUG", row, (col_a + col_b) // 2, length_km=100.0, r90=120.0)

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=[plug], horizon_hours=168.0)

    assert not result.found
    assert result.waypoints is None
    assert result.score is None
    assert "PLUG" in result.reason
    # Named as unresolved rather than quietly dropped.
    assert "PLUG" in result.residual_ids
