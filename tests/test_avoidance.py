"""Named-iceberg avoidance and the fuel-saving baseline.

The geometry here is synthetic on purpose. A real berg either sits nowhere
near a planned corridor - which is the usual case, because the router's own
soft berg cost already pushes routes about a hundred kilometres clear - or it
is one specific historical situation. Neither lets a test state precisely
what the exclusion should do. A berg placed by hand in open water does.
"""

from __future__ import annotations

import numpy as np
import pytest

from polaris.db.models import IceClass
from polaris.grid import get_grid, haversine_km
from polaris.routing.avoidance import (
    MIN_CLEARANCE_KM, plan_clear_route, swept_exclusion,
)
from polaris.routing.baseline import plan_baseline, saving_against
from polaris.routing.ice_cost import build_cost_grid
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


def berg_between(row: int, col_a: int, col_b: int, r90: float = 30.0) -> dict:
    """A stationary berg sitting exactly between two cells on one row."""
    lon, lat = lonlat(row, (col_a + col_b) // 2)
    return {
        "iceberg_id": "TEST-BERG",
        "anchor_lat": lat, "anchor_lon": lon,
        # Stationary: every forecast lead puts it in the same place, which
        # isolates the exclusion geometry from the drift model.
        "track": [{"lead_day": d, "lat": lat, "lon": lon} for d in range(1, 8)],
        "posterior": [{"lead_day": d, "r50_km": r90 / 2.0, "r90_km": r90}
                      for d in range(1, 8)],
    }


# ------------------------------------------------------------- exclusion ---
def test_exclusion_covers_the_berg_and_respects_the_floor():
    """A tightly observed berg is still given the minimum clearance."""
    berg = berg_between(150, 100, 160, r90=2.0)
    mask, clearance = swept_exclusion([berg], horizon_hours=168.0)

    assert clearance == pytest.approx(MIN_CLEARANCE_KM)
    assert mask.any(), "a berg in the domain must exclude at least one cell"

    grid = get_grid()
    lat, lon = grid.lat_lon
    d = haversine_km(berg["anchor_lon"], berg["anchor_lat"], lon, lat)
    # Everything inside the floor is excluded; nothing well outside it is.
    assert mask[d <= MIN_CLEARANCE_KM * 0.9].all()
    assert not mask[d > MIN_CLEARANCE_KM * 1.2].any()


def test_exclusion_widens_with_the_credible_radius():
    tight = berg_between(150, 100, 160, r90=25.0)
    loose = berg_between(150, 100, 160, r90=80.0)
    m_tight, c_tight = swept_exclusion([tight], 168.0)
    m_loose, c_loose = swept_exclusion([loose], 168.0)

    assert c_loose > c_tight
    assert int(m_loose.sum()) > int(m_tight.sum())


def test_exclusion_scale_inflates_the_envelope():
    berg = berg_between(150, 100, 160, r90=40.0)
    base, c1 = swept_exclusion([berg], 168.0, scale=1.0)
    wide, c2 = swept_exclusion([berg], 168.0, scale=2.0)
    assert c2 == pytest.approx(c1 * 2.0)
    assert int(wide.sum()) > int(base.sum())


def test_a_moving_berg_sweeps_a_longer_envelope_than_a_stationary_one():
    """Avoiding where a berg was is not avoidance. The envelope follows it."""
    row, col = 150, 130
    lon, lat = lonlat(row, col)
    still = {
        "iceberg_id": "STILL", "anchor_lat": lat, "anchor_lon": lon,
        "track": [{"lead_day": d, "lat": lat, "lon": lon} for d in range(1, 8)],
        "posterior": [{"lead_day": d, "r50_km": 15.0, "r90_km": 30.0}
                      for d in range(1, 8)],
    }
    moving = {
        "iceberg_id": "MOVING", "anchor_lat": lat, "anchor_lon": lon,
        "track": [{"lead_day": d, "lat": lat + 0.25 * d, "lon": lon}
                  for d in range(1, 8)],
        "posterior": still["posterior"],
    }
    m_still, _ = swept_exclusion([still], 168.0)
    m_move, _ = swept_exclusion([moving], 168.0)
    assert int(m_move.sum()) > int(m_still.sum())


# ------------------------------------------------------------ route plan ---
def test_planned_route_keeps_clear_of_the_named_berg():
    """The whole point: the returned track is outside the envelope."""
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 90, 170
    berg = berg_between(row, col_a, col_b, r90=40.0)

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=[berg], horizon_hours=168.0)

    assert result.found, result.reason
    assert result.residual_ids == []
    assert result.clearance_km >= MIN_CLEARANCE_KM

    # Check the geometry directly rather than trusting the planner.
    track = np.asarray(result.waypoints)          # [[lon, lat], ...]
    d = haversine_km(berg["anchor_lon"], berg["anchor_lat"],
                     track[:, 0], track[:, 1])
    assert d.min() >= result.clearance_km * 0.95, (
        f"track came within {d.min():.1f} km of a berg it was told to clear "
        f"by {result.clearance_km:.1f} km")


def test_avoidance_costs_more_than_the_unconstrained_route():
    """Diverting is not free, and the caller is entitled to the price."""
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 90, 170
    berg = berg_between(row, col_a, col_b, r90=60.0)

    from polaris.routing import astar
    grid = get_grid()
    cost = build_cost_grid(sic, land, valid, vessel, "SAFETY_FIRST")
    direct = astar.find_path(
        cost,
        tuple(int(v) for v in grid.lonlat_to_rowcol(*lonlat(row, col_a))),
        tuple(int(v) for v in grid.lonlat_to_rowcol(*lonlat(row, col_b))))

    from polaris.routing.scoring import score_route
    direct_score = score_route(direct.cells, cost, vessel, has_icebergs=False)

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=[berg], horizon_hours=168.0)

    assert result.found, result.reason
    assert result.score.distance_km >= direct_score.distance_km


def test_verifier_forces_a_wider_envelope():
    """If the check still finds the berg, the envelope widens and retries."""
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 90, 170
    berg = berg_between(row, col_a, col_b, r90=30.0)

    calls: list[int] = []

    def stubborn(segments):
        # Complain on the first attempt only, then accept.
        calls.append(1)
        return ["TEST-BERG"] if len(calls) == 1 else []

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=[berg], horizon_hours=168.0, verifier=stubborn)

    assert result.found
    assert result.attempts == 2, "a rejected attempt must be retried wider"
    assert len(calls) == 2


def test_no_conflicts_is_not_an_avoidance_problem():
    sic, land, valid = open_water()
    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=make_vessel(),
        origin=lonlat(150, 90), destination=lonlat(150, 170),
        conflicts=[], horizon_hours=168.0)
    assert not result.found
    assert "nothing to avoid" in result.reason


def test_an_unavoidable_berg_is_reported_not_routed_around():
    """A refusal is a legitimate answer. Inventing a route is not."""
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 140, 150

    # Close everything except a narrow corridor, then park the berg in it.
    land = land.copy()
    land[:row - 2, :] = True
    land[row + 3:, :] = True

    lon_mid, lat_mid = lonlat(row, (col_a + col_b) // 2)
    berg = {
        "iceberg_id": "PLUG", "anchor_lat": lat_mid, "anchor_lon": lon_mid,
        "track": [{"lead_day": d, "lat": lat_mid, "lon": lon_mid}
                  for d in range(1, 8)],
        "posterior": [{"lead_day": d, "r50_km": 60.0, "r90_km": 120.0}
                      for d in range(1, 8)],
    }

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=[berg], horizon_hours=168.0)

    assert not result.found
    assert result.waypoints is None
    assert "PLUG" in result.reason


# --------------------------------------------------------------- baseline ---
def test_baseline_is_a_real_navigable_route():
    sic, land, valid = open_water()
    clim = np.full_like(sic, 0.30)               # climatology says moderate ice
    vessel = make_vessel()

    base = plan_baseline(climatology=clim, actual=sic, land_mask=land,
                         valid_mask=valid, vessel=vessel,
                         origin=lonlat(150, 90), destination=lonlat(150, 170))

    assert base.available
    assert base.waypoints and len(base.waypoints) >= 2
    assert base.score.distance_km > 0
    assert base.beset_cells == 0, "open water cannot beset anything"


def test_baseline_counts_cells_the_hull_could_not_have_entered():
    """Climatology said go; the field that verified said you cannot."""
    sic, land, valid = open_water()
    clim = np.zeros_like(sic)
    actual = np.zeros_like(sic)
    # A wall of ice above the hull's limit, across the whole corridor.
    actual[:, 125:135] = 0.99
    vessel = make_vessel()                        # PC5 limit is 0.85

    base = plan_baseline(climatology=clim, actual=actual, land_mask=land,
                         valid_mask=valid, vessel=vessel,
                         origin=lonlat(150, 90), destination=lonlat(150, 170))

    assert base.available
    assert base.beset_cells > 0
    assert "floor" in base.reason


def test_saving_is_reported_against_the_baseline():
    sic, land, valid = open_water()
    clim = np.full_like(sic, 0.30)
    base = plan_baseline(climatology=clim, actual=sic, land_mask=land,
                         valid_mask=valid, vessel=make_vessel(),
                         origin=lonlat(150, 90), destination=lonlat(150, 170))

    fuel = base.score.fuel_tonnes * 0.80          # 20% cheaper than baseline
    hours = base.score.duration_hours * 0.90
    saving = saving_against(base, fuel, hours)

    assert saving["available"]
    assert saving["fuel_saved_pct"] == pytest.approx(20.0, abs=0.5)
    assert saving["fuel_saved_tonnes"] > 0
    assert saving["hours_saved"] > 0


def test_saving_is_unavailable_when_no_conventional_route_exists():
    sic, land, valid = open_water()
    # Climatology closes the world to this hull entirely.
    clim = np.full_like(sic, 0.99)
    base = plan_baseline(climatology=clim, actual=sic, land_mask=land,
                         valid_mask=valid, vessel=make_vessel(),
                         origin=lonlat(150, 90), destination=lonlat(150, 170))

    assert not base.available
    assert saving_against(base, 10.0, 10.0) == {"available": False}


def test_a_boxed_in_berg_still_yields_the_widest_berth_available():
    """A refusal is the wrong answer when the ship is going anyway.

    When nothing clears the berg outright, the navigator is better served by
    the best berth that exists, labelled as unverified, than by a blank no.
    """
    sic, land, valid = open_water()
    vessel = make_vessel()
    row, col_a, col_b = 150, 130, 160

    # A corridor wide enough that SOME berth exists, but far narrower than
    # the berg's keep-out, so no fully clear route can be found.
    land = land.copy()
    land[:row - 6, :] = True
    land[row + 7:, :] = True

    lon_mid, lat_mid = lonlat(row, (col_a + col_b) // 2)
    plug = {
        "iceberg_id": "PLUG", "length_km": 40.0,
        "anchor_lat": lat_mid, "anchor_lon": lon_mid,
        "track": [{"lead_day": d, "lat": lat_mid, "lon": lon_mid}
                  for d in range(1, 8)],
        "posterior": [{"lead_day": d, "r50_km": 60.0, "r90_km": 110.0}
                      for d in range(1, 8)],
    }

    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=vessel,
        origin=lonlat(row, col_a), destination=lonlat(row, col_b),
        conflicts=[plug], horizon_hours=168.0)

    # Not verified clear, and it must not claim to be.
    assert not result.found
    assert result.partial
    assert result.residual_ids == ["PLUG"]
    # But it is a real, usable track with a measured standoff.
    assert result.waypoints and len(result.waypoints) >= 2
    assert result.score is not None
    assert result.achieved_km > 0
    assert "widest berth" in result.reason
    assert "least bad" in result.reason


def test_a_clear_route_is_never_reported_as_partial():
    sic, land, valid = open_water()
    result = plan_clear_route(
        sic=sic, land_mask=land, valid_mask=valid, vessel=make_vessel(),
        origin=lonlat(150, 90), destination=lonlat(150, 170),
        conflicts=[berg_between(150, 90, 170, r90=40.0)], horizon_hours=168.0)
    assert result.found
    assert not result.partial
    assert result.achieved_km == 0.0
