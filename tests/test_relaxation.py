"""Answering "no legal corridor" with the closure instead of a refusal.

A refusal is true and useless. The questions a master asks next - closed by
what, by how much, and where - are exactly the ones it does not answer. These
tests pin the two things that make the relaxed answer safe to show: it names
what was lifted, and it never lets a route the hull cannot legally transit
look like an ordinary option.
"""

from __future__ import annotations

import numpy as np
import pytest

from polaris.db.models import IceClass
from polaris.grid import get_grid
from polaris.routing import astar
from polaris.routing.ice_cost import build_cost_grid
from polaris.routing.relaxation import RelaxedHull, plan_relaxed
from polaris.routing.vessels import VesselProfile


def make_vessel(ice_class=IceClass.IA) -> VesselProfile:
    """1A by default: limit 0.55, so ice can genuinely close it out."""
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


def walled_ice(row: int) -> np.ndarray:
    """A band of ice across the whole grid that a 1A hull cannot enter."""
    sic, _, _ = open_water()
    sic[:, 120:140] = 0.80          # above 1A (0.55), below PC3 (0.95)
    return sic


# --------------------------------------------------------- the relaxed hull ---
def test_relaxed_hull_moves_only_the_limit():
    real = make_vessel()
    relaxed = RelaxedHull(
        **{f: getattr(real, f) for f in
           ("ship_id", "name", "ice_class", "length_m", "draft_m",
            "service_speed_kn", "base_fuel_tph", "flag")},
        limit_override=0.95)

    assert relaxed.max_sic == 0.95
    assert real.max_sic == pytest.approx(0.55)
    # Everything that describes the SHIP is untouched.
    assert relaxed.service_speed_kn == real.service_speed_kn
    assert relaxed.base_fuel_tph == real.base_fuel_tph
    assert relaxed.ice_class == real.ice_class


def test_the_cost_cache_does_not_confuse_a_relaxed_hull_with_a_real_one():
    """Both differ only in max_sic, which used to be absent from the key."""
    sic = walled_ice(150)
    _, land, valid = open_water()
    real = make_vessel()
    relaxed = RelaxedHull(
        **{f: getattr(real, f) for f in
           ("ship_id", "name", "ice_class", "length_m", "draft_m",
            "service_speed_kn", "base_fuel_tph", "flag")},
        limit_override=0.95)

    real_grid = build_cost_grid(sic, land, valid, real, "BALANCED")
    relaxed_grid = build_cost_grid(sic, land, valid, relaxed, "BALANCED")

    assert int(real_grid.blocked.sum()) > int(relaxed_grid.blocked.sum()), (
        "the relaxed hull must be blocked by strictly less of the grid; "
        "equal counts mean one was served the other's cached mask")


# ------------------------------------------------- a route is found anyway ---
def test_a_closed_passage_returns_a_route_and_names_what_was_lifted():
    sic = walled_ice(150)
    _, land, valid = open_water()
    vessel = make_vessel()
    origin, destination = lonlat(150, 100), lonlat(150, 170)

    # Confirm the premise: the real hull genuinely cannot get through.
    cost = build_cost_grid(sic, land, valid, vessel, "SAFETY_FIRST")
    grid = get_grid()
    with pytest.raises(astar.NoRouteFound):
        astar.find_path(
            cost,
            tuple(int(v) for v in grid.lonlat_to_rowcol(*origin)),
            tuple(int(v) for v in grid.lonlat_to_rowcol(*destination)))

    result = plan_relaxed(sic=sic, land_mask=land, valid_mask=valid,
                          vessel=vessel, origin=origin, destination=destination)

    assert result.found
    assert result.waypoints and len(result.waypoints) >= 2
    assert result.relaxed, "the answer must say what it gave up"
    assert any("ice-class limit" in r for r in result.relaxed)
    assert result.limit_used is not None and result.limit_used > vessel.max_sic


def test_the_closure_is_quantified_not_just_asserted():
    sic = walled_ice(150)
    _, land, valid = open_water()
    vessel = make_vessel()

    result = plan_relaxed(sic=sic, land_mask=land, valid_mask=valid,
                          vessel=vessel, origin=lonlat(150, 100),
                          destination=lonlat(150, 170))

    assert result.found
    assert result.blocked_cells > 0
    assert result.blocked_km > 0
    assert result.worst_sic == pytest.approx(0.80, abs=0.01)
    assert result.vessel_limit == pytest.approx(0.55)
    # The reason names the hull, the extent and the consequence.
    assert "cannot proceed independently" in result.reason
    assert "besetment" in result.reason


def test_the_smallest_relaxation_that_works_is_the_one_reported():
    """Ice alone is enough here, so the limit must not be touched."""
    sic, land, valid = open_water()          # no ice at all
    vessel = make_vessel()

    # A berg wall is the only thing in the way.
    bergs = [lonlat(150, c) for c in range(110, 150, 2)]
    sizes = [60.0] * len(bergs)

    result = plan_relaxed(sic=sic, land_mask=land, valid_mask=valid,
                          vessel=vessel, origin=lonlat(150, 100),
                          destination=lonlat(150, 170),
                          berg_positions=bergs, berg_sizes_km=sizes)

    assert result.found
    assert result.relaxed == ["iceberg exclusion"]
    assert result.limit_used is None
    assert result.blocked_cells == 0
    assert "tolerance rather than by the ice" in result.reason


def test_scoring_uses_the_real_hull_not_the_relaxed_one():
    """The ship does not get faster because the limit moved."""
    sic = walled_ice(150)
    _, land, valid = open_water()
    slow = VesselProfile(ship_id="S", name="Slow", ice_class=IceClass.IA,
                         length_m=100.0, draft_m=7.0, service_speed_kn=6.0,
                         base_fuel_tph=1.1)
    fast = VesselProfile(ship_id="F", name="Fast", ice_class=IceClass.IA,
                         length_m=100.0, draft_m=7.0, service_speed_kn=18.0,
                         base_fuel_tph=1.1)

    a = plan_relaxed(sic=sic, land_mask=land, valid_mask=valid, vessel=slow,
                     origin=lonlat(150, 100), destination=lonlat(150, 170))
    b = plan_relaxed(sic=sic, land_mask=land, valid_mask=valid, vessel=fast,
                     origin=lonlat(150, 100), destination=lonlat(150, 170))

    assert a.found and b.found
    assert a.score.duration_hours > b.score.duration_hours


# ------------------------------------------- a real refusal is still a refusal ---
def test_land_is_not_something_a_relaxation_can_lift():
    sic, land, valid = open_water()
    land = land.copy()
    land[:, 120:140] = True          # a continent across the corridor

    result = plan_relaxed(sic=sic, land_mask=land, valid_mask=valid,
                          vessel=make_vessel(), origin=lonlat(150, 100),
                          destination=lonlat(150, 170))

    assert not result.found
    assert result.waypoints is None
    assert "land" in result.reason
    assert result.relaxed == []
