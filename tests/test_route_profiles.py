"""Do the three route profiles actually optimise three different things?

A label is cheap. "Safety first" means something only if the route it returns
is the best available route under a safety-weighted objective, and likewise
for the other two. The strict test of that is not "the three lines look
different" - in light ice they legitimately coincide - but that each profile's
route is the CHEAPEST of the three under its OWN cost surface. If a profile
ever prefers another profile's route on its own terms, either the labels are
cosmetic or the search is not optimal, and both are bugs.

Run on real forecast ice, on legs and dates chosen because they include heavy
ice where the objectives genuinely pull apart.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from polaris.grid import get_grid
from polaris.routing import astar
from polaris.routing.alternatives import plan_routes
from polaris.routing.ice_cost import WEIGHT_PROFILES, build_cost_grid
from polaris.routing.vessels import DEMO_VESSELS, VesselProfile

# Real gazetteer legs. Endpoints are resolved through the gazetteer at test
# time - the same navigable approach points the API hands the router - rather
# than typed in, because a hand-typed coordinate that lands on an unnavigable
# cell turns a test into a skip and the property goes unchecked.
LEGS = {
    "Hobart-Davis": ("PORT-HBA", "STN-DAV"),
    "CapeTown-Bharati": ("PORT-CPT", "STN-BHA"),
    "Ushuaia-Rothera": ("PORT-USH", "STN-ROT"),
}


def _endpoints(leg: str):
    from polaris.data import gazetteer
    approach = {p["place_id"]: p["approach"]
                for p in gazetteer.places(sea_access_only=True)}
    a, b = LEGS[leg]
    return ((approach[a]["lon"], approach[a]["lat"]),
            (approach[b]["lon"], approach[b]["lat"]))


DATES = [date(2023, 9, 15), date(2023, 12, 15)]


def _vessel(ship_id: str) -> VesselProfile:
    v = next(x for x in DEMO_VESSELS if x["ship_id"] == ship_id)
    return VesselProfile(ship_id=v["ship_id"], name=v["name"],
                         ice_class=v["ice_class"], length_m=v["length_m"],
                         draft_m=v["draft_m"],
                         service_speed_kn=v["service_speed_kn"],
                         base_fuel_tph=v["base_fuel_tph"], flag=v["flag"])


def _path_cost(cells, cost) -> float:
    """The objective exactly as the search charges it."""
    grid = get_grid()
    ground = astar._ground_ratio(grid)
    steps = astar._cell_distances(grid)
    total = 0.0
    for (r0, c0), (r1, c1) in zip(cells[:-1], cells[1:]):
        step = steps[(r1 - r0, c1 - c0)]
        total += step * 0.5 * (cost.density[r0, c0] * ground[r0, c0]
                               + cost.density[r1, c1] * ground[r1, c1])
    return total


@pytest.mark.parametrize("leg", sorted(LEGS))
@pytest.mark.parametrize("when", DATES, ids=str)
@pytest.mark.parametrize("ship_id", ["POLARIS-DEMO-1", "POLARIS-DEMO-2"])
def test_each_profile_is_optimal_under_its_own_objective(store, leg, when, ship_id):
    index = store.nearest_index(when)
    sic = store.sic(index)
    vessel = _vessel(ship_id)
    origin, destination = _endpoints(leg)

    try:
        options = plan_routes(sic, store.land_mask, store.valid_mask, vessel,
                              origin, destination, simplify=False)
    except astar.NoRouteFound:
        pytest.skip(f"{leg} is closed to {vessel.ice_class.value} on {when}")

    by_profile = {o.profile: o for o in options}
    assert set(by_profile) == set(WEIGHT_PROFILES)

    for profile in WEIGHT_PROFILES:
        grid_k = build_cost_grid(sic, store.land_mask, store.valid_mask,
                                 vessel, profile)
        own = _path_cost(by_profile[profile].cells, grid_k)
        for other, opt in by_profile.items():
            theirs = _path_cost(opt.cells, grid_k)
            assert own <= theirs * (1 + 1e-9), (
                f"{profile} prefers the {other} route on its own objective "
                f"({theirs:.3f} < {own:.3f}) on {leg} {when} for "
                f"{vessel.ice_class.value}: the search did not optimise it")


@pytest.mark.parametrize("ship_id", ["POLARIS-DEMO-1", "POLARIS-DEMO-3"])
def test_every_profile_respects_the_hard_ice_limit(store, ship_id):
    """Fastest is not unsafe: the weighting never trades the hard block."""
    index = store.nearest_index(date(2023, 9, 15))
    sic = store.sic(index)
    vessel = _vessel(ship_id)
    for leg in LEGS:
        origin, destination = _endpoints(leg)
        try:
            options = plan_routes(sic, store.land_mask, store.valid_mask,
                                  vessel, origin, destination, simplify=False)
        except astar.NoRouteFound:
            continue
        for opt in options:
            worst = max(float(np.nan_to_num(sic[c], nan=1.0)) for c in opt.cells)
            assert worst <= vessel.max_sic + 1e-6, (
                f"{opt.profile} entered {worst:.2f} ice with a "
                f"{vessel.max_sic:.2f} limit")
