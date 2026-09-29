"""Cost grid, A* correctness and determinism, scoring, and vessel physics."""

from __future__ import annotations

import numpy as np
import pytest

from polaris.db.models import IceClass
from polaris.grid import get_grid
from polaris.routing import astar
from polaris.routing.ice_cost import WEIGHT_PROFILES, build_cost_grid, dilate
from polaris.routing.scoring import risk_band, score_route
from polaris.routing.vessels import ICE_CLASS_LIMITS, VesselProfile


def make_vessel(ice_class=IceClass.PC5) -> VesselProfile:
    return VesselProfile(ship_id="TEST", name="Test Vessel", ice_class=ice_class,
                         length_m=100.0, draft_m=7.0, service_speed_kn=12.0,
                         base_fuel_tph=1.1)


def open_water_grid():
    """A small all-ocean world for testing the search in isolation."""
    ny, nx = get_grid().shape
    sic = np.zeros((ny, nx), dtype=np.float32)
    land = np.zeros((ny, nx), dtype=bool)
    valid = np.ones((ny, nx), dtype=bool)
    return sic, land, valid


# ------------------------------------------------------------------ vessel ---
def test_speed_falls_and_power_rises_with_concentration():
    vessel = make_vessel()
    assert float(vessel.speed_factor(0.0)) == pytest.approx(1.0)
    assert float(vessel.speed_factor(vessel.max_sic)) == pytest.approx(0.25, abs=0.01)
    assert float(vessel.power_factor(0.0)) == pytest.approx(1.0)
    assert float(vessel.power_factor(vessel.max_sic)) > 1.5


def test_fuel_per_km_rises_monotonically_with_ice():
    vessel = make_vessel()
    values = [float(vessel.tonnes_per_km(s)) for s in (0.0, 0.2, 0.4, 0.6, 0.8)]
    assert values == sorted(values)
    assert values[-1] > 3 * values[0]     # ice is very expensive


def test_ice_class_limits_are_ordered():
    assert (ICE_CLASS_LIMITS[IceClass.PC3] > ICE_CLASS_LIMITS[IceClass.PC5]
            > ICE_CLASS_LIMITS[IceClass.PC7] > ICE_CLASS_LIMITS[IceClass.IA_SUPER]
            > ICE_CLASS_LIMITS[IceClass.IA] > ICE_CLASS_LIMITS[IceClass.NONE])


def test_can_transit_respects_the_class_limit():
    vessel = make_vessel(IceClass.IA)      # limit 0.55
    assert bool(vessel.can_transit(0.4))
    assert not bool(vessel.can_transit(0.7))


# --------------------------------------------------------------- cost grid ---
def test_open_water_cost_density_is_one():
    """Weights sum to 1 and every term is 1.0 in open water, so cost is 1.0/km.
    This is what makes the A* heuristic admissible."""
    sic, land, valid = open_water_grid()
    for profile in WEIGHT_PROFILES:
        cost = build_cost_grid(sic, land, valid, make_vessel(), profile)
        assert cost.min_density == pytest.approx(1.0, abs=1e-4)


def test_cells_above_the_ice_limit_are_blocked():
    sic, land, valid = open_water_grid()
    sic[:] = 0.9
    cost = build_cost_grid(sic, land, valid, make_vessel(IceClass.IA), "BALANCED")
    assert cost.blocked.all()

    cost = build_cost_grid(sic, land, valid, make_vessel(IceClass.PC3), "BALANCED")
    assert not cost.blocked.all()          # PC3 is rated to 0.95


def test_land_is_blocked_with_a_buffer():
    sic, land, valid = open_water_grid()
    land[100, 100] = True
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    assert cost.blocked[100, 100]
    assert cost.blocked[99, 100]           # the one-cell coastal buffer
    assert not cost.blocked[104, 100]


def test_risk_weighting_actually_changes_the_cost_surface():
    """If the profiles did not reorder cells, A* would return one route."""
    sic, land, valid = open_water_grid()
    sic[:] = 0.7
    vessel = make_vessel()
    safety = build_cost_grid(sic, land, valid, vessel, "SAFETY_FIRST")
    speed = build_cost_grid(sic, land, valid, vessel, "SPEED_FIRST")
    heavy_safety = float(safety.density[150, 150])
    heavy_speed = float(speed.density[150, 150])
    assert heavy_safety > heavy_speed * 1.2


def test_icebergs_create_an_exclusion_zone():
    sic, land, valid = open_water_grid()
    grid = get_grid()
    lon, lat = float(grid.lon[150, 150]), float(grid.lat[150, 150])
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED",
                           berg_positions=[(lon, lat)], berg_radius_km=60.0)
    assert cost.blocked[150, 150]
    assert cost.iceberg_distance_km[150, 150] < 20.0
    # Well outside the radius the penalty is gone.
    assert not cost.blocked[150, 200]


def test_dilate_grows_a_mask():
    mask = np.zeros((7, 7), dtype=bool)
    mask[3, 3] = True
    assert dilate(mask, 1).sum() == 9
    assert dilate(mask, 2).sum() == 25


# ---------------------------------------------------------------- a* search ---
def test_open_water_route_is_near_the_great_circle():
    sic, land, valid = open_water_grid()
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    grid = get_grid()
    start = tuple(int(v) for v in grid.lonlat_to_rowcol(76.0, -60.0))
    goal = tuple(int(v) for v in grid.lonlat_to_rowcol(76.0, -68.0))

    result = astar.find_path(cost, start, goal)
    assert result.reached_goal
    score = score_route(result.cells, cost, make_vessel(), has_icebergs=False)
    direct = float(
        __import__("polaris.grid", fromlist=["haversine_km"]).haversine_km(
            76.0, -60.0, 76.0, -68.0))
    # An 8-connected lattice cannot represent an arbitrary bearing exactly. The
    # worst-case overhead of an octile path over the straight line is
    # cos(22.5) + sin(22.5)*(sqrt(2)-1) = 1.0824, i.e. 8.24%, reached when the
    # bearing sits 22.5 degrees off a grid axis. Anything inside that bound is
    # correct behaviour, not a routing error.
    assert direct <= score.distance_km <= direct * 1.0824


def test_astar_is_deterministic():
    """The same request must always return the same route, byte for byte."""
    sic, land, valid = open_water_grid()
    rng = np.random.default_rng(3)
    sic[:] = rng.random(sic.shape).astype(np.float32) * 0.5
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    grid = get_grid()
    start = tuple(int(v) for v in grid.lonlat_to_rowcol(70.0, -60.0))
    goal = tuple(int(v) for v in grid.lonlat_to_rowcol(80.0, -66.0))

    runs = [astar.find_path(cost, start, goal).cells for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_astar_finds_the_optimal_path_on_a_known_maze():
    """Verify against an exhaustive Dijkstra on a small hand-built world."""
    import heapq

    ny, nx = get_grid().shape
    sic = np.zeros((ny, nx), dtype=np.float32)
    land = np.zeros((ny, nx), dtype=bool)
    valid = np.zeros((ny, nx), dtype=bool)
    # A 30x30 navigable box with a wall that has one gap.
    valid[100:130, 100:130] = True
    land[115, 100:125] = True

    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    start, goal = (102, 102), (128, 128)
    result = astar.find_path(cost, start, goal)

    # Exhaustive Dijkstra over the same cost surface. Edge cost is GROUND
    # length times density, which is what the search charges: the grid is
    # polar stereographic, so a projected 25 km step is not 25 km of sea
    # except at 70 S (see astar._ground_ratio).
    dist = {start: 0.0}
    heap = [(0.0, start)]
    seen = set()
    step_km = 25.0
    ground = astar._ground_ratio(get_grid())
    while heap:
        d, cell = heapq.heappop(heap)
        if cell in seen:
            continue
        seen.add(cell)
        r, c = cell
        for dr, dc in astar.NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < ny and 0 <= nc < nx):
                continue
            if not np.isfinite(cost.density[nr, nc]):
                continue
            if dr and dc and (not np.isfinite(cost.density[r, nc])
                              or not np.isfinite(cost.density[nr, c])):
                continue
            length = step_km * (np.sqrt(2) if dr and dc else 1.0)
            nd = d + length * 0.5 * (cost.density[r, c] * ground[r, c]
                                     + cost.density[nr, nc] * ground[nr, nc])
            if nd < dist.get((nr, nc), np.inf):
                dist[(nr, nc)] = nd
                heapq.heappush(heap, (nd, (nr, nc)))

    assert result.total_cost == pytest.approx(dist[goal], rel=1e-6)


def test_no_route_raises_when_the_goal_is_walled_off():
    sic, land, valid = open_water_grid()
    valid[:] = False
    valid[100:110, 100:110] = True
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    with pytest.raises(astar.NoRouteFound):
        astar.find_path(cost, (105, 105), (200, 200))


def test_blocked_endpoints_are_reported_clearly():
    sic, land, valid = open_water_grid()
    sic[:] = 0.99
    cost = build_cost_grid(sic, land, valid, make_vessel(IceClass.IA), "BALANCED")
    with pytest.raises(astar.NoRouteFound, match="start"):
        astar.find_path(cost, (150, 150), (160, 160))


def test_diagonal_moves_cannot_cut_a_land_corner():
    sic, land, valid = open_water_grid()
    land[150, 151] = True
    land[151, 150] = True
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    # (150,150) -> (151,151) diagonally would squeeze between two land cells.
    result = astar.find_path(cost, (148, 148), (154, 154))
    assert (150, 150) not in result.cells or (151, 151) not in result.cells


def test_simplify_keeps_the_endpoints():
    cells = [(r, 100) for r in range(100, 140)]
    simplified = astar.simplify_path(cells)
    assert simplified[0] == cells[0]
    assert simplified[-1] == cells[-1]
    assert len(simplified) < len(cells)     # a straight line collapses


# ----------------------------------------------------------------- scoring ---
def test_score_accumulates_distance_and_fuel():
    sic, land, valid = open_water_grid()
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    cells = [(150, c) for c in range(150, 170)]
    score = score_route(cells, cost, make_vessel(), has_icebergs=False)

    assert score.distance_km > 0
    assert score.duration_hours == pytest.approx(
        score.distance_km / (12.0 * 1.852), rel=0.02)
    assert score.fuel_tonnes == pytest.approx(1.1 * score.duration_hours, rel=0.02)
    assert score.max_sic == pytest.approx(0.0)
    assert score.risk_score == pytest.approx(0.0, abs=1.0)
    assert len(score.segments) == len(cells) - 1


def test_heavier_ice_scores_higher_risk():
    sic, land, valid = open_water_grid()
    cells = [(150, c) for c in range(150, 170)]
    vessel = make_vessel()

    light = build_cost_grid(sic, land, valid, vessel, "BALANCED")
    sic_heavy = sic.copy()
    sic_heavy[:] = 0.8
    heavy = build_cost_grid(sic_heavy, land, valid, vessel, "BALANCED")

    light_score = score_route(cells, light, vessel, has_icebergs=False)
    heavy_score = score_route(cells, heavy, vessel, has_icebergs=False)
    assert heavy_score.risk_score > light_score.risk_score
    assert heavy_score.fuel_tonnes > light_score.fuel_tonnes
    assert heavy_score.duration_hours > light_score.duration_hours


def test_risk_bands_are_ordered():
    assert risk_band(5) == "low"
    assert risk_band(30) == "moderate"
    assert risk_band(55) == "high"
    assert risk_band(90) == "severe"


def test_score_rejects_a_degenerate_route():
    sic, land, valid = open_water_grid()
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    with pytest.raises(ValueError):
        score_route([(150, 150)], cost, make_vessel())


# ------------------------------------- Bayesian posterior hazard routing ---
def _hazard_disc(centre_lat, centre_lon, radius_km, p=1.0):
    """A hazard field that is `p` inside a disc and 0 outside."""
    from polaris.grid import haversine_km

    grid = get_grid()
    lat, lon = grid.lat_lon
    d = haversine_km(centre_lon, centre_lat, lon, lat)
    return np.where(d <= radius_km, p, 0.0).astype(np.float32)


def test_posterior_hazard_blocks_above_the_risk_tolerance():
    sic, land, valid = open_water_grid()
    hazard = _hazard_disc(-65.0, 0.0, 40.0, p=0.5)

    cg = build_cost_grid(sic, land, valid, make_vessel(),
                         berg_probability=hazard, berg_block_probability=0.05)
    assert cg.blocked[hazard >= 0.05].all()
    assert not cg.blocked[hazard == 0.0].any()


def test_risk_tolerance_is_what_decides_the_exclusion_zone():
    """Loosening the tolerance must shrink the blocked area, nothing else."""
    sic, land, valid = open_water_grid()
    # A graded hazard so different thresholds bite differently.
    inner = _hazard_disc(-65.0, 0.0, 30.0, p=0.40)
    outer = _hazard_disc(-65.0, 0.0, 70.0, p=0.02)
    hazard = np.maximum(inner, outer)

    strict = build_cost_grid(sic, land, valid, make_vessel(),
                             berg_probability=hazard, berg_block_probability=0.01)
    relaxed = build_cost_grid(sic, land, valid, make_vessel(),
                              berg_probability=hazard, berg_block_probability=0.30)
    assert strict.blocked.sum() > relaxed.blocked.sum()


def test_posterior_path_preserves_open_water_density_of_one():
    """Admissibility argument: the cheapest cell must still cost exactly 1.0."""
    sic, land, valid = open_water_grid()
    hazard = _hazard_disc(-65.0, 0.0, 40.0, p=1.0)

    cg = build_cost_grid(sic, land, valid, make_vessel(),
                         berg_probability=hazard, profile="BALANCED")
    assert cg.min_density == pytest.approx(1.0, abs=1e-5)


def test_higher_occupancy_probability_costs_more():
    sic, land, valid = open_water_grid()
    lo = build_cost_grid(sic, land, valid, make_vessel(),
                         berg_probability=_hazard_disc(-65.0, 0.0, 60.0, p=0.02),
                         berg_block_probability=0.9)
    hi = build_cost_grid(sic, land, valid, make_vessel(),
                         berg_probability=_hazard_disc(-65.0, 0.0, 60.0, p=0.40),
                         berg_block_probability=0.9)
    r, c = get_grid().lonlat_to_rowcol(0.0, -65.0)
    assert hi.density[int(r), int(c)] > lo.density[int(r), int(c)]


def test_posterior_supersedes_the_geometric_radius():
    """With a posterior supplied, berg_positions must not also block."""
    sic, land, valid = open_water_grid()
    zero_hazard = np.zeros(get_grid().shape, dtype=np.float32)

    cg = build_cost_grid(sic, land, valid, make_vessel(),
                         berg_positions=[(0.0, -65.0)],
                         berg_probability=zero_hazard)
    r, c = get_grid().lonlat_to_rowcol(0.0, -65.0)
    assert not cg.blocked[int(r), int(c)], (
        "a confident-elsewhere posterior must not be overridden by the "
        "legacy fixed radius")


def test_confident_posterior_influences_less_water_than_the_fixed_disc():
    """The fuel case, stated precisely.

    The geometric treatment hard-blocks inside 0.35 x 60 km and then ramps a
    cost penalty all the way out to 60 km. A day-1 posterior is tight (~4.4 km
    trajectory error plus the berg's own extent), so it should steer the route
    over a much smaller patch of ocean while still excluding the berg itself.
    The saving is in the size of the influenced region, not in the hard core.
    """
    sic, land, valid = open_water_grid()
    # 25 km: the berg's half-extent plus day-1 error, and at least one cell
    # wide so the disc actually contains a grid-cell centre.
    tight = _hazard_disc(-65.0, 0.0, 25.0, p=1.0)

    posterior = build_cost_grid(sic, land, valid, make_vessel(),
                                berg_probability=tight,
                                berg_block_probability=0.05)
    geometric = build_cost_grid(sic, land, valid, make_vessel(),
                                berg_positions=[(0.0, -65.0)])

    influenced_post = int((posterior.risk > 0).sum())
    influenced_geom = int((geometric.risk > 0).sum())
    assert 0 < influenced_post < influenced_geom, (
        f"posterior influenced {influenced_post} cells, "
        f"fixed disc influenced {influenced_geom}")

    # It must still exclude the berg's own location.
    r, c = get_grid().lonlat_to_rowcol(0.0, -65.0)
    assert posterior.blocked[int(r), int(c)]


def test_union_field_never_exceeds_one():
    """Three overlapping bergs must not sum past certainty."""
    from polaris.ml.drift.bayes import union_field

    fields = [_hazard_disc(-65.0, 0.0, 50.0, p=0.5) for _ in range(3)]
    u = union_field(fields)
    assert u.max() <= 1.0
    # 1 - 0.5^3 = 0.875 at the centre.
    r, c = get_grid().lonlat_to_rowcol(0.0, -65.0)
    assert u[int(r), int(c)] == pytest.approx(0.875, abs=1e-4)


def test_union_of_no_bergs_is_zero_hazard():
    from polaris.ml.drift.bayes import union_field

    assert union_field([]).max() == 0.0


# ------------------------------------------------- projection vs the ground
def _cells_at_latitude(target_lat: float, span: int = 30):
    """Two open cells on one grid row near `target_lat`, `span` columns apart."""
    grid = get_grid()
    lat, _ = grid.lat_lon
    ny, nx = grid.shape
    best = None
    for r in range(ny):
        for c in range(nx - span):
            err = abs(float(lat[r, c]) - target_lat) + abs(float(lat[r, c + span]) - target_lat)
            if best is None or err < best[0]:
                best = (err, r, c)
    _, r, c = best
    return (r, c), (r, c + span)


@pytest.mark.parametrize("target_lat", [-48.0, -70.0, -78.0])
def test_search_cost_is_ground_distance_not_map_distance(target_lat):
    """On uniform water the path's search cost must be its geodesic length.

    The grid is polar stereographic and true to scale only at 70 S. The search
    used to charge every step its PROJECTED 25 km, so at 48 S - where a cell is
    about 22 km of real sea - it overcharged by ~13%, and at 78 S it
    undercharged. Every route was pulled towards the pole, and so towards the
    ice, by a units error. With density 1 everywhere, cost and geodesic length
    are the same quantity and must agree.
    """
    sic, land, valid = open_water_grid()
    vessel = make_vessel()
    cost = build_cost_grid(sic, land, valid, vessel, "BALANCED")
    start, goal = _cells_at_latitude(target_lat)

    result = astar.find_path(cost, start, goal)
    score = score_route(result.cells, cost, vessel, has_icebergs=False)

    # Open water has density exactly 1.0, so cost IS distance.
    assert cost.density[start] == pytest.approx(1.0)
    assert result.total_cost == pytest.approx(score.distance_km, rel=0.01), (
        f"at {target_lat} S the search charged {result.total_cost:.1f} for a path "
        f"that is {score.distance_km:.1f} km long")


def test_heuristic_never_exceeds_the_true_cost():
    """An overestimating heuristic lets A* return a non-optimal route."""
    from polaris.grid import haversine_km
    sic, land, valid = open_water_grid()
    cost = build_cost_grid(sic, land, valid, make_vessel(), "BALANCED")
    grid = get_grid()
    lat, lon = grid.lat_lon
    for target_lat in (-48.0, -70.0, -78.0):
        start, goal = _cells_at_latitude(target_lat)
        result = astar.find_path(cost, start, goal)
        h = float(haversine_km(lon[start], lat[start], lon[goal], lat[goal])) \
            * cost.min_density
        assert h <= result.total_cost * 1.0001, (
            f"heuristic {h:.1f} exceeds true cost {result.total_cost:.1f} at {target_lat}")
