"""Produce a set of genuinely different route options for one voyage.

Two mechanisms, used together:

1. **Weight profiles.** SAFETY_FIRST, BALANCED and SPEED_FIRST reweight the
   same cost grid. On an easy passage these often converge on nearly the same
   line, which is the correct answer, not a bug.

2. **Corridor diversification.** When two profiles do converge, a penalty
   field is added along the cells already used by an accepted route, and the
   search is repeated. The penalty is non-negative, so the A* heuristic stays
   admissible and each alternative is still optimal *for its own* penalised
   cost surface. Routes closer than a similarity threshold are dropped rather
   than shown as spurious choices.

The point is to give a navigator real trade-offs - "this one is 180 km longer
but keeps you out of eight-tenths ice" - not three redraws of the same line.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from polaris.grid import get_grid
from polaris.logging_conf import get_logger
from polaris.routing import astar
from polaris.routing.ice_cost import WEIGHT_PROFILES, CostGrid, build_cost_grid, dilate
from polaris.routing.scoring import RouteScore, risk_band, score_route, waypoints_geojson
from polaris.routing.vessels import VesselProfile, co2_tonnes

log = get_logger(__name__)

DIVERSIFY_PENALTY = 0.9      # added cost density along an already-used corridor
DIVERSIFY_WIDTH_CELLS = 2
MIN_DISTINCT_FRACTION = 0.12  # a route must differ in >=12% of its cells


@dataclass
class RouteOption:
    profile: str
    cells: list[tuple[int, int]]
    waypoints: list[list[float]]
    score: RouteScore
    cost_grid: CostGrid
    diversified: bool = False

    def as_dict(self, include_segments: bool = False) -> dict:
        return {
            "profile": self.profile,
            "waypoints": self.waypoints,
            "risk_band": risk_band(self.score.risk_score),
            "diversified": self.diversified,
            "weights": self.cost_grid.weights,
            **self.score.as_dict(include_segments=include_segments),
        }


def _corridor_penalty(cells: list[tuple[int, int]], shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for r, c in cells:
        mask[r, c] = True
    return DIVERSIFY_PENALTY * dilate(mask, DIVERSIFY_WIDTH_CELLS).astype(np.float32)


def _distinct_enough(candidate: list[tuple[int, int]],
                     accepted: list[list[tuple[int, int]]]) -> bool:
    cand = set(candidate)
    for other in accepted:
        overlap = len(cand & set(other)) / max(len(cand), 1)
        if 1.0 - overlap < MIN_DISTINCT_FRACTION:
            return False
    return True


def plan_routes(
    sic: np.ndarray,
    land_mask: np.ndarray,
    valid_mask: np.ndarray,
    vessel: VesselProfile,
    origin: tuple[float, float],
    destination: tuple[float, float],
    berg_positions: list[tuple[float, float]] | None = None,
    profiles: list[str] | None = None,
    simplify: bool = True,
    diversify: bool = False,
    berg_probability: np.ndarray | None = None,
    berg_block_probability: float | None = None,
    berg_sizes_km: list[float] | None = None,
    escape_hours: np.ndarray | None = None,
) -> list[RouteOption]:
    """Plan one route per weight profile.

    `origin` and `destination` are (lon, lat). Returns options ordered as
    requested; profiles that cannot be routed are skipped with a warning
    rather than failing the whole request.

    `berg_probability` is the Bayesian posterior hazard field. When supplied
    it replaces the fixed-radius iceberg treatment in the cost grid, so the
    route is planned against the probability a berg actually occupies a cell
    rather than against a disc of arbitrary size. `berg_positions` is still
    used for reporting closest-approach distances. `berg_sizes_km` carries
    each berg's length so the standoff is measured from its edge rather
    than from its centroid; without it a 100 km tabular berg is treated as
    a dot and the exclusion zone ends up inside the ice.

    `diversify` is OFF by default, and that is deliberate. In light ice the
    three weight profiles legitimately converge on the same line, because
    there is no trade-off to make: the fastest route is also the safest.
    Forcing a distinct alternative in that situation produces a route that is
    worse on every axis and presents it as a choice, which is actively
    misleading. When the profiles converge we return the same corridor and let
    the ROUTE_DOMINANT advisory say so. In heavy ice they separate on their
    own. Turn diversification on only when a client specifically wants
    visually distinct corridors to compare.

    `escape_hours` prices a long retreat to the open sea into the risk term
    (see `polaris.routing.escape`); None plans without it.
    """
    grid = get_grid()
    profiles = profiles or list(WEIGHT_PROFILES)
    berg_positions = berg_positions or []

    start_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*origin))
    goal_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*destination))
    if start_rc == goal_rc:
        raise astar.NoRouteFound("Origin and destination fall in the same grid cell.")

    options: list[RouteOption] = []
    accepted_cells: list[list[tuple[int, int]]] = []
    failures: list[str] = []

    for profile in profiles:
        cost = build_cost_grid(sic, land_mask, valid_mask, vessel, profile,
                               berg_positions=berg_positions,
                               berg_sizes_km=berg_sizes_km,
                               berg_probability=berg_probability,
                               berg_block_probability=berg_block_probability,
                               escape_hours=escape_hours)
        try:
            result = astar.find_path(cost, start_rc, goal_rc)
        except astar.NoRouteFound as exc:
            log.warning("Profile %s: %s", profile, exc)
            failures.append(f"{profile}: {exc}")
            continue

        cells = result.cells
        diversified = False
        if diversify and not _distinct_enough(cells, accepted_cells):
            penalty = np.zeros(cost.density.shape, dtype=np.float32)
            for prior in accepted_cells:
                penalty += _corridor_penalty(prior, cost.density.shape)
            try:
                retry = astar.find_path(cost, start_rc, goal_rc, edge_penalty=penalty)
                candidate = score_route(retry.cells, cost, vessel,
                                        has_icebergs=bool(berg_positions))
                # Only accept a diversion that is genuinely a different option,
                # not just a longer way round with no compensating benefit.
                base = score_route(cells, cost, vessel,
                                   has_icebergs=bool(berg_positions))
                worthwhile = (candidate.risk_score < base.risk_score - 1.0
                              or candidate.distance_km < base.distance_km * 1.25)
                if _distinct_enough(retry.cells, accepted_cells) and worthwhile:
                    cells = retry.cells
                    diversified = True
                else:
                    log.debug("Profile %s: diversion rejected, it was strictly worse.",
                              profile)
            except astar.NoRouteFound:
                log.debug("Profile %s could not be diversified; keeping the duplicate.",
                          profile)

        score = score_route(cells, cost, vessel, has_icebergs=bool(berg_positions))
        display = astar.simplify_path(cells) if simplify else cells
        options.append(RouteOption(
            profile=profile, cells=cells, waypoints=waypoints_geojson(display),
            score=score, cost_grid=cost, diversified=diversified,
        ))
        accepted_cells.append(cells)
        log.info("%-13s %7.1f km | %5.1f h | %5.2f t | risk %4.1f | max SIC %.2f%s",
                 profile, score.distance_km, score.duration_hours, score.fuel_tonnes,
                 score.risk_score, score.max_sic, "  (diversified)" if diversified else "")

    if not options:
        raise astar.NoRouteFound(
            "No profile could route this voyage. " + " | ".join(failures))
    return options


def compare(options: list[RouteOption]) -> dict:
    """Trade-off summary across the options. What the UI puts in its table."""
    if not options:
        return {}
    best_risk = min(options, key=lambda o: o.score.risk_score)
    best_fuel = min(options, key=lambda o: o.score.fuel_tonnes)
    best_time = min(options, key=lambda o: o.score.duration_hours)
    return {
        "safest": best_risk.profile,
        "most_fuel_efficient": best_fuel.profile,
        "fastest": best_time.profile,
        "risk_spread": round(max(o.score.risk_score for o in options)
                             - min(o.score.risk_score for o in options), 1),
        "distance_spread_km": round(max(o.score.distance_km for o in options)
                                    - min(o.score.distance_km for o in options), 1),
        "fuel_spread_tonnes": round(max(o.score.fuel_tonnes for o in options)
                                    - min(o.score.fuel_tonnes for o in options), 3),
        "co2_spread_tonnes": round(co2_tonnes(max(o.score.fuel_tonnes for o in options)
                                              - min(o.score.fuel_tonnes for o in options)), 3),
        "hours_spread": round(max(o.score.duration_hours for o in options)
                              - min(o.score.duration_hours for o in options), 2),
    }
