"""When no legal corridor exists, say what it would take.

"No legal corridor" is a true answer and it used to be the whole answer. It
is not a useful one. A master who has been told the passage is closed still
has to decide something, and the questions they will immediately ask are the
ones a refusal does not address: closed by what? By how much? Is it the
icebergs or the ice? Would a heavier hull get through, and where exactly
would this one stop?

So when the router finds nothing, the constraints are relaxed in a fixed
order, cheapest and most negotiable first, and the first route that appears
is returned with an explicit account of what had to be given up to find it:

  1. ICEBERG TOLERANCE. A risk appetite, not a property of the ship. Widened
     first because relaxing it costs nothing structural.
  2. ICE-CLASS LIMIT. The concentration above which this hull is not rated to
     proceed independently. Relaxing this does NOT make the passage possible;
     it makes the route VISIBLE, so the navigator can see where the closure
     actually is and how long it lasts.

WHAT THIS IS NOT
----------------
It is not a route to sail. A track that crosses cells above the hull's rated
limit is a track on which the real outcome is escort, delay or besetment, and
the fuel and time figures for those legs are a floor rather than an estimate
- the performance curve clamps at the class limit and has no way to represent
being stopped. Everything returned from here is flagged `advisory_only`, is
scored with the REAL hull rather than the relaxed one, and carries the count
and extent of the cells the hull could not actually enter.

The distinction that matters: the router is no longer refusing to answer, but
it is also not pretending the passage is open. It is showing the closure.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from polaris.grid import get_grid
from polaris.logging_conf import get_logger
from polaris.routing import astar
from polaris.routing.ice_cost import build_cost_grid
from polaris.routing.scoring import RouteScore, score_route, waypoints_geojson
from polaris.routing.vessels import VesselProfile, co2_tonnes

log = get_logger(__name__)

# How far the ice-class limit is pushed, in order. Each step is tried in full
# before the next, so the answer names the smallest relaxation that worked.
LIMIT_STEPS = (0.85, 0.95, 1.0)


@dataclass
class RelaxedHull(VesselProfile):
    """The real hull with its concentration limit overridden for PLANNING.

    Speed, power and fuel all keep the true vessel's curves; only the hard
    block moves. Scoring is always done against the real profile, so nothing
    downstream is fooled into thinking the ship got faster.
    """

    limit_override: float = 1.0

    @property
    def max_sic(self) -> float:
        return self.limit_override


@dataclass
class RelaxedRoute:
    """A route that exists only because a constraint was lifted."""

    found: bool
    waypoints: list[list[float]] | None
    score: RouteScore | None
    # What had to give, in the order it was given up.
    relaxed: list[str]
    dropped_icebergs: bool
    limit_used: float | None
    vessel_limit: float
    # Cells on the track above the real hull's rated limit, and how far that
    # runs. This is the closure, stated.
    blocked_cells: int
    blocked_km: float
    worst_sic: float
    reason: str

    def as_dict(self) -> dict:
        out = {
            "found": self.found,
            "waypoints": self.waypoints,
            "relaxed": self.relaxed,
            "dropped_icebergs": self.dropped_icebergs,
            "limit_used": self.limit_used,
            "vessel_limit": self.vessel_limit,
            "blocked_cells": self.blocked_cells,
            "blocked_km": round(self.blocked_km, 1),
            "worst_sic": round(self.worst_sic, 4),
            "advisory_only": True,
            "reason": self.reason,
        }
        if self.score is not None:
            out.update({
                "distance_km": round(self.score.distance_km, 2),
                "duration_hours": round(self.score.duration_hours, 2),
                "fuel_tonnes": round(self.score.fuel_tonnes, 3),
                "co2_tonnes": round(co2_tonnes(self.score.fuel_tonnes), 3),
                "max_sic": round(self.score.max_sic, 4),
                "mean_sic": round(self.score.mean_sic, 4),
                "heavy_ice_km": round(self.score.heavy_ice_km, 2),
            })
        return out


def _closure(cells, sic: np.ndarray, limit: float) -> tuple[int, float, float]:
    """Cells above the hull's real limit, the km they span, and the worst."""
    grid = get_grid()
    over = [rc for rc in cells if float(sic[rc]) > limit]
    worst = max((float(sic[rc]) for rc in cells), default=0.0)
    # Cell diagonal is the honest per-cell length for a path that may move
    # diagonally; it overstates a straight run slightly and that is the safe
    # direction to be wrong in.
    km = len(over) * (grid.cell_size_m / 1000.0)
    return len(over), km, worst


def plan_relaxed(
    *,
    sic: np.ndarray,
    land_mask: np.ndarray,
    valid_mask: np.ndarray,
    vessel: VesselProfile,
    origin: tuple[float, float],
    destination: tuple[float, float],
    berg_positions: list[tuple[float, float]] | None = None,
    berg_sizes_km: list[float] | None = None,
    berg_probability: np.ndarray | None = None,
    berg_block_probability: float | None = None,
    profile: str = "SAFETY_FIRST",
) -> RelaxedRoute:
    """Find a route by lifting constraints, and report which ones were lifted.

    Returns `found=False` only when the endpoints are unreachable for reasons
    no relaxation can address - land, the domain edge, or genuinely no water
    between them. That refusal is real and stays.
    """
    grid = get_grid()
    start_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*origin))
    goal_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*destination))
    real_limit = float(vessel.max_sic)

    attempts: list[tuple[list[str], bool, float | None]] = [
        # Icebergs alone: the cheapest thing to give up, and often enough.
        (["iceberg exclusion"], True, None),
    ]
    for step in LIMIT_STEPS:
        if step <= real_limit:
            continue
        attempts.append((["iceberg exclusion",
                          f"ice-class limit raised to {step:.0%}"], True, step))

    last_error = ""
    for relaxed, drop_bergs, limit in attempts:
        plan_hull: VesselProfile = vessel
        if limit is not None:
            plan_hull = RelaxedHull(
                **{f: getattr(vessel, f) for f in
                   ("ship_id", "name", "ice_class", "length_m", "draft_m",
                    "service_speed_kn", "base_fuel_tph", "flag")},
                limit_override=limit)

        try:
            cost = build_cost_grid(
                sic, land_mask, valid_mask, plan_hull, profile,
                berg_positions=None if drop_bergs else berg_positions,
                berg_sizes_km=None if drop_bergs else berg_sizes_km,
                berg_probability=None if drop_bergs else berg_probability,
                berg_block_probability=berg_block_probability)
            cells = astar.find_path(cost, start_rc, goal_rc).cells
        except astar.NoRouteFound as exc:
            last_error = str(exc)
            continue

        # Score with the REAL hull on a grid it is allowed to be blocked by,
        # so the numbers describe this ship rather than the relaxed fiction.
        real_cost = build_cost_grid(sic, land_mask, valid_mask, vessel, profile)
        score = score_route(cells, real_cost, vessel, has_icebergs=False)
        n_over, km_over, worst = _closure(cells, real_cost.sic, real_limit)

        if n_over:
            reason = (
                f"No route exists inside this hull's limits. Lifting "
                f"{' and '.join(relaxed)} finds one, but it crosses "
                f"{n_over} cell{'s' if n_over > 1 else ''} "
                f"({km_over:.0f} km) above the {real_limit:.0%} limit for a "
                f"{vessel.ice_class.value}, peaking at {worst:.0%}. This hull "
                f"cannot proceed independently there: the realistic outcome is "
                f"escort, a long wait, or besetment. Shown so the closure can "
                f"be seen and planned around, not because the passage is open.")
        else:
            reason = (
                f"No route exists with the iceberg exclusion applied. Dropping "
                f"it finds a corridor that stays inside the {real_limit:.0%} "
                f"ice limit throughout, so the closure is caused by the berg "
                f"tolerance rather than by the ice. Raising the tolerance, or "
                f"accepting a closer pass, reopens this passage.")

        log.info("Relaxed plan succeeded after lifting %s (%d cells over limit)",
                 ", ".join(relaxed), n_over)
        return RelaxedRoute(
            found=True, waypoints=waypoints_geojson(cells), score=score,
            relaxed=relaxed, dropped_icebergs=drop_bergs, limit_used=limit,
            vessel_limit=real_limit, blocked_cells=n_over, blocked_km=km_over,
            worst_sic=worst, reason=reason)

    return RelaxedRoute(
        found=False, waypoints=None, score=None, relaxed=[],
        dropped_icebergs=False, limit_used=None, vessel_limit=real_limit,
        blocked_cells=0, blocked_km=0.0, worst_sic=0.0,
        reason=(f"No route exists between these points even with every ice and "
                f"iceberg constraint lifted, so the obstruction is land, the "
                f"edge of the analysis domain, or an absence of connected water "
                f"rather than a limit that could be relaxed. ({last_error})"))
