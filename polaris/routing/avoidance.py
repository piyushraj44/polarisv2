"""Route around a NAMED iceberg, and prove that it worked.

WHY THIS IS NOT THE ORDINARY BERG TREATMENT
-------------------------------------------
`ice_cost` already knows about icebergs twice over: the posterior hazard
field raises the cost of cells a berg probably occupies, and the geometric
fallback does the same from a fixed radius. Both are *soft*. They bend a
route around a berg when bending is cheap and sail closer when it is not,
which is correct for planning, because a berg two hundred kilometres off the
corridor should not be allowed to forbid a passage.

It is the wrong behaviour for one specific instruction: *that* berg, the one
the console just raised a breach warning about, keep clear of it entirely.
Before this module the console answered that instruction by lowering the
global probability tolerance a notch and planning again. That is not
avoidance. It shrinks every corridor on the chart at once, it can close a
passage that was never in question, and - the part that matters - it can
hand back a route with the same berg still inside its credible radius,
because nothing in it was ever keyed to that berg.

WHAT THIS DOES INSTEAD
----------------------
1. Build a HARD exclusion from the berg's own forecast track: not a disc
   around where it is now, but the swept envelope of everywhere the drift
   model says it will be across the planning horizon, each point inflated by
   that lead's calibrated r90 so the envelope widens as the forecast ages.
   A berg is a moving hazard and avoiding where it *was* is no use.

2. Plan against that exclusion, which the router cannot trade away for fuel
   or time at any weighting.

3. VERIFY the result by running the same space-time conflict check over the
   new track, and if the berg is somehow still inside its radius, widen the
   envelope and plan again. The route is only returned as clear when the
   conflict engine says it is clear. A claim of avoidance that was never
   checked is exactly the kind of thing that puts a ship in the ice.

If no clear route exists, that is the answer. Saying "this passage cannot be
made safely today" is a legitimate and useful output; inventing a route is
not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.routing import astar
from polaris.routing.ice_cost import build_cost_grid
from polaris.routing.scoring import RouteScore, score_route, waypoints_geojson
from polaris.routing.vessels import VesselProfile

log = get_logger(__name__)

# Nobody should pass a tabular berg closer than this, however tight the
# posterior has become. A well-observed berg can have an r90 of only a few
# kilometres, which is a statement about where its CENTRE is, not about the
# berg: a 40 km tabular berg's own footprint dwarfs it, and neither figure
# includes the hull's own position error or the growlers that calve off the
# face and travel with it. So the envelope never shrinks below this.
MIN_CLEARANCE_KM = 20.0

# Each retry inflates the envelope by this much. Wide enough that a failed
# attempt is not repeated almost identically, narrow enough that the first
# success is not grossly wasteful of fuel.
ESCALATION = 1.6

MAX_ATTEMPTS = 4


@dataclass
class AvoidanceResult:
    """A route that clears the named bergs, or an honest failure."""

    found: bool
    cells: list[tuple[int, int]] | None
    waypoints: list[list[float]] | None
    score: RouteScore | None
    avoided_ids: list[str]
    # Bergs still inside their credible radius on the returned track. When
    # `found` is True this is empty by construction: that is what verified
    # means here.
    residual_ids: list[str]
    clearance_km: float
    attempts: int
    excluded_cells: int
    reason: str
    # A route that could not clear the berg entirely but is the widest berth
    # available. `found` stays False - it is not verified clear - but the
    # waypoints and score are populated so a navigator is given the best
    # available option rather than a blank refusal.
    partial: bool = False
    achieved_km: float = 0.0

    def as_dict(self, include_segments: bool = False) -> dict:
        return {
            "found": self.found,
            "waypoints": self.waypoints,
            "avoided_ids": self.avoided_ids,
            "residual_ids": self.residual_ids,
            "clearance_km": round(self.clearance_km, 1),
            "attempts": self.attempts,
            "excluded_cells": self.excluded_cells,
            "reason": self.reason,
            "partial": self.partial,
            "achieved_km": round(self.achieved_km, 1),
            **({} if self.score is None
               else self.score.as_dict(include_segments=include_segments)),
        }


def _berg_envelope_points(conflict: dict, horizon_hours: float
                          ) -> list[tuple[float, float, float]]:
    """(lon, lat, r90_km) along one berg's forecast track.

    Starts at the departure-day anchor, because the forecast track begins at
    lead day 1 and a berg that is dangerous at T+0 must not fall out of the
    envelope.
    """
    anchor_lat = conflict.get("anchor_lat", conflict.get("berg_lat"))
    anchor_lon = conflict.get("anchor_lon", conflict.get("berg_lon"))

    posterior = conflict.get("posterior") or []
    lead_h = [float(r["lead_day"]) * 24.0 for r in posterior] or [0.0]
    r90 = [float(r["r90_km"]) for r in posterior] or [MIN_CLEARANCE_KM]

    points: list[tuple[float, float, float]] = []
    if anchor_lat is not None and anchor_lon is not None:
        points.append((float(anchor_lon), float(anchor_lat),
                       float(np.interp(0.0, lead_h, r90))))

    for step in conflict.get("track") or []:
        hours = float(step["lead_day"]) * 24.0
        if hours > horizon_hours:
            # Past the point the hull could still be in the area. Carrying
            # the envelope further would sterilise sea the ship has already
            # left behind.
            break
        points.append((float(step["lon"]), float(step["lat"]),
                       float(np.interp(hours, lead_h, r90))))
    return points


def swept_exclusion(conflicts: list[dict], horizon_hours: float,
                    scale: float = 1.0) -> tuple[np.ndarray, float]:
    """Boolean mask of cells no route may enter, and the widest clearance used.

    The envelope is the union over every berg of every point on its forecast
    track, each inflated by that lead's r90 (floored at MIN_CLEARANCE_KM) and
    multiplied by `scale`.
    """
    grid = get_grid()
    lat, lon = grid.lat_lon
    mask = np.zeros(grid.shape, dtype=bool)
    widest = 0.0

    for conflict in conflicts:
        half_length = max(float(conflict.get("length_km") or 0.0), 0.0) / 2.0
        for blon, blat, r90 in _berg_envelope_points(conflict, horizon_hours):
            # r90 is where the berg's CENTRE probably is. The hull has to
            # clear the ice, so the berg's own half-length is added on top
            # rather than being quietly folded into the radius.
            clearance = (half_length
                         + max(float(r90), MIN_CLEARANCE_KM)) * float(scale)
            widest = max(widest, clearance)
            mask |= haversine_km(blon, blat, lon, lat) <= clearance

    return mask, widest


def _protect_endpoints(mask: np.ndarray, *rowcols: tuple[int, int]) -> np.ndarray:
    """Never exclude the origin or destination cell itself.

    A berg parked on the approach to a station would otherwise make the
    problem unsolvable for a trivial reason - you cannot leave a port you are
    not allowed to occupy - and the useful answer in that case is the route
    plus a warning about the approach, not a refusal to plan at all.
    """
    out = mask.copy()
    for rc in rowcols:
        if rc is not None:
            out[rc] = False
    return out


def plan_clear_route(
    *,
    sic: np.ndarray,
    land_mask: np.ndarray,
    valid_mask: np.ndarray,
    vessel: VesselProfile,
    origin: tuple[float, float],
    destination: tuple[float, float],
    conflicts: list[dict],
    horizon_hours: float,
    profile: str = "SAFETY_FIRST",
    berg_positions: list[tuple[float, float]] | None = None,
    berg_sizes_km: list[float] | None = None,
    berg_probability: np.ndarray | None = None,
    berg_block_probability: float | None = None,
    verifier=None,
    max_attempts: int = MAX_ATTEMPTS,
    allow_partial: bool = True,
    escape_hours: np.ndarray | None = None,
) -> AvoidanceResult:
    """Plan a route that keeps clear of `conflicts`, and check that it does.

    `verifier` is called with the new route's segment dictionaries and must
    return the ids of bergs still inside their credible radius. When it is
    None the geometric exclusion is trusted on its own, which is enough for
    unit tests but not for anything shown to a navigator - the API always
    passes one.
    """
    grid = get_grid()
    target_ids = [c["iceberg_id"] for c in conflicts]
    start_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*origin))
    goal_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*destination))

    if not conflicts:
        return AvoidanceResult(
            found=False, cells=None, waypoints=None, score=None,
            avoided_ids=[], residual_ids=[], clearance_km=0.0, attempts=0,
            excluded_cells=0,
            reason="No iceberg conflicts were flagged, so there is nothing to "
                   "avoid and the planned passage stands.")

    scale = 1.0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        mask, clearance = swept_exclusion(conflicts, horizon_hours, scale)
        mask = _protect_endpoints(mask, start_rc, goal_rc)
        excluded = int(mask.sum())

        try:
            cost = build_cost_grid(
                sic, land_mask, valid_mask, vessel, profile,
                berg_positions=berg_positions,
                berg_sizes_km=berg_sizes_km,
                berg_probability=berg_probability,
                berg_block_probability=berg_block_probability,
                hard_exclusion=mask, escape_hours=escape_hours,
            )
            cells = astar.find_path(cost, start_rc, goal_rc).cells
        except astar.NoRouteFound as exc:
            last_reason = (
                f"No route exists that keeps {clearance:.0f} km clear of "
                f"{', '.join(target_ids)}. The exclusion closes every corridor "
                f"this hull could use. ({exc})")
            log.info("Avoidance attempt %d failed to find a path: %s",
                     attempt, exc)
            # Widening cannot help if we are already boxed in, and a narrower
            # envelope would not be avoidance. Stop and say so.
            break

        score = score_route(cells, cost, vessel, has_icebergs=bool(berg_positions))

        residual: list[str] = []
        if verifier is not None:
            segments = [s.as_dict() for s in score.segments]
            residual = [bid for bid in verifier(segments) if bid in set(target_ids)]

        if not residual:
            return AvoidanceResult(
                found=True, cells=cells,
                waypoints=waypoints_geojson(cells), score=score,
                avoided_ids=target_ids, residual_ids=[],
                clearance_km=clearance, attempts=attempt,
                excluded_cells=excluded,
                reason=(f"Route keeps at least {clearance:.0f} km clear of "
                        f"{', '.join(target_ids)} across the whole passage, "
                        f"verified against each berg's forecast track rather "
                        f"than assumed."))

        last_reason = (f"Attempt {attempt} still passed inside the credible "
                       f"radius of {', '.join(residual)}.")
        log.info("Avoidance attempt %d left %d berg(s) in radius; widening.",
                 attempt, len(residual))
        scale *= ESCALATION

    # ------------------------------------------------- widest berth available
    # A caller that may only offer VERIFIED routes - the voyage engine - asks
    # not to pay for a fallback it would discard.
    if not allow_partial:
        return AvoidanceResult(
            found=False, cells=None, waypoints=None, score=None,
            avoided_ids=target_ids, residual_ids=target_ids,
            clearance_km=0.0, attempts=max_attempts, excluded_cells=0,
            reason=last_reason or "No verified clear route was found.")

    # No envelope that fully clears the berg admits a route. A blank refusal
    # is the wrong answer here: the navigator is going somewhere regardless,
    # and "the best you can do is 34 km off" is far more useful than "no".
    # So shrink the envelope until something planes, and report the standoff
    # actually achieved rather than the one that was asked for.
    for shrink in (0.75, 0.55, 0.40, 0.25):
        mask, clearance = swept_exclusion(conflicts, horizon_hours, shrink)
        mask = _protect_endpoints(mask, start_rc, goal_rc)
        try:
            cost = build_cost_grid(
                sic, land_mask, valid_mask, vessel, profile,
                berg_positions=berg_positions, berg_sizes_km=berg_sizes_km,
                berg_probability=berg_probability,
                berg_block_probability=berg_block_probability,
                hard_exclusion=mask, escape_hours=escape_hours)
            cells = astar.find_path(cost, start_rc, goal_rc).cells
        except astar.NoRouteFound:
            continue

        score = score_route(cells, cost, vessel, has_icebergs=bool(berg_positions))
        waypoints = waypoints_geojson(cells)

        # What berth this track actually gives, measured rather than assumed.
        track = np.asarray(waypoints)
        achieved = min(
            (float(np.min(haversine_km(lon, lat, track[:, 0], track[:, 1])))
             for c in conflicts
             for lon, lat, _ in _berg_envelope_points(c, horizon_hours)),
            default=0.0)

        log.info("No fully clear route; returning widest berth of %.0f km",
                 achieved)
        return AvoidanceResult(
            found=False, cells=cells, waypoints=waypoints, score=score,
            avoided_ids=target_ids, residual_ids=target_ids,
            clearance_km=clearance, attempts=max_attempts,
            excluded_cells=int(mask.sum()), partial=True, achieved_km=achieved,
            reason=(f"No route keeps fully clear of "
                    f"{', '.join(target_ids)} today. The widest berth "
                    f"available is {achieved:.0f} km, and this is that route. "
                    f"It has not been verified clear and should be treated as "
                    f"the least bad option rather than a safe one."))

    return AvoidanceResult(
        found=False, cells=None, waypoints=None, score=None,
        avoided_ids=target_ids, residual_ids=target_ids,
        clearance_km=0.0, attempts=max_attempts, excluded_cells=0,
        reason=(last_reason or "No clear route was found.")
        + " No route exists around these bergs at any standoff, so the "
          "obstruction is the coast or the ice rather than the bergs.")
