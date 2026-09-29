"""The counterfactual a fuel saving is measured against.

"This route saves you 4 tonnes" is meaningless until you say *against what*.
This module fixes that alternative, and it deliberately fixes it the same way
`scripts/fuel_study.py` already does, so the figure on the console and the
figure in the study are the same quantity computed by the same method rather
than two numbers that happen to share a name.

THE BASELINE IS A ROUTE A SHIP COULD ACTUALLY SAIL
--------------------------------------------------
It is planned on the day-of-year sea-ice CLIMATOLOGY: where the ice usually
is on this date, which is what a master had to work from before skilful
short-range ice forecasts existed. It is then SAILED INTO, and scored
against, the field that actually verified. Where climatology and reality
disagree, the ship pays for it - in fuel, in time, and sometimes in being
somewhere its hull cannot go.

Crucially it runs through the same A*, the same land mask, the same land
buffer and the same ice-class limit as every other route here. It therefore
cannot cross land and cannot enter ice the hull is not rated for. It is a
longer, more conservative, entirely navigable passage of the kind that is
actually sailed today - which is the only baseline worth beating.

WHAT IS NOT USED
----------------
The ice-blind shortest path - uniform cost, minimise distance - is a
strawman. It will happily drive a hull through nine-tenths ice when open
water lies two hundred kilometres north, which no competent navigator would
do, and quoting a saving against it would flatter this system with a
comparison against a route nobody would sail. `fuel_study.py` computes it
only to bracket the range and says so; the console does not show it at all.

BESETMENT IS NOT A FUEL NUMBER
------------------------------
If the climatology-planned track crosses a cell whose ACTUAL concentration is
above the hull's rated limit, the ship could not have proceeded independently
there. The honest outcome is escort, delay or entrapment, none of which a
fuel curve represents. Those cells are counted and reported separately, and
the fuel figure is flagged as a floor rather than quietly presented as the
cost of the passage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from polaris.grid import get_grid
from polaris.logging_conf import get_logger
from polaris.routing import astar
from polaris.routing.ice_cost import build_cost_grid
from polaris.routing.scoring import RouteScore, score_route, waypoints_geojson
from polaris.routing.vessels import VesselProfile, co2_tonnes

log = get_logger(__name__)


@dataclass
class Baseline:
    """The climatology-planned passage, scored on the field that verified."""

    available: bool
    waypoints: list[list[float]] | None
    score: RouteScore | None
    # Cells on this track the hull could not actually have entered on the day.
    beset_cells: int
    reason: str

    def as_dict(self) -> dict:
        out = {
            "available": self.available,
            "waypoints": self.waypoints,
            "beset_cells": self.beset_cells,
            "reason": self.reason,
            "method": ("planned on the 2021-2022 day-of-year climatology "
                       "(the training years), "
                       "scored on the field that verified"),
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


def plan_baseline(
    *,
    climatology: np.ndarray,
    actual: np.ndarray,
    land_mask: np.ndarray,
    valid_mask: np.ndarray,
    vessel: VesselProfile,
    origin: tuple[float, float],
    destination: tuple[float, float],
) -> Baseline:
    """Plan on climatology, score on `actual`.

    Returns an unavailable Baseline rather than raising when no
    climatology-planned route exists: the saving is a nice-to-have on a
    passage, and failing to produce one must never cost the navigator the
    passage itself.
    """
    grid = get_grid()
    start_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*origin))
    goal_rc = tuple(int(v) for v in grid.lonlat_to_rowcol(*destination))

    try:
        clim_cost = build_cost_grid(climatology, land_mask, valid_mask,
                                    vessel, "BALANCED")
        cells = astar.find_path(clim_cost, start_rc, goal_rc).cells
    except astar.NoRouteFound as exc:
        log.info("Climatology baseline unavailable: %s", exc)
        return Baseline(
            available=False, waypoints=None, score=None, beset_cells=0,
            reason=("On the climatology for this date there is no navigable "
                    "route for this hull at all, so there is no conventional "
                    "passage to measure a saving against. That is itself the "
                    "finding: this leg is only plannable because the forecast "
                    "shows where the ice actually is."))
    except Exception as exc:                     # pragma: no cover - defensive
        log.warning("Climatology baseline failed: %s", exc)
        return Baseline(False, None, None, 0,
                        "The conventional-planning baseline could not be "
                        "computed for this passage.")

    # Score the climatology-planned track on the field that verified. The
    # ship sails the plan it made, not the plan it wishes it had made.
    actual_cost = build_cost_grid(actual, land_mask, valid_mask, vessel,
                                  "BALANCED")
    beset = int(sum(1 for rc in cells if actual_cost.blocked[rc]))
    score = score_route(cells, actual_cost, vessel, has_icebergs=False)

    if beset:
        reason = (f"Planned on climatology and sailed into the field that "
                  f"verified. {beset} cell(s) of this track turned out to be "
                  f"above this hull's rated limit on the day, so its fuel "
                  f"figure is a floor: the real outcome there is escort, "
                  f"delay or besetment, which no fuel curve represents.")
    else:
        reason = ("Planned on climatology and sailed into the field that "
                  "verified. The whole track stayed inside this hull's rated "
                  "limit.")

    return Baseline(available=True, waypoints=waypoints_geojson(cells),
                    score=score, beset_cells=beset, reason=reason)


def saving_against(baseline: Baseline, fuel_tonnes: float,
                   duration_hours: float) -> dict:
    """What one planned option saves against the conventional passage.

    Returned per option so the console can label each corridor the way a
    driver expects to be told about an alternate route: what it costs you and
    what it buys you, in the units you care about.
    """
    if not baseline.available or baseline.score is None:
        return {"available": False}

    base_fuel = baseline.score.fuel_tonnes
    base_hours = baseline.score.duration_hours
    saved_t = base_fuel - fuel_tonnes
    saved_h = base_hours - duration_hours

    return {
        "available": True,
        "baseline_fuel_tonnes": round(base_fuel, 3),
        "baseline_hours": round(base_hours, 2),
        "baseline_distance_km": round(baseline.score.distance_km, 2),
        "fuel_saved_tonnes": round(saved_t, 3),
        "fuel_saved_pct": (round(100.0 * saved_t / base_fuel, 1)
                           if base_fuel > 1e-9 else 0.0),
        # CO2 is proportional to fuel, so its saving in per cent is the same.
        "baseline_co2_tonnes": round(co2_tonnes(base_fuel), 3),
        "co2_saved_tonnes": round(co2_tonnes(saved_t), 3),
        "hours_saved": round(saved_h, 2),
        "beset_cells_avoided": baseline.beset_cells,
        "fuel_figure_is_floor": baseline.beset_cells > 0,
    }
