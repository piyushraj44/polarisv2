"""Build the traversal-cost grid the router searches.

The router needs one scalar cost per cell. Three quantities a navigator cares
about - time, fuel and risk - are combined into a dimensionless cost density
(cost per kilometre) by normalising each against its open-water value:

    time_term = 1 / speed_factor(SIC)                   1.0 in open water
    fuel_term = power_factor(SIC) / speed_factor(SIC)   1.0 in open water
    risk_term = 1 + ice_risk + iceberg_risk             1.0 in open water
              + escape_risk                             (0 in open water)

    cost_density = w_time * time_term
                 + w_fuel * fuel_term
                 + w_risk * risk_term

With weights summing to 1, cost density is exactly 1.0 in ideal open water and
rises from there. That is what makes the A* heuristic admissible: the cheapest
any kilometre can possibly be is 1.0 units, so `great_circle_km * 1.0` never
overestimates the true remaining cost.

`escape_risk` is the price of a long way back to the open sea on the day
the ship would be there (`polaris.routing.escape`). It is zero in open
water, so the heuristic argument below is unchanged.

Hard blocks, which no weighting can override:
  * land, and a one-cell coastal buffer,
  * concentration above the vessel's ice-class limit,
  * cells inside an iceberg's exclusion radius,
  * cells outside the analysis domain.

Not implemented, and stated as a limitation rather than faked: bathymetric
grounding checks. That needs GEBCO, which is a multi-gigabyte download outside
this prototype's scope. The coastal buffer is a conservative stand-in;
`bathymetry` is left as an explicit hook in `build_cost_grid`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from polaris.config import settings
from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.routing.vessels import VesselProfile

log = get_logger(__name__)

BLOCKED = np.inf

# Weight profiles. Each sums to 1.0, which keeps the heuristic admissible.
WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "SAFETY_FIRST": {"risk": 0.70, "fuel": 0.20, "time": 0.10},
    "BALANCED":     {"risk": 0.40, "fuel": 0.30, "time": 0.30},
    "SPEED_FIRST":  {"risk": 0.20, "fuel": 0.20, "time": 0.60},
}

LAND_BUFFER_CELLS = 1


@dataclass
class CostGrid:
    """Cost density per cell plus the masks and fields used to explain it."""

    density: np.ndarray        # (ny, nx), np.inf where blocked
    blocked: np.ndarray        # (ny, nx) bool
    sic: np.ndarray            # (ny, nx) concentration used
    hours_per_km: np.ndarray
    tonnes_per_km: np.ndarray
    risk: np.ndarray           # 0..1 risk contribution, pre-weighting
    iceberg_distance_km: np.ndarray
    profile: str
    weights: dict[str, float]

    @property
    def min_density(self) -> float:
        """Cheapest achievable cost per km. The A* heuristic scale."""
        finite = self.density[np.isfinite(self.density)]
        return float(finite.min()) if finite.size else 1.0

    def navigable_fraction(self) -> float:
        return float(1.0 - self.blocked.mean())


def dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Grow a boolean mask by `iterations` cells in the 8-connected sense."""
    out = mask.copy()
    for _ in range(max(iterations, 0)):
        padded = np.pad(out, 1, mode="edge")
        grown = np.zeros_like(out)
        for dr in (0, 1, 2):
            for dc in (0, 1, 2):
                grown |= padded[dr:dr + out.shape[0], dc:dc + out.shape[1]]
        out = grown
    return out


def iceberg_distance_field(
    berg_positions: list[tuple[float, float]], max_km: float = 400.0,
    berg_radii_km: list[float] | None = None,
) -> np.ndarray:
    """Distance from every cell to the nearest iceberg's EDGE, in km.

    Capped at `max_km`; beyond that the penalty is zero anyway, and capping
    keeps the computation to a bounded neighbourhood per berg rather than a
    full hemisphere distance transform per berg.

    `berg_radii_km` is each berg's own half-length. Without it a berg is a
    point, and that is wrong in a way that matters: the tracked catalogue
    runs from two-kilometre growlers to A23A at 104 km, and treating the
    latter as a dot puts the entire exclusion zone INSIDE the berg. A hull
    told to stay 21 km from the centre of a 104 km berg is being routed
    through it. Distances here are therefore measured from the edge - the
    berg's own footprint is subtracted before any standoff is applied - so a
    standoff means the same thing whatever the berg's size.
    """
    grid = get_grid()
    lat, lon = grid.lat_lon
    out = np.full(grid.shape, max_km, dtype=np.float32)
    if not berg_positions:
        return out

    radii = list(berg_radii_km or [])
    if len(radii) < len(berg_positions):
        radii += [0.0] * (len(berg_positions) - len(radii))

    reach_cells = int(np.ceil(max_km * 1000.0 / grid.cell_size_m)) + 1
    for (blon, blat), radius in zip(berg_positions, radii):
        r, c = grid.lonlat_to_rowcol(blon, blat)
        r, c = int(r), int(c)
        r0, r1 = max(r - reach_cells, 0), min(r + reach_cells + 1, grid.ny)
        c0, c1 = max(c - reach_cells, 0), min(c + reach_cells + 1, grid.nx)
        sub_lat = lat[r0:r1, c0:c1]
        sub_lon = lon[r0:r1, c0:c1]
        d = haversine_km(blon, blat, sub_lon, sub_lat).astype(np.float32)
        if radius > 0.0:
            # Distance to the ice, not to the pin on the chart.
            d = np.maximum(d - np.float32(radius), np.float32(0.0))
        np.minimum(out[r0:r1, c0:c1], d, out=out[r0:r1, c0:c1])
    return out


def build_cost_grid(
    sic: np.ndarray,
    land_mask: np.ndarray,
    valid_mask: np.ndarray,
    vessel: VesselProfile,
    profile: str = "BALANCED",
    berg_positions: list[tuple[float, float]] | None = None,
    berg_radius_km: float | None = None,
    berg_sizes_km: list[float] | None = None,
    bathymetry: np.ndarray | None = None,
    berg_probability: np.ndarray | None = None,
    berg_block_probability: float | None = None,
    hard_exclusion: np.ndarray | None = None,
    escape_hours: np.ndarray | None = None,
) -> CostGrid:
    """Assemble the cost grid for one forecast day and one vessel.

    `berg_probability` is the Bayesian posterior hazard field from
    `polaris.ml.drift.bayes`: per cell, the probability an iceberg physically
    occupies it. When supplied it replaces the fixed-radius treatment
    entirely, and the exclusion zone becomes a stated risk tolerance
    (`berg_block_probability`) rather than a distance someone picked. The
    geometric path is kept for callers with no posterior, and for the
    before/after comparison.

    `hard_exclusion` is a boolean mask of cells the router may not enter at
    all, whatever the ice says. The ordinary berg treatments above are soft:
    the posterior raises the cost of a cell and only blocks it once the
    probability crosses a tolerance, and the geometric fallback blocks only
    the innermost 35% of the exclusion radius. Both are the right behaviour
    for planning, because a berg somewhere near the corridor should bend a
    route rather than forbid one. Neither is strong enough to honour an
    instruction to keep clear of one NAMED berg entirely, which is what a
    master asks for after seeing a breach warning. That instruction needs a
    mask that cannot be traded off against fuel or time at any weighting, and
    this is it. See `polaris.routing.avoidance`.

    `escape_hours` is each cell's retreat time to the open sea on the lead
    the ship would reach it (`escape.projected_retreat`). It is priced into
    the risk term, never blocked on: a long way back bends a route, it does
    not forbid one.
    """
    if profile not in WEIGHT_PROFILES:
        raise ValueError(f"unknown routing profile {profile!r}; "
                         f"expected one of {sorted(WEIGHT_PROFILES)}")
    weights = WEIGHT_PROFILES[profile]

    base = _cost_base(sic, land_mask, valid_mask, vessel, berg_positions,
                      berg_radius_km, bathymetry, berg_probability,
                      berg_block_probability, hard_exclusion, berg_sizes_km,
                      escape_hours)

    # The only profile-dependent step. Everything above it is shared, which
    # is the whole reason it is split out: planning three profiles used to
    # rebuild the same surface three times.
    density = (weights["time"] * base.time_term
               + weights["fuel"] * base.fuel_term
               + weights["risk"] * base.risk_term).astype(np.float32)
    density = np.where(base.blocked, BLOCKED, density)

    cg = CostGrid(
        density=density, blocked=base.blocked, sic=base.sic,
        hours_per_km=base.hours_km, tonnes_per_km=base.tonnes_km,
        risk=base.risk, iceberg_distance_km=base.berg_distance,
        profile=profile, weights=weights,
    )
    log.debug("Cost grid %s: %.1f%% navigable, min density %.3f",
              profile, 100.0 * cg.navigable_fraction(), cg.min_density)
    return cg


@dataclass
class _CostBase:
    """The profile-independent half of a cost grid.

    Split out because the three weight profiles differ ONLY in the final
    weighted sum: the speed and power curves, the risk field, the iceberg
    distance transform and the blocking mask are identical for all three.
    Computing them once per request rather than once per profile is most of
    the cost-grid time, and caching them across requests removes the rest
    when a user replans the same day.
    """

    sic: np.ndarray
    time_term: np.ndarray
    fuel_term: np.ndarray
    risk_term: np.ndarray
    blocked: np.ndarray
    hours_km: np.ndarray
    tonnes_km: np.ndarray
    risk: np.ndarray
    berg_distance: np.ndarray


# Small LRU over the shared half. Keyed on the actual field contents rather
# than on a date, so a caller that mutates a field cannot silently be served
# a stale surface.
_BASE_CACHE: "OrderedDict[tuple, _CostBase]" = OrderedDict()
BASE_CACHE_SIZE = 12


def clear_cost_cache() -> None:
    """Drop the cached cost bases. Used by tests and by data reloads."""
    _BASE_CACHE.clear()


def _cost_base(
    sic: np.ndarray,
    land_mask: np.ndarray,
    valid_mask: np.ndarray,
    vessel: VesselProfile,
    berg_positions: list[tuple[float, float]] | None,
    berg_radius_km: float | None,
    bathymetry: np.ndarray | None,
    berg_probability: np.ndarray | None,
    berg_block_probability: float | None,
    hard_exclusion: np.ndarray | None = None,
    berg_sizes_km: list[float] | None = None,
    escape_hours: np.ndarray | None = None,
) -> _CostBase:
    berg_radius_km = (settings.iceberg_penalty_radius_km
                      if berg_radius_km is None else berg_radius_km)
    bergs = tuple(berg_positions or ())

    key = (
        hash(np.ascontiguousarray(sic).tobytes()),
        hash(np.ascontiguousarray(land_mask).tobytes()),
        hash(np.ascontiguousarray(valid_mask).tobytes()),
        vessel.ice_class, vessel.service_speed_kn, vessel.base_fuel_tph,
        vessel.draft_m,
        # max_sic is normally implied by ice_class, but a relaxed hull
        # overrides it while keeping the class. Without it in the key, a
        # relaxed plan and a real one collide in this cache and one of them
        # silently gets the other's blocking mask.
        round(float(vessel.max_sic), 4),
        bergs, round(berg_radius_km, 4),
        None if bathymetry is None else hash(np.ascontiguousarray(bathymetry).tobytes()),
        None if berg_probability is None
        else hash(np.ascontiguousarray(berg_probability).tobytes()),
        berg_block_probability,
        None if hard_exclusion is None
        else hash(np.ascontiguousarray(hard_exclusion).tobytes()),
        tuple(round(float(r), 3) for r in (berg_sizes_km or ())),
        None if escape_hours is None
        else hash(np.ascontiguousarray(escape_hours).tobytes()),
    )
    hit = _BASE_CACHE.get(key)
    if hit is not None:
        _BASE_CACHE.move_to_end(key)
        return hit

    sic = np.clip(np.nan_to_num(sic, nan=1.0), 0.0, 1.0).astype(np.float32)

    speed_factor = vessel.speed_factor(sic)
    power_factor = vessel.power_factor(sic)
    hours_km = 1.0 / (vessel.service_speed_kmh * speed_factor)
    tonnes_km = vessel.base_fuel_tph * power_factor * hours_km

    time_term = 1.0 / speed_factor
    fuel_term = power_factor / speed_factor

    # Ice risk: negligible in open water, sharply superlinear as the class
    # limit nears.
    #
    # The cubic exponent and the factor of 8 are not arbitrary. Time and fuel
    # are both monotonic in concentration too, so if risk grew at a similar
    # rate the three weight profiles would just rescale the same surface and
    # A* would return the identical path under all of them - which is exactly
    # what a quadratic risk term produced in testing. Risk has to grow
    # markedly faster than time and fuel for "avoid the ice" to be a
    # materially different instruction from "get there quickly", and it should:
    # doubling concentration near a hull's rated limit is far worse than
    # doubling the fuel bill. At 90% of the limit this makes a cell cost about
    # 50% more under SAFETY_FIRST than under SPEED_FIRST, which is enough to
    # buy a real detour where one exists.
    ratio = np.clip(sic / max(vessel.max_sic, 1e-6), 0.0, 1.0)
    ice_risk = 8.0 * ratio ** 3

    # Half-length: the berg's own radius on the chart. Without it the
    # standoff is measured from a pin rather than from the ice.
    berg_radii = [max(float(v), 0.0) / 2.0 for v in (berg_sizes_km or ())]
    berg_distance = iceberg_distance_field(bergs, berg_radii_km=berg_radii)
    if berg_probability is not None:
        # Expected risk under the posterior. Open water has probability 0, so
        # the density there is still exactly 1.0 and the A* heuristic stays
        # admissible on the same argument as before.
        berg_hazard = np.clip(np.nan_to_num(berg_probability, nan=0.0), 0.0, 1.0)
        berg_risk = 4.0 * berg_hazard.astype(np.float32)
    else:
        # Linear ramp from 0 at the exclusion radius to a full penalty at the berg.
        berg_hazard = None
        berg_risk = 4.0 * np.clip(
            1.0 - berg_distance / max(berg_radius_km, 1e-6), 0.0, 1.0)

    risk_term = 1.0 + ice_risk + berg_risk
    if escape_hours is not None:
        from polaris.routing.escape import escape_cost
        risk_term = risk_term + escape_cost(escape_hours)

    blocked = np.zeros(sic.shape, dtype=bool)
    blocked |= dilate(land_mask, LAND_BUFFER_CELLS)
    blocked |= ~valid_mask
    blocked |= ~vessel.can_transit(sic)
    if berg_hazard is not None:
        threshold = (settings.iceberg_block_probability
                     if berg_block_probability is None else berg_block_probability)
        blocked |= berg_hazard >= threshold
    else:
        blocked |= berg_distance < (berg_radius_km * 0.35)
    if bathymetry is not None:
        blocked |= bathymetry < (vessel.draft_m + 5.0)
    if hard_exclusion is not None:
        blocked |= np.asarray(hard_exclusion, dtype=bool)

    base = _CostBase(
        sic=sic, time_term=time_term, fuel_term=fuel_term,
        risk_term=risk_term, blocked=blocked,
        hours_km=hours_km.astype(np.float32),
        tonnes_km=tonnes_km.astype(np.float32),
        risk=np.clip((ice_risk + berg_risk) / 12.0, 0.0, 1.0).astype(np.float32),
        berg_distance=berg_distance,
    )
    # These arrays are handed to every CostGrid built from this base, so a
    # caller mutating one in place would silently corrupt later routes. Make
    # that raise instead. `density` is rebuilt per profile and stays writable.
    for arr in (base.sic, base.time_term, base.fuel_term, base.risk_term,
                base.blocked, base.hours_km, base.tonnes_km, base.risk,
                base.berg_distance):
        arr.flags.writeable = False
    _BASE_CACHE[key] = base
    while len(_BASE_CACHE) > BASE_CACHE_SIZE:
        _BASE_CACHE.popitem(last=False)
    return base
