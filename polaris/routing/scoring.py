"""Score a route: distance, duration, fuel, risk, and per-segment detail.

Every figure here is a parametric estimate derived from the vessel model in
`vessels.py`, not a certified calculation, and the API labels it as such.

The risk score is a 0-100 composite of four things a navigator would actually
weigh, listed with their weights so the number can be argued with rather than
just accepted:

    40%  peak concentration encountered, relative to the ice-class limit
    25%  share of the passage spent above 60% concentration
    20%  closest approach to a forecast iceberg position
    15%  mean concentration along the track

A score is only comparable between routes computed for the same vessel on the
same day, and the API says so.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from polaris.config import settings
from polaris.grid import get_grid, haversine_km
from polaris.routing.ice_cost import CostGrid
from polaris.routing.vessels import VesselProfile

HEAVY_ICE_THRESHOLD = 0.60

RISK_WEIGHTS = {
    "peak_concentration": 0.40,
    "heavy_ice_share": 0.25,
    "iceberg_proximity": 0.20,
    "mean_concentration": 0.15,
}


@dataclass
class Segment:
    from_lat: float
    from_lon: float
    to_lat: float
    to_lon: float
    distance_km: float
    sic: float
    speed_kn: float
    hours: float
    fuel_tonnes: float
    iceberg_distance_km: float

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


@dataclass
class RouteScore:
    distance_km: float
    duration_hours: float
    fuel_tonnes: float
    risk_score: float
    max_sic: float
    mean_sic: float
    heavy_ice_km: float
    closest_iceberg_km: float | None
    mean_speed_kn: float
    risk_breakdown: dict[str, float]
    segments: list[Segment]

    def as_dict(self, include_segments: bool = True) -> dict:
        out = {
            "distance_km": round(self.distance_km, 2),
            "duration_hours": round(self.duration_hours, 2),
            "fuel_tonnes": round(self.fuel_tonnes, 3),
            "risk_score": round(self.risk_score, 1),
            "max_sic": round(self.max_sic, 4),
            "mean_sic": round(self.mean_sic, 4),
            "heavy_ice_km": round(self.heavy_ice_km, 2),
            "closest_iceberg_km": (round(self.closest_iceberg_km, 2)
                                   if self.closest_iceberg_km is not None else None),
            "mean_speed_kn": round(self.mean_speed_kn, 2),
            "risk_breakdown": {k: round(v, 2) for k, v in self.risk_breakdown.items()},
        }
        if include_segments:
            out["segments"] = [s.as_dict() for s in self.segments]
        return out


def score_route(
    cells: list[tuple[int, int]],
    cost: CostGrid,
    vessel: VesselProfile,
    has_icebergs: bool = True,
) -> RouteScore:
    """Walk the cell path and accumulate the operational numbers."""
    grid = get_grid()
    if len(cells) < 2:
        raise ValueError("A route needs at least two cells.")

    lons, lats = grid.rowcol_to_lonlat(
        np.array([c[0] for c in cells]), np.array([c[1] for c in cells]))

    segments: list[Segment] = []
    total_km = total_hours = total_fuel = heavy_km = 0.0
    sic_weighted = 0.0
    peak_sic = 0.0
    closest_berg = np.inf

    for i in range(len(cells) - 1):
        a, b = cells[i], cells[i + 1]
        seg_km = float(haversine_km(lons[i], lats[i], lons[i + 1], lats[i + 1]))
        if seg_km <= 0.0:
            continue

        # Use the harsher of the two endpoints: a route is limited by the worst
        # cell it passes through, not the average.
        sic = float(max(cost.sic[a], cost.sic[b]))
        berg_km = float(min(cost.iceberg_distance_km[a], cost.iceberg_distance_km[b]))

        hours = seg_km * float(vessel.hours_per_km(sic))
        fuel = seg_km * float(vessel.tonnes_per_km(sic))
        speed_kn = seg_km / max(hours, 1e-9) / 1.852

        segments.append(Segment(
            from_lat=float(lats[i]), from_lon=float(lons[i]),
            to_lat=float(lats[i + 1]), to_lon=float(lons[i + 1]),
            distance_km=seg_km, sic=sic, speed_kn=speed_kn,
            hours=hours, fuel_tonnes=fuel, iceberg_distance_km=berg_km,
        ))

        total_km += seg_km
        total_hours += hours
        total_fuel += fuel
        sic_weighted += sic * seg_km
        peak_sic = max(peak_sic, sic)
        closest_berg = min(closest_berg, berg_km)
        if sic >= HEAVY_ICE_THRESHOLD:
            heavy_km += seg_km

    mean_sic = sic_weighted / max(total_km, 1e-9)
    risk, breakdown = _risk_score(peak_sic, mean_sic, heavy_km, total_km,
                                  closest_berg, vessel, has_icebergs)

    return RouteScore(
        distance_km=total_km, duration_hours=total_hours, fuel_tonnes=total_fuel,
        risk_score=risk, max_sic=peak_sic, mean_sic=mean_sic, heavy_ice_km=heavy_km,
        closest_iceberg_km=(float(closest_berg) if np.isfinite(closest_berg)
                            and has_icebergs else None),
        mean_speed_kn=total_km / max(total_hours, 1e-9) / 1.852,
        risk_breakdown=breakdown, segments=segments,
    )


def risk_score(
    peak_sic: float, mean_sic: float, heavy_km: float, total_km: float,
    closest_berg: float, vessel: VesselProfile, has_icebergs: bool,
) -> tuple[float, dict[str, float]]:
    """The route risk score from a route's ice and berg statistics.

    Public so that a track assembled from more than one plan - a voyage
    rerouted mid-passage is the part already sailed plus the replacement - is
    scored with exactly the formula a planned route is, rather than showing
    the risk of the route it replaced.
    """
    return _risk_score(peak_sic, mean_sic, heavy_km, total_km, closest_berg,
                       vessel, has_icebergs)


def _risk_score(
    peak_sic: float, mean_sic: float, heavy_km: float, total_km: float,
    closest_berg: float, vessel: VesselProfile, has_icebergs: bool,
) -> tuple[float, dict[str, float]]:
    limit = max(vessel.max_sic, 1e-6)

    peak_component = 100.0 * min(peak_sic / limit, 1.0) ** 1.5
    heavy_component = 100.0 * min(heavy_km / max(total_km, 1e-9), 1.0)
    mean_component = 100.0 * min(mean_sic / limit, 1.0)

    if has_icebergs and np.isfinite(closest_berg):
        radius = settings.iceberg_penalty_radius_km
        berg_component = 100.0 * float(np.clip(1.0 - closest_berg / (2.5 * radius), 0.0, 1.0))
    else:
        berg_component = 0.0

    breakdown = {
        "peak_concentration": peak_component,
        "heavy_ice_share": heavy_component,
        "iceberg_proximity": berg_component,
        "mean_concentration": mean_component,
    }
    score = sum(RISK_WEIGHTS[k] * v for k, v in breakdown.items())
    return float(np.clip(score, 0.0, 100.0)), breakdown


def risk_band(score: float) -> str:
    if score < 20:
        return "low"
    if score < 45:
        return "moderate"
    if score < 70:
        return "high"
    return "severe"


def waypoints_geojson(cells: list[tuple[int, int]]) -> list[list[float]]:
    """[[lon, lat], ...] in GeoJSON order, ready for the client."""
    grid = get_grid()
    lons, lats = grid.rowcol_to_lonlat(
        np.array([c[0] for c in cells]), np.array([c[1] for c in cells]))
    return [[round(float(lo), 5), round(float(la), 5)] for lo, la in zip(lons, lats)]
