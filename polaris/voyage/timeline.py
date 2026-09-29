"""A route as positions in time.

A route from the planner is a list of scored segments, each carrying how long
the hull takes to sail it through that ice. Accumulating those durations
turns the line on the chart into a timetable: (P0, 0 h), (P1, 3.1 h), ...,
(destination, 188 h). Every question a voyage monitor asks is a question
about that timetable - where is the ship now, what is still ahead, and when
will she reach each part of it.

The one rule this module enforces for everything built on it: the part of
the voyage already sailed is history and never changes. A replan replaces
only the remainder, from the point where the ship actually is.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from polaris.routing.scoring import HEAVY_ICE_THRESHOLD, risk_band, risk_score
from polaris.routing.vessels import co2_tonnes

EPS_H = 1e-9


@dataclass(frozen=True)
class TimedSegment:
    """One leg of the timetable. Times are hours since departure."""

    from_lat: float
    from_lon: float
    to_lat: float
    to_lon: float
    t0: float
    t1: float
    distance_km: float
    fuel_tonnes: float
    sic: float
    speed_kn: float
    # Distance to the nearest berg's edge the planner costed this leg at.
    # None for a leg no planner scored (the short connector from the ship to
    # the first cell of a replacement).
    iceberg_distance_km: float | None = None

    @property
    def hours(self) -> float:
        return self.t1 - self.t0

    def as_dict(self) -> dict:
        """The scored-segment shape every existing consumer already reads,
        plus the absolute times."""
        d = asdict(self)
        d["hours"] = round(self.hours, 6)
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()}


def _unwrap(lon_from: float, lon_to: float) -> float:
    """`lon_to` shifted by 360 so the step from `lon_from` is the short one.

    An Antarctic passage crosses the antimeridian routinely. Interpolating
    179.6 to -179.6 linearly travels 359.2 degrees the wrong way round and
    puts the ship on the far side of the world for the length of a segment.
    """
    step = lon_to - lon_from
    if step > 180.0:
        return lon_to - 360.0
    if step < -180.0:
        return lon_to + 360.0
    return lon_to


def _wrap(lon: float) -> float:
    return ((lon + 180.0) % 360.0 + 360.0) % 360.0 - 180.0


def _lerp_point(seg: TimedSegment, f: float) -> tuple[float, float]:
    """(lat, lon) a fraction `f` of the way along one segment."""
    to_lon = _unwrap(seg.from_lon, seg.to_lon)
    return (seg.from_lat + f * (seg.to_lat - seg.from_lat),
            _wrap(seg.from_lon + f * (to_lon - seg.from_lon)))


def from_scored_segments(segments: list[dict], t_start: float = 0.0) -> list[TimedSegment]:
    """Turn a planner's scored segments into a timetable starting at `t_start`."""
    out: list[TimedSegment] = []
    t = float(t_start)
    for s in segments:
        hours = float(s.get("hours") or 0.0)
        berg = s.get("iceberg_distance_km")
        berg = float(berg) if berg is not None and math.isfinite(float(berg)) else None
        out.append(TimedSegment(
            from_lat=float(s["from_lat"]), from_lon=float(s["from_lon"]),
            to_lat=float(s["to_lat"]), to_lon=float(s["to_lon"]),
            t0=t, t1=t + hours,
            distance_km=float(s.get("distance_km") or 0.0),
            fuel_tonnes=float(s.get("fuel_tonnes") or 0.0),
            sic=float(s.get("sic") or 0.0),
            speed_kn=float(s.get("speed_kn") or 0.0),
            iceberg_distance_km=berg))
        t += hours
    return out


def start_time(track: list[TimedSegment]) -> float:
    return track[0].t0 if track else 0.0


def end_time(track: list[TimedSegment]) -> float:
    return track[-1].t1 if track else 0.0


def origin(track: list[TimedSegment]) -> tuple[float, float]:
    return (track[0].from_lat, track[0].from_lon)


def destination(track: list[TimedSegment]) -> tuple[float, float]:
    return (track[-1].to_lat, track[-1].to_lon)


def position_at(track: list[TimedSegment], hours: float) -> tuple[float, float]:
    """(lat, lon) of the hull `hours` after departure.

    Before the first segment the hull is at the start; after the last it is
    at the destination. It never extrapolates.
    """
    if not track:
        raise ValueError("an empty track has no position")
    if hours <= track[0].t0:
        return origin(track)
    for seg in track:
        if hours <= seg.t1:
            span = seg.hours
            f = 0.0 if span <= EPS_H else (hours - seg.t0) / span
            return _lerp_point(seg, min(max(f, 0.0), 1.0))
    return destination(track)


def split_at(track: list[TimedSegment], hours: float
             ) -> tuple[list[TimedSegment], tuple[float, float], list[TimedSegment]]:
    """(history, position, remainder) at `hours` after departure.

    The segment the hull is on is cut at its current position; distance and
    fuel are prorated by time, which is exact because speed is constant
    along a segment. History and remainder share the cut point exactly, so
    rejoining them never leaves a gap or a jump.
    """
    if not track:
        raise ValueError("an empty track cannot be split")
    here = position_at(track, hours)
    if hours <= track[0].t0 + EPS_H:
        return [], here, list(track)
    if hours >= track[-1].t1 - EPS_H:
        return list(track), here, []

    history: list[TimedSegment] = []
    remainder: list[TimedSegment] = []
    for seg in track:
        if seg.t1 <= hours + EPS_H:
            history.append(seg)
        elif seg.t0 >= hours - EPS_H:
            remainder.append(seg)
        else:
            f = (hours - seg.t0) / seg.hours
            history.append(TimedSegment(
                seg.from_lat, seg.from_lon, here[0], here[1], seg.t0, hours,
                seg.distance_km * f, seg.fuel_tonnes * f, seg.sic, seg.speed_kn,
                seg.iceberg_distance_km))
            remainder.append(TimedSegment(
                here[0], here[1], seg.to_lat, seg.to_lon, hours, seg.t1,
                seg.distance_km * (1 - f), seg.fuel_tonnes * (1 - f),
                seg.sic, seg.speed_kn, seg.iceberg_distance_km))
    return history, here, remainder


def join(history: list[TimedSegment], remainder: list[TimedSegment]) -> list[TimedSegment]:
    """History followed by a remainder that starts where history ends."""
    return list(history) + list(remainder)


def totals(track: list[TimedSegment]) -> dict:
    return {
        "distance_km": round(sum(s.distance_km for s in track), 3),
        "duration_hours": round(end_time(track) - start_time(track), 3),
        "fuel_tonnes": round(sum(s.fuel_tonnes for s in track), 4),
        "co2_tonnes": round(co2_tonnes(sum(s.fuel_tonnes for s in track)), 4),
        "max_sic": round(max((s.sic for s in track), default=0.0), 4),
    }


def score(track: list[TimedSegment], vessel) -> dict:
    """The whole track's risk and ice statistics, as a planned route has them.

    The same formula `scoring.score_route` applies to a planned route, over
    every leg of this one: after a reroute that is the part already sailed
    and the replacement, so the numbers describe the route actually being
    followed rather than the one it replaced.
    """
    total_km = sum(s.distance_km for s in track)
    hours = end_time(track) - start_time(track)
    peak = max((s.sic for s in track), default=0.0)
    mean = sum(s.sic * s.distance_km for s in track) / max(total_km, 1e-9)
    heavy = sum(s.distance_km for s in track if s.sic >= HEAVY_ICE_THRESHOLD)
    bergs = [s.iceberg_distance_km for s in track if s.iceberg_distance_km is not None]
    closest = min(bergs) if bergs else math.inf
    risk, breakdown = risk_score(peak, mean, heavy, total_km, closest, vessel,
                                 bool(bergs))
    return {
        "risk_score": round(risk, 1),
        "risk_band": risk_band(risk),
        "max_sic": round(peak, 4),
        "mean_sic": round(mean, 4),
        "heavy_ice_km": round(heavy, 2),
        "closest_iceberg_km": round(closest, 2) if bergs else None,
        "mean_speed_kn": round(total_km / max(hours, 1e-9) / 1.852, 2),
        "risk_breakdown": {k: round(v, 2) for k, v in breakdown.items()},
    }
