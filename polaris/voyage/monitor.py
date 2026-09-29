"""Is the route ahead still good, at the times the ship will actually be there?

The planner answered on one day's ice. This module asks the question again
from any point in the voyage, against the forecast AT THE TIME THE HULL
REACHES EACH PART OF THE REMAINING ROUTE. A corridor that is open at T+12 h
may be closed at T+72 h, and a berg forty kilometres off the line today may
be on it by the time the ship arrives.

HARD CONSTRAINTS (a route that breaks one is invalid)
-----------------------------------------------------
  ICE       concentration at the hull's arrival time above the vessel's rated
            limit. The same limit the router blocks on; beyond it the hull
            cannot proceed independently, which is the besetment condition
            this system defines.
  ICEBERG   closest approach inside the berg's own footprint or its 50%
            credible radius - `conflicts._severity` "critical", unchanged.

SOFT THRESHOLDS (the route is legal; the decision is whether to change it)
-------------------------------------------------------------------------
  ICEBERG   inside the safety zone: half-length + r90 + the configured
            standoff ("warning")                                -> replan
            clears the zone by less than half its width
            ("caution")                                         -> watch
  CLOSURE   the Shokalskiy test (`advisory.entrapment_warning`) along the
            route: pack confining with little open water left.
            critical -> replan; warning -> watch
  ICE       concentration within 10% of the hull limit           -> watch
  STRESS    more than 15% of a drifting berg's particle cloud meets
            the ship within its half-length plus the standoff,
            in space and time (`polaris.routing.stress`)         -> replan
  ESCAPE    on the forecast for the hour the hull gets there, no
            water it may enter leads back to the open sea: the
            corridor behind has closed ("ESCAPE CORRIDOR LOST")  -> replan
            the open sea more than a day's steaming away         -> watch
            The destination's own pocket is the final approach and
            is not judged (`polaris.routing.escape`).

WHAT IS NOT JUDGED
------------------
Past the forecast horizon there is no sea-ice field and the drift model
holds each berg at its last forecast position. That stretch is reported as
UNASSESSED, and a berg conflict that only exists past the horizon is capped
at watch: it is an extrapolation, and replanning on an extrapolation would
be steering by a guess.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from polaris.config import settings
from polaris.routing.conflicts import find_conflicts
from polaris.routing.vessels import VesselProfile
from polaris.voyage import timeline as tl

LEVELS = ("clear", "watch", "replan", "invalid")
RANK = {name: i for i, name in enumerate(LEVELS)}

# Concentration within this fraction of the hull's limit is worth watching.
ICE_WATCH_FRACTION = 0.90
# Closure is only tested where there is pack to close.
CLOSURE_MIN_SIC = 0.30
SEVERITY_LEVEL = {"critical": "invalid", "warning": "replan",
                  "caution": "watch", "info": "clear"}


@dataclass
class Finding:
    kind: str            # ICEBERG | ICE | CLOSURE | ESCAPE | STRESS | HORIZON
    level: str           # one of LEVELS
    ref: str             # berg id, or a stable name for the ice finding
    at_hours: float      # when the hull reaches it, hours since departure
    lat: float
    lon: float
    reason: str
    metrics: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str]:
        return (self.kind, self.ref)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["at_hours"] = round(self.at_hours, 2)
        d["lat"] = round(self.lat, 4)
        d["lon"] = round(self.lon, 4)
        return d


@dataclass
class Assessment:
    at_hours: float
    position: tuple[float, float]
    level: str
    findings: list[Finding]
    remaining_km: float
    assessed_km: float
    unassessed_km: float
    min_berg_clearance_km: float | None
    max_sic_ahead: float | None

    @property
    def worst(self) -> Finding | None:
        return self.findings[0] if self.findings else None

    def at_least(self, level: str) -> list[Finding]:
        return [f for f in self.findings if RANK[f.level] >= RANK[level]]

    def as_dict(self) -> dict:
        return {
            "at_hours": round(self.at_hours, 2),
            "position": {"lat": round(self.position[0], 4),
                         "lon": round(self.position[1], 4)},
            "level": self.level,
            "findings": [f.as_dict() for f in self.findings],
            "remaining_km": round(self.remaining_km, 1),
            "assessed_km": round(self.assessed_km, 1),
            "unassessed_km": round(self.unassessed_km, 1),
            "min_berg_clearance_km": (None if self.min_berg_clearance_km is None
                                      else round(self.min_berg_clearance_km, 1)),
            "max_sic_ahead": (None if self.max_sic_ahead is None
                              else round(self.max_sic_ahead, 3)),
            "hazards_projected": sum(1 for f in self.findings
                                     if RANK[f.level] >= RANK["watch"]),
        }


def _iceberg_findings(remainder, hours, fc) -> tuple[list[Finding], float | None]:
    # The berg forecasts belong to the forecast ISSUE and are anchored on its
    # issue day, so the conflict clock runs from there; times are converted
    # back to hours since voyage departure below.
    offset = float(getattr(fc, "offset_hours", 0.0))
    conflicts = find_conflicts(
        [s.as_dict() for s in remainder], getattr(fc, "issued", fc.departure),
        fc.bergs_now, getattr(fc, "service", None), horizon_days=fc.horizon_days,
        max_bergs=8, t0_hours=hours - offset, provider=fc.provider)

    out: list[Finding] = []
    min_clear: float | None = None
    for c in conflicts:
        level = SEVERITY_LEVEL.get(c["severity"], "clear")
        clearance = float(c["cpa_km"]) - float(c["safety_radius_km"])
        beyond = float(c["tcpa_hours"]) > fc.horizon_days * 24.0
        c = {**c, "tcpa_hours": float(c["tcpa_hours"]) + offset}
        reason = c["note"]
        if beyond and RANK[level] > RANK["watch"]:
            level = "watch"
            reason = (f"Projected closest approach falls beyond the "
                      f"{fc.horizon_days}-day forecast, where the berg is held "
                      f"at its last forecast position. Watched, not acted on: "
                      f"it is an extrapolation.")
        if level == "clear":
            continue
        min_clear = clearance if min_clear is None else min(min_clear, clearance)
        out.append(Finding(
            kind="ICEBERG", level=level, ref=c["iceberg_id"],
            at_hours=float(c["tcpa_hours"]),
            lat=float(c["ship_lat"]), lon=float(c["ship_lon"]),
            reason=reason,
            metrics={"cpa_km": round(float(c["cpa_km"]), 1),
                     "safety_radius_km": round(float(c["safety_radius_km"]), 1),
                     "clearance_km": round(clearance, 1),
                     "r50_km": c.get("r50_km"), "r90_km": c.get("r90_km"),
                     "length_km": c.get("length_km"),
                     "is_grounded": c.get("is_grounded"),
                     "bearing_deg": c.get("bearing_deg"),
                     "berg_lat": c.get("berg_lat"), "berg_lon": c.get("berg_lon"),
                     "severity": c["severity"],
                     "beyond_forecast_horizon": beyond}))
    return out, min_clear


def _ice_findings(remainder, hours, fc, vessel) -> tuple[list[Finding], dict]:
    limit = float(vessel.max_sic)
    over: list[tuple[tl.TimedSegment, float]] = []
    tightest: tuple[tl.TimedSegment, float] | None = None
    assessed = unassessed = 0.0
    max_sic: float | None = None

    for seg in remainder:
        sic = fc.sic_at(seg.t1, seg.to_lat, seg.to_lon)
        if sic is None:
            unassessed += seg.distance_km
            continue
        assessed += seg.distance_km
        max_sic = sic if max_sic is None else max(max_sic, sic)
        if sic > limit + 1e-6:
            over.append((seg, sic))
        elif sic >= ICE_WATCH_FRACTION * limit and (tightest is None or sic > tightest[1]):
            tightest = (seg, sic)

    out: list[Finding] = []
    if over:
        first, _ = over[0]
        worst = max(s for _, s in over)
        km = sum(seg.distance_km for seg, _ in over)
        out.append(Finding(
            kind="ICE", level="invalid", ref="above-hull-limit",
            at_hours=first.t1, lat=first.to_lat, lon=first.to_lon,
            reason=(f"The forecast puts {worst:.0%} ice on the route ahead, above "
                    f"this {vessel.ice_class.value} hull's {limit:.0%} limit, "
                    f"over {km:.0f} km starting at T+{first.t1:.0f} h. The hull "
                    f"cannot proceed independently there: that is a besetment "
                    f"condition, not a margin."),
            metrics={"worst_sic": round(worst, 3), "limit": limit,
                     "km_above_limit": round(km, 1), "cells_above_limit": len(over),
                     "lead_day": fc.lead_at(first.t1)}))
    elif tightest is not None:
        seg, sic = tightest
        out.append(Finding(
            kind="ICE", level="watch", ref="near-hull-limit",
            at_hours=seg.t1, lat=seg.to_lat, lon=seg.to_lon,
            reason=(f"Forecast concentration reaches {sic:.0%} at T+{seg.t1:.0f} h, "
                    f"within {100 * (1 - sic / limit):.0f}% of this hull's "
                    f"{limit:.0%} limit. Legal, with little margin."),
            metrics={"sic": round(sic, 3), "limit": limit,
                     "lead_day": fc.lead_at(seg.t1)}))
    return out, {"assessed_km": assessed, "unassessed_km": unassessed,
                 "max_sic": max_sic}


def _closure_findings(remainder, hours, fc) -> list[Finding]:
    from polaris.services.advisory import entrapment_warning

    now = fc.field_at(hours)
    if now is None:
        return []
    worst = None
    for seg in remainder:
        later = fc.field_at(seg.t1)
        if later is None:
            break
        sic = fc.sic_at(seg.t1, seg.to_lat, seg.to_lon)
        if sic is None or sic < CLOSURE_MIN_SIC:
            continue
        item = entrapment_warning(now, later, seg.to_lat, seg.to_lon)
        if item is None:
            continue
        open_fraction = float(item.evidence.get("open_fraction", 1.0))
        rank = (item.severity.value == "critical", -open_fraction)
        if worst is None or rank > worst[0]:
            worst = (rank, seg, item)
    if worst is None:
        return []
    _, seg, item = worst
    level = "replan" if item.severity.value == "critical" else "watch"
    return [Finding(
        kind="CLOSURE", level=level, ref="pack-closure",
        at_hours=seg.t1, lat=seg.to_lat, lon=seg.to_lon,
        reason=item.message,
        metrics={k: v for k, v in item.evidence.items()
                 if k in ("sic_at_position", "local_mean_forecast",
                          "open_fraction", "change", "trigger")})]


def _shared(memo: dict | None, name: str, compute):
    """`compute()`, once per `memo`.

    A check and the voyage snapshot taken at the same hour, on the same
    route and forecast, read the route ahead identically; the engine hands
    both the same `memo` so each reading is worked out once.
    """
    if memo is None:
        return compute()
    if name not in memo:
        memo[name] = compute()
    return memo[name]


def _escape_readings(remainder, fc) -> list[dict]:
    """Each remaining leg as `timeaware.arrival_readings` has it, from `fc`."""
    out = []
    for seg in remainder:
        k = fc.lead_at(seg.t1)
        out.append({"at_hours": seg.t1, "lead_day": k, "lat": seg.to_lat,
                    "lon": seg.to_lon, "distance_km": seg.distance_km})
    return out


def escape_ahead(track: list[tl.TimedSegment], hours: float, fc,
                 vessel: VesselProfile, memo: dict | None = None) -> dict:
    """The way back to the open sea along the route ahead, at arrival times."""
    from polaris.routing import escape as esc

    def compute():
        _, _, remainder = tl.split_at(track, hours)
        dest = tl.destination(track)
        return esc.route_escape(_escape_readings(remainder, fc), fc._fields,
                                fc.land_mask, fc.valid_mask, vessel, (dest[1], dest[0]),
                                fc.grounded_footprint())
    return _shared(memo, "escape", compute)


def ice_risk_ahead(track: list[tl.TimedSegment], hours: float, fc,
                   vessel: VesselProfile, memo: dict | None = None) -> dict:
    """The calibrated chance of ice above the limit along the route ahead.

    Each remaining leg is read as `fc.sic_at` reads it - the field for its
    arrival time, its end cell, NaN as full ice - with the ensemble spread at
    the same cell and lead.
    """
    return _shared(memo, "ice_risk", lambda: _ice_risk_ahead(track, hours, fc, vessel))


def _ice_risk_ahead(track, hours, fc, vessel) -> dict:
    import numpy as np

    from polaris.grid import get_grid
    from polaris.routing import ice_risk as ir

    _, _, remainder = tl.split_at(track, hours)
    spread = fc.spread_fields() if hasattr(fc, "spread_fields") else None
    readings = []
    if remainder:
        rows, cols = get_grid().lonlat_to_rowcol(
            np.array([s.to_lon for s in remainder], dtype=float),
            np.array([s.to_lat for s in remainder], dtype=float))
        for seg, r, c in zip(remainder, rows, cols):
            k = fc.lead_at(seg.t1)
            field = None if k is None else fc._fields[k]
            sic = None if field is None else float(np.nan_to_num(field[int(r), int(c)], nan=1.0))
            readings.append({"at_hours": seg.t1, "lead_day": k, "lat": seg.to_lat,
                             "lon": seg.to_lon, "distance_km": seg.distance_km, "sic": sic,
                             "spread": (float(spread[k][int(r), int(c)])
                                        if spread and k in spread else None)})
    return ir.route_risk(readings, float(vessel.max_sic), ir.load(fc.model_version),
                         getattr(fc, "issued", None))


def stress_ahead(track: list[tl.TimedSegment], hours: float, fc,
                 memo: dict | None = None) -> dict:
    """The particle stress test on the route ahead, against THIS issue's bergs."""
    return _shared(memo, "stress", lambda: _stress_ahead(track, hours, fc))


def _stress_ahead(track, hours, fc) -> dict:
    from polaris.routing.stress import route_stress

    _, _, remainder = tl.split_at(track, hours)
    service = getattr(fc, "service", None)
    if not remainder or service is None:
        return route_stress([], getattr(fc, "issued", fc.departure), [], service)
    offset = float(getattr(fc, "offset_hours", 0.0))
    return route_stress([s.as_dict() for s in remainder], fc.issued, fc.bergs_now,
                        service, horizon_days=fc.horizon_days, t0_hours=hours - offset)


def _stress_findings(track, hours, fc, memo=None) -> list[Finding]:
    from polaris.routing.stress import FRAGILITY_ALERT

    s = stress_ahead(track, hours, fc, memo)
    out = []
    offset = float(getattr(fc, "offset_hours", 0.0))
    for b in s["bergs"]:
        if b.get("p") is None or b["p"] <= FRAGILITY_ALERT or b.get("at_hours") is None:
            continue
        out.append(Finding(
            kind="STRESS", level="replan", ref=b["iceberg_id"],
            at_hours=float(b["at_hours"]) + offset, lat=b["lat"], lon=b["lon"],
            reason=(f"Stress test: {b['p']:.0%} of {b['iceberg_id']}'s forecast particle "
                    f"cloud meets the ship within its half-length plus the standoff, "
                    f"above the {FRAGILITY_ALERT:.0%} this monitor replans on."),
            metrics={"share": b["p"], "median_cpa_km": b.get("median_cpa_km"),
                     "half_length_km": b["half_length_km"]}))
    return out


def _escape_findings(track, hours, fc, vessel, memo=None) -> list[Finding]:
    s = escape_ahead(track, hours, fc, vessel, memo)
    if s["cut_off"]:
        p = s["first_cut_off"]
        return [Finding(
            kind="ESCAPE", level="replan", ref="corridor-lost",
            at_hours=p["at_hours"], lat=p["lat"], lon=p["lon"],
            reason=(f"Escape corridor lost: on the forecast for T+{p['at_hours']:.0f} h "
                    f"no water this hull may enter leads from the route back to "
                    f"the open sea. {s['cut_off_km']:.0f} km of the route ahead is "
                    f"cut off, not counting the final approach."),
            metrics={"cut_off_km": s["cut_off_km"], "lead_day": p["lead_day"],
                     "final_approach_km": s["final_approach_km"]})]
    if s["longest_hours"] is not None and s["longest_hours"] >= s["cap_hours"]:
        p = s["longest"]
        return [Finding(
            kind="ESCAPE", level="watch", ref="long-retreat",
            at_hours=p["at_hours"], lat=p["lat"], lon=p["lon"],
            reason=(f"At T+{p['at_hours']:.0f} h the open sea is "
                    f"{s['longest_hours']:.0f} h away at this hull's speed in that "
                    f"ice, more than a day's steaming. Legal, with a long way back."),
            metrics={"longest_hours": s["longest_hours"],
                     "km_beyond_a_day": s["km_beyond_a_day"],
                     "lead_day": p["lead_day"]})]
    return []


def assess(track: list[tl.TimedSegment], hours: float, fc,
           vessel: VesselProfile, memo: dict | None = None) -> Assessment:
    """The remaining route, judged at the times the hull will reach it.

    `memo`, if given, keeps the route-ahead readings (see `_shared`) for a
    snapshot taken at the same hour on the same route and forecast."""
    _, here, remainder = tl.split_at(track, hours)
    remaining_km = sum(s.distance_km for s in remainder)
    if not remainder:
        return Assessment(hours, here, "clear", [], 0.0, 0.0, 0.0, None, None)

    bergs, min_clear = _iceberg_findings(remainder, hours, fc)
    ice, extent = _ice_findings(remainder, hours, fc, vessel)
    closure = _closure_findings(remainder, hours, fc)
    escape = _escape_findings(track, hours, fc, vessel, memo)
    stress = _stress_findings(track, hours, fc, memo)
    findings = bergs + ice + closure + escape + stress

    if extent["unassessed_km"] > 0.5:
        findings.append(Finding(
            kind="HORIZON", level="clear", ref="forecast-horizon",
            at_hours=fc.horizon_hours, lat=here[0], lon=here[1],
            reason=(f"{extent['unassessed_km']:.0f} km of the remaining route lies "
                    f"beyond the {fc.horizon_days}-day forecast. It is unassessed, "
                    f"not assumed clear."),
            metrics={"unassessed_km": round(extent["unassessed_km"], 1),
                     "horizon_hours": fc.horizon_hours}))

    findings.sort(key=lambda f: (-RANK[f.level], f.at_hours))
    level = max((f.level for f in findings), key=lambda x: RANK[x], default="clear")
    return Assessment(
        at_hours=hours, position=here, level=level, findings=findings,
        remaining_km=remaining_km, assessed_km=extent["assessed_km"],
        unassessed_km=extent["unassessed_km"], min_berg_clearance_km=min_clear,
        max_sic_ahead=extent["max_sic"])


def hard_violations(assessment: Assessment) -> list[Finding]:
    return [f for f in assessment.findings if f.level == "invalid"]


def safety_buffer_km() -> float:
    return float(settings.iceberg_safety_buffer_km)


def polar_code_ahead(track: list[tl.TimedSegment], hours: float, fc,
                     vessel: VesselProfile, memo: dict | None = None) -> dict:
    """The Polar Code RIO of the route ahead, reading the ice as `assess` does.

    Each remaining segment's concentration is `fc.sic_at` its end at its
    arrival time - the reading the hull-limit check uses - so the two can
    never describe different ice. It is information for the navigator and
    raises no finding: the RIO does not change which routes this system
    proposes.
    """
    return _shared(memo, "polar_code",
                   lambda: _polar_code_ahead(track, hours, fc, vessel))


def _polar_code_ahead(track, hours, fc, vessel) -> dict:
    import numpy as np

    from polaris.grid import get_grid
    from polaris.routing import polar_code as pc

    _, _, remainder = tl.split_at(track, hours)
    if not remainder:
        return pc.route_assessment([], vessel.ice_class)
    # `fc.sic_at` for every segment at once: the same field (`field_at`), the
    # same cell (the projection is element-wise), the same NaN rule.
    rows, cols = get_grid().lonlat_to_rowcol(
        np.array([s.to_lon for s in remainder], dtype=float),
        np.array([s.to_lat for s in remainder], dtype=float))
    readings = []
    for seg, r, c in zip(remainder, rows, cols):
        field = fc.field_at(seg.t1)
        sic = None if field is None else float(np.nan_to_num(field[int(r), int(c)], nan=1.0))
        readings.append({"at_hours": seg.t1, "lead_day": fc.lead_at(seg.t1),
                         "lat": seg.to_lat, "lon": seg.to_lon,
                         "distance_km": seg.distance_km, "sic": sic})
    return pc.route_assessment(readings, vessel.ice_class)
