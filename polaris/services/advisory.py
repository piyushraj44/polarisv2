"""Rule-based navigational advisories.

Deterministic by design. Every advisory is a template filled from numbers the
system actually computed, and every one carries an `evidence` object holding
those numbers so the claim can be traced back and checked. The same inputs
always produce the same advisories in the same order.

No language model is involved anywhere in this module. `services/llm.py` can
reword these advisories into a prose briefing, but it is a presentation layer:
it never invents a number and never changes a severity.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from polaris.db.models import Severity
from polaris.grid import get_grid
from polaris.routing.alternatives import RouteOption
from polaris.routing.scoring import HEAVY_ICE_THRESHOLD, risk_band
from polaris.routing.vessels import VesselProfile, co2_tonnes

# Concentration at which an ice-strengthened hull starts to be genuinely slowed.
CAUTION_SIC = 0.40
WARNING_SIC = 0.70
CLOSE_BERG_KM = 40.0
NEAR_BERG_KM = 100.0


@dataclass
class AdvisoryItem:
    code: str
    severity: Severity
    title: str
    message: str
    lat: float | None = None
    lon: float | None = None
    evidence: dict = field(default_factory=dict)

    @property
    def advisory_id(self) -> str:
        """Stable id: the same advisory about the same facts keeps its id."""
        payload = f"{self.code}|{self.title}|{sorted(self.evidence.items())}"
        return "ADV-" + hashlib.sha1(payload.encode()).hexdigest()[:12]

    def as_dict(self) -> dict:
        return {
            "advisory_id": self.advisory_id,
            "code": self.code,
            "severity": self.severity.value,
            "title": self.title,
            "message": self.message,
            "lat": round(self.lat, 5) if self.lat is not None else None,
            "lon": round(self.lon, 5) if self.lon is not None else None,
            "evidence": self.evidence,
            "generated_by": "rules",
        }


_SEVERITY_ORDER = {Severity.CRITICAL: 0, Severity.WARNING: 1,
                   Severity.CAUTION: 2, Severity.INFO: 3}


def advisories_for_route(
    option: RouteOption,
    vessel: VesselProfile,
    forecast_date: date,
    lead_day: int,
    data_source: str,
    iceberg_ids: list[str] | None = None,
) -> list[AdvisoryItem]:
    """Every advisory the computed route statistics justify, worst first."""
    s = option.score
    items: list[AdvisoryItem] = []
    limit = vessel.max_sic

    # ------------------------------------------------------- ice conditions
    worst = _worst_ice_segment(option)
    if s.max_sic >= WARNING_SIC:
        severity = Severity.CRITICAL if s.max_sic >= 0.92 * limit else Severity.WARNING
        items.append(AdvisoryItem(
            code="ICE_HEAVY",
            severity=severity,
            title=f"Heavy ice on the {option.profile} route",
            message=(
                f"Peak concentration of {s.max_sic:.0%} is forecast on the "
                f"{option.profile.replace('_', ' ').lower()} route for "
                f"{forecast_date.isoformat()} (lead day {lead_day}). That is "
                f"{s.max_sic / limit:.0%} of the rated limit for a "
                f"{vessel.ice_class.value} hull. Expect transit speed to fall to "
                f"about {vessel.service_speed_kn * float(vessel.speed_factor(s.max_sic)):.1f} kn "
                f"through the worst {s.heavy_ice_km:.0f} km."
            ),
            lat=worst[0], lon=worst[1],
            evidence={"max_sic": round(s.max_sic, 3),
                      "ice_class_limit": limit,
                      "heavy_ice_km": round(s.heavy_ice_km, 1),
                      "threshold": WARNING_SIC},
        ))
    elif s.max_sic >= CAUTION_SIC:
        items.append(AdvisoryItem(
            code="ICE_MODERATE", severity=Severity.CAUTION,
            title="Moderate ice along the track",
            message=(
                f"Concentration peaks at {s.max_sic:.0%} on "
                f"{forecast_date.isoformat()}. Passable for a "
                f"{vessel.ice_class.value} hull, but plan for reduced speed over "
                f"roughly {s.heavy_ice_km:.0f} km."
            ),
            lat=worst[0], lon=worst[1],
            evidence={"max_sic": round(s.max_sic, 3), "threshold": CAUTION_SIC},
        ))
    else:
        items.append(AdvisoryItem(
            code="ICE_LIGHT", severity=Severity.INFO,
            title="Light ice conditions",
            message=(f"Peak concentration of {s.max_sic:.0%} is well inside the "
                     f"{vessel.ice_class.value} envelope. No ice-related speed "
                     f"restriction expected."),
            evidence={"max_sic": round(s.max_sic, 3)},
        ))

    # --------------------------------------------------------------- bergs
    if s.closest_iceberg_km is not None:
        berg_note = (f" Nearest tracked bergs: {', '.join(iceberg_ids[:3])}."
                     if iceberg_ids else "")
        if s.closest_iceberg_km <= CLOSE_BERG_KM:
            items.append(AdvisoryItem(
                code="BERG_CLOSE", severity=Severity.WARNING,
                title="Close approach to a forecast iceberg position",
                message=(
                    f"The track passes within {s.closest_iceberg_km:.0f} km of a "
                    f"predicted iceberg position on {forecast_date.isoformat()}. "
                    f"Iceberg positions at lead day {lead_day} carry a drift "
                    f"uncertainty of tens of kilometres, so treat this as a zone to "
                    f"avoid rather than a point.{berg_note}"
                ),
                evidence={"closest_iceberg_km": round(s.closest_iceberg_km, 1),
                          "threshold_km": CLOSE_BERG_KM, "lead_day": lead_day},
            ))
        elif s.closest_iceberg_km <= NEAR_BERG_KM:
            items.append(AdvisoryItem(
                code="BERG_NEARBY", severity=Severity.CAUTION,
                title="Tracked iceberg near the track",
                message=(f"Closest forecast iceberg position is "
                         f"{s.closest_iceberg_km:.0f} km off track. Maintain a "
                         f"radar watch.{berg_note}"),
                evidence={"closest_iceberg_km": round(s.closest_iceberg_km, 1),
                          "threshold_km": NEAR_BERG_KM},
            ))

    # ------------------------------------------------------------ fuel/time
    items.append(AdvisoryItem(
        code="PASSAGE_ESTIMATE", severity=Severity.INFO,
        title=f"Passage estimate ({option.profile.replace('_', ' ').lower()})",
        message=(
            f"{s.distance_km:.0f} km, about {s.duration_hours:.0f} hours at a mean "
            f"{s.mean_speed_kn:.1f} kn, burning an estimated {s.fuel_tonnes:.1f} t "
            f"of fuel ({co2_tonnes(s.fuel_tonnes):.1f} t of CO₂). Overall risk "
            f"{s.risk_score:.0f}/100 ({risk_band(s.risk_score)}). "
            f"Fuel and risk are parametric estimates, not certified figures."
        ),
        evidence={"profile": option.profile,
                  "distance_km": round(s.distance_km, 1),
                  "duration_hours": round(s.duration_hours, 1),
                  "fuel_tonnes": round(s.fuel_tonnes, 2),
                  "co2_tonnes": round(co2_tonnes(s.fuel_tonnes), 2),
                  "risk_score": round(s.risk_score, 1)},
    ))

    # ------------------------------------------------------- data provenance
    if data_source == "synthetic":
        items.append(AdvisoryItem(
            code="DATA_SYNTHETIC", severity=Severity.WARNING,
            title="Synthetic data in use",
            message=("This route was computed on SYNTHETIC sea-ice fields, not "
                     "satellite observations. It demonstrates the system end to end "
                     "and must not be used for navigation."),
            evidence={"data_source": data_source},
        ))
    elif data_source == "baseline":
        items.append(AdvisoryItem(
            code="DATA_BASELINE", severity=Severity.CAUTION,
            title="Baseline forecast in use",
            message=("The trained forecast model was unavailable, so this route uses "
                     "a persistence baseline. Skill at longer lead days is reduced."),
            evidence={"data_source": data_source},
        ))

    if lead_day >= 5:
        items.append(AdvisoryItem(
            code="LEAD_UNCERTAINTY", severity=Severity.CAUTION,
            title=f"Long lead time (day {lead_day})",
            message=(f"This route is based on a lead-day-{lead_day} forecast. Forecast "
                     f"error grows with lead time; re-plan closer to departure."),
            evidence={"lead_day": lead_day},
        ))

    items.sort(key=lambda i: _SEVERITY_ORDER[i.severity])
    return items


def compare_advisory(options: list[RouteOption]) -> AdvisoryItem | None:
    """A single advisory naming the trade-off between the alternatives."""
    if len(options) < 2:
        return None
    safest = min(options, key=lambda o: o.score.risk_score)
    fastest = min(options, key=lambda o: o.score.duration_hours)
    if safest.profile == fastest.profile:
        return AdvisoryItem(
            code="ROUTE_DOMINANT", severity=Severity.INFO,
            title="One route is best on every measure",
            message=(f"The {safest.profile.replace('_', ' ').lower()} route is both the "
                     f"safest and the fastest option, so there is no trade-off to make "
                     f"on this passage."),
            evidence={"profile": safest.profile,
                      "risk_score": round(safest.score.risk_score, 1)},
        )

    # All deltas are expressed from the safest route's point of view: positive
    # means choosing safety costs you that much. Computing them the other way
    # round and then taking absolute values, as an earlier version did, made
    # the text claim the safer route steamed "277 km less" when it steamed
    # 277 km more.
    risk_saved = fastest.score.risk_score - safest.score.risk_score
    extra_km = safest.score.distance_km - fastest.score.distance_km
    extra_hours = safest.score.duration_hours - fastest.score.duration_hours
    extra_fuel = safest.score.fuel_tonnes - fastest.score.fuel_tonnes

    safest_name = safest.profile.replace("_", " ").lower()
    fastest_name = fastest.profile.replace("_", " ").lower()

    if risk_saved < 1.0:
        message = (
            f"The {safest_name} and {fastest_name} routes score within "
            f"{risk_saved:.1f} points of each other on risk, so there is no "
            f"meaningful safety gain to buy here. The {fastest_name} route is "
            f"the better choice on cost: {_signed(-extra_km, 'km')}, "
            f"{_signed(-extra_hours, 'hours')} and "
            f"{_fuel_delta(-extra_fuel)} against the alternative."
        )
    else:
        message = (
            f"The {safest_name} route scores {risk_saved:.1f} points lower on risk "
            f"than the {fastest_name} route. Choosing it costs "
            f"{_signed(extra_hours, 'hours')}, {_signed(extra_km, 'km')} of "
            f"steaming and {_fuel_delta(extra_fuel)}."
        )

    return AdvisoryItem(
        code="ROUTE_TRADEOFF", severity=Severity.INFO,
        title="Safety versus time trade-off",
        message=message,
        evidence={
            "safest_profile": safest.profile,
            "fastest_profile": fastest.profile,
            "risk_points_saved": round(risk_saved, 1),
            "extra_hours": round(extra_hours, 1),
            "extra_distance_km": round(extra_km, 1),
            "extra_fuel_tonnes": round(extra_fuel, 2),
            "extra_co2_tonnes": round(co2_tonnes(extra_fuel), 2),
        },
    )


def _signed(value: float, unit: str) -> str:
    """Render a delta with the right direction word, e.g. '277 km more'."""
    if abs(value) < 0.05:
        return f"no change in {unit}"
    return f"{abs(value):.0f} {unit} {'more' if value > 0 else 'less'}"


def _fuel_delta(value: float) -> str:
    """A fuel delta to one decimal, with the CO2 it carries.

    Tonnes need the decimal: at whole tonnes a 0.3 t difference read as
    "0 t of fuel more".
    """
    if abs(value) < 0.05:
        return "no change in fuel"
    return (f"{abs(value):.1f} t of fuel {'more' if value > 0 else 'less'} "
            f"({co2_tonnes(abs(value)):.1f} t of CO₂)")


ESCAPE_SIC = 0.30            # concentration a vessel can still make way through
BESET_CONCENTRATION = 0.45   # local mean above which the pack is confining
BESET_OPEN_FRACTION = 0.35   # navigable share below which there is no corridor


def entrapment_warning(
    sic_now: np.ndarray, sic_future: np.ndarray, lat: float, lon: float,
    radius_cells: int = 2, closing_threshold: float = 0.10,
    concentration_threshold: float = BESET_CONCENTRATION,
    open_fraction_threshold: float = BESET_OPEN_FRACTION,
) -> AdvisoryItem | None:
    """Warn when a vessel at this position risks being beset.

    This is the Akademik Shokalskiy mechanism: the ship is not crushed by ice
    it sailed into, it is enclosed by pack that compacts around it while it
    lies stopped, until no navigable corridor is left.

    The check is deliberately a STATE test first and a trend test second, and
    that ordering came from measurement rather than intuition. An earlier
    version looked only for a rising local mean over a 13-cell (325 km) box.
    Replayed against the real December 2013 NSIDC fields it missed the event
    completely: a 325 km box around the vessel spans open ocean to the north
    and fast ice to the south, so its mean sat at 0.37 and barely moved, even
    as concentration in the ship's own cell went from 0.30 to 0.86 in three
    days. At 25 km passive-microwave resolution this event simply is not a
    large-area *change*; it is a small-area *state*.

    So the primary trigger is the pair a navigator actually cares about:

      * `local_mean`    - is the surrounding pack confining?
      * `open_fraction` - is any of it still navigable, i.e. is there a way out?

    A rapid rise still matters, but as a severity escalator and a secondary
    trigger, not as the only detector.
    """
    grid = get_grid()
    r, c = (int(v) for v in grid.lonlat_to_rowcol(lon, lat))
    r0, r1 = max(r - radius_cells, 0), min(r + radius_cells + 1, grid.ny)
    c0, c1 = max(c - radius_cells, 0), min(c + radius_cells + 1, grid.nx)

    box_now = sic_now[r0:r1, c0:c1]
    box_future = sic_future[r0:r1, c0:c1]
    if box_future.size == 0:
        return None

    now = float(np.mean(box_now))
    later = float(np.mean(box_future))
    change = later - now
    open_fraction = float(np.mean(box_future < ESCAPE_SIC))
    at_vessel = float(sic_future[r, c])
    radius_km = radius_cells * 25

    confining = (later >= concentration_threshold
                 and open_fraction <= open_fraction_threshold)
    closing_fast = change >= closing_threshold and later >= 0.30
    if not (confining or closing_fast):
        return None

    severe = (open_fraction <= 0.20 and later >= 0.55) or at_vessel >= 0.85
    severity = Severity.CRITICAL if severe else Severity.WARNING

    if confining and closing_fast:
        reason = (f"the pack is both confining and closing: mean concentration "
                  f"within {radius_km} km rises from {now:.0%} to {later:.0%}")
    elif confining:
        reason = (f"mean concentration within {radius_km} km is {later:.0%} and "
                  f"only {open_fraction:.0%} of the surrounding cells stay below "
                  f"{ESCAPE_SIC:.0%}")
    else:
        reason = (f"mean concentration within {radius_km} km is rising sharply, "
                  f"from {now:.0%} to {later:.0%}")

    return AdvisoryItem(
        code="ENTRAPMENT_RISK", severity=severity,
        title="Besetment risk at this position",
        message=(
            f"Forecast concentration at this position is {at_vessel:.0%}, and "
            f"{reason}. With so little navigable water within reach there may be "
            f"no corridor left to withdraw through. This is the pattern that "
            f"preceded the 2013 Akademik Shokalskiy besetment in Commonwealth "
            f"Bay: move to open water on the upwind side while a route remains."
        ),
        lat=lat, lon=lon,
        evidence={"sic_at_position": round(at_vessel, 3),
                  "local_mean_now": round(now, 3),
                  "local_mean_forecast": round(later, 3),
                  "change": round(change, 3),
                  "open_fraction": round(open_fraction, 3),
                  "radius_km": radius_km,
                  "trigger": "confining" if confining else "closing",
                  "escape_threshold": ESCAPE_SIC},
    )


def besetment_along_route(
    option: RouteOption, sic: np.ndarray, vessel, max_points: int = 40,
) -> AdvisoryItem | None:
    """Run the Shokalskiy closure test along a planned track.

    `entrapment_warning` has always been able to answer "would a ship sitting
    HERE get beset?", and the replay and the point-query endpoint both used
    it. Nothing asked it about a planned route, so a corridor could be drawn
    straight through a closing pocket and the console would report only that
    the concentration was high - which is the number that demonstrably did
    NOT detect the 2013 event.

    Each sampled point on the track is tested for the same pair the replay
    uses: is the surrounding pack confining, and is any of it still navigable.
    The worst point wins, and its position is carried so a client can put the
    warning where the closure is rather than at the destination.

    The field is the same one the route was planned on, so this asks whether
    the corridor closes on the day it is sailed, not whether it is closed now.
    """
    segments = option.score.segments
    if not segments:
        return None

    step = max(1, len(segments) // max_points)
    worst: AdvisoryItem | None = None
    worst_open = 1.0

    for seg in segments[::step]:
        item = entrapment_warning(sic, sic, seg.to_lat, seg.to_lon)
        if item is None:
            continue
        open_fraction = float(item.evidence.get("open_fraction", 1.0))
        # Worst means least way out, not highest concentration: a dense pack
        # with a lead through it is survivable and an open_fraction of zero
        # is not.
        if worst is None or open_fraction < worst_open:
            worst, worst_open = item, open_fraction

    if worst is None:
        return None

    return AdvisoryItem(
        code="ROUTE_BESETMENT_RISK", severity=worst.severity,
        title=f"Besetment risk on the {option.profile} route",
        message=(
            f"The corridor passes through water where the pack is closing. "
            f"{worst.message} A route may be drawn through this and still be "
            f"the wrong place to be: the hazard is not the concentration the "
            f"hull transits, it is having no corridor left to withdraw "
            f"through once stopped."),
        lat=worst.lat, lon=worst.lon,
        evidence={**worst.evidence, "profile": option.profile,
                  "ice_class": vessel.ice_class.value},
    )


def polar_code_advisory(profiles: str | list[str], summary: dict) -> AdvisoryItem | None:
    """An advisory when a route's IMO POLARIS level is not normal operation.

    `summary` is `routing.polar_code.route_assessment` for the route, and
    `profiles` every route that shares that outcome, so corridors meeting the
    same ice raise one advisory rather than one each. The wording and the
    actions quoted are the circular's own (MSC.1/Circ.1519, 1.4 and 1.5);
    nothing here blocks a route, because POLARIS is decision support, not a
    "Go/No Go" tool (Annex, 1.4).
    """
    level = summary.get("level")
    if level not in ("elevated", "special"):
        return None
    names = [profiles] if isinstance(profiles, str) else list(profiles)
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    routes = "route" if len(names) == 1 else "routes"
    worst = summary["worst"]
    row = summary["ice_class_row"]
    km = summary["km"][level]
    where = (f"{summary['rio_min']:+.1f} ({worst['sic']:.0%} ice at "
             f"T+{worst['at_hours']:.0f} h)")
    if level == "elevated":
        severity = Severity.CAUTION
        action = (f"elevated operational risk over {km:.0f} km. MSC.1/Circ.1519 "
                  f"recommends limiting speed to {summary['speed_limit_kn']} knots "
                  f"there, and for voyage planning avoiding such areas where "
                  f"possible (1.4).")
    else:
        severity = Severity.WARNING
        action = (f"operation subject to special consideration over {km:.0f} km. "
                  f"For voyage planning, MSC.1/Circ.1519 says such ice regimes "
                  f"should be avoided (1.5.3).")
    return AdvisoryItem(
        code=("POLAR_CODE_ELEVATED_RISK" if level == "elevated"
              else "POLAR_CODE_SPECIAL_CONSIDERATION"),
        severity=severity,
        title=f"Polar Code: {summary['level_label'].lower()} on the {joined} {routes}",
        message=(f"Under IMO POLARIS the {row} Risk Index Outcome "
                 f"{'on this route' if len(names) == 1 else 'on these routes'} "
                 f"falls to {where}, on the forecast ice at arrival: {action} "
                 f"{summary['assumption']}"),
        lat=worst["lat"], lon=worst["lon"],
        evidence={"profiles": names, "ice_class_row": row, "level": level,
                  "rio_min": summary["rio_min"], "sic": worst["sic"],
                  "at_hours": worst["at_hours"], "lead_day": worst["lead_day"],
                  "km_elevated": summary["km"]["elevated"],
                  "km_special": summary["km"]["special"],
                  "ice_type": summary["ice_type"], "table": summary["table"]},
    )


def _fmt_hours(h: float) -> str:
    return f"{h:.0f} h" if h < 48 else f"{h / 24:.1f} days"


def _latlon(lat: float, lon: float) -> str:
    return (f"{abs(lat):.1f}°{'S' if lat < 0 else 'N'} "
            f"{abs(lon):.1f}°{'W' if lon < 0 else 'E'}")


def escape_advisory(profiles: str | list[str], summary: dict) -> AdvisoryItem | None:
    """An advisory when a route's way back to the open sea closes or runs long.

    `summary` is `routing.escape.route_escape` for the route; `profiles` every
    route sharing that outcome. Cut off means that on the forecast for the
    hour the ship gets there, no water this hull may enter joins it to the
    open sea: the corridor behind has closed. The destination's own pocket
    is the final approach and is not counted.
    """
    names = [profiles] if isinstance(profiles, str) else list(profiles)
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    routes = "route" if len(names) == 1 else "routes"
    if summary.get("cut_off"):
        p = summary["first_cut_off"]
        return AdvisoryItem(
            code="ESCAPE_CORRIDOR_LOST", severity=Severity.WARNING,
            title=f"Escape corridor lost on the {joined} {routes}",
            message=(f"On the forecast for T+{p['at_hours']:.0f} h the water behind "
                     f"this corridor closes: from {_latlon(p['lat'], p['lon'])} no "
                     f"water this hull may enter leads back to the open sea. "
                     f"{summary['cut_off_km']:.0f} km of the route is cut off in "
                     f"that way, not counting the final approach. The route is "
                     f"legal; the way back is not assured."),
            lat=p["lat"], lon=p["lon"],
            evidence={"profiles": names, "cut_off_km": summary["cut_off_km"],
                      "at_hours": p["at_hours"], "lead_day": p["lead_day"],
                      "final_approach_km": summary["final_approach_km"]})
    longest = summary.get("longest_hours")
    if longest is not None and longest >= summary.get("cap_hours", 24.0):
        p = summary["longest"]
        return AdvisoryItem(
            code="ESCAPE_LONG_RETREAT", severity=Severity.CAUTION,
            title=f"A long way back to open water on the {joined} {routes}",
            message=(f"At T+{p['at_hours']:.0f} h, near {_latlon(p['lat'], p['lon'])}, "
                     f"the open sea is {_fmt_hours(longest)} away at this hull's "
                     f"speed in that ice. {summary['km_beyond_a_day']:.0f} km of the "
                     f"route is more than a day's steaming from open water, longer "
                     f"than the forecast takes to refresh."),
            lat=p["lat"], lon=p["lon"],
            evidence={"profiles": names, "longest_hours": longest,
                      "km_beyond_a_day": summary["km_beyond_a_day"],
                      "at_hours": p["at_hours"], "lead_day": p["lead_day"]})
    return None


def ice_risk_advisory(profiles: str | list[str], summary: dict,
                      vessel: VesselProfile) -> AdvisoryItem | None:
    """An advisory when the calibrated chance of ice above the limit is material.

    `summary` is `routing.ice_risk.route_risk` for the route. One in five is
    worth a caution; more likely than not, a warning. A leg read on the
    observed field is the hull-limit check's business, not this one's.
    """
    from polaris.routing.ice_risk import ADVISE_CAUTION, ADVISE_WARNING

    w = summary.get("worst") if summary.get("available") else None
    if not w or w["how"] != "forecast" or w["p"] < ADVISE_CAUTION:
        return None
    names = [profiles] if isinstance(profiles, str) else list(profiles)
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    routes = "route" if len(names) == 1 else "routes"
    likely = w["p"] >= ADVISE_WARNING
    return AdvisoryItem(
        code="ICE_ABOVE_LIMIT_LIKELY" if likely else "ICE_ABOVE_LIMIT_POSSIBLE",
        severity=Severity.WARNING if likely else Severity.CAUTION,
        title=(f"Ice above the hull's limit {'more likely than not' if likely else 'possible'} "
               f"on the {joined} {routes}"),
        message=(f"At T+{w['at_hours']:.0f} h, near {_latlon(w['lat'], w['lon'])}, the "
                 f"forecast is {w['sic']:.0%} ice, inside this {vessel.ice_class.value} "
                 f"hull's {vessel.max_sic:.0%} limit. Forecasts like it, on day "
                 f"{w['lead_day']} in the same month, were above that limit "
                 f"{w['p']:.0%} of the time. Expected distance in ice above the "
                 f"limit on this route: {summary['expected_km_above']:.0f} km."),
        lat=w["lat"], lon=w["lon"],
        evidence={"profiles": names, "p": w["p"], "sic": w["sic"],
                  "lead_day": w["lead_day"], "at_hours": w["at_hours"],
                  "limit": vessel.max_sic,
                  "expected_km_above": summary["expected_km_above"],
                  "calibrated_on_test": summary["calibrated"]})


def stress_advisory(profiles: str | list[str], summary: dict) -> AdvisoryItem | None:
    """An advisory when a drifting berg's cloud meets the ship too often.

    `summary` is `routing.stress.route_stress`. Above the 15% the voyage
    monitor replans on, a warning; the number is a share of the drift
    forecast's particles, not a probability of collision.
    """
    from polaris.routing.stress import FRAGILITY_ALERT

    if summary.get("fragility", 0.0) <= FRAGILITY_ALERT or not summary.get("worst"):
        return None
    names = [profiles] if isinstance(profiles, str) else list(profiles)
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    routes = "route" if len(names) == 1 else "routes"
    w = next(b for b in summary["bergs"] if b["iceberg_id"] == summary["worst"])
    return AdvisoryItem(
        code="ROUTE_FRAGILE", severity=Severity.WARNING,
        title=f"Stress test: {w['iceberg_id']} meets the {joined} {routes} too often",
        message=(f"{w['p']:.0%} of {w['iceberg_id']}'s forecast particle cloud comes "
                 f"within its half-length plus the standoff of the ship, at the same "
                 f"time, around T+{w['at_hours']:.0f} h. Above {FRAGILITY_ALERT:.0%} "
                 f"the voyage monitor proposes a replan. A share of the drift "
                 f"forecast's uncertainty, not a probability of collision."),
        lat=w["lat"], lon=w["lon"],
        evidence={"profiles": names, "iceberg_id": w["iceberg_id"], "share": w["p"],
                  "at_hours": w["at_hours"], "buffer_rule": summary["buffer_rule"]})


def _worst_ice_segment(option: RouteOption) -> tuple[float | None, float | None]:
    if not option.score.segments:
        return None, None
    worst = max(option.score.segments, key=lambda s: s.sic)
    return worst.from_lat, worst.from_lon
