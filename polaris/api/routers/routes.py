"""Route optimisation and mid-voyage rerouting."""

from __future__ import annotations

import uuid
from datetime import date

import numpy as np
from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from polaris.api.deps import (
    DbSession, Inference, OptionalUser, Timer, build_meta, log_prediction,
    require_date_in_store, require_distinct_cells, resolve_vessel,
)
from polaris.api.schemas import (
    AdvisoryOut, AvoidRequest, AvoidResponse, ConflictRequest,
    ConflictResponse, RerouteRequest, RerouteResponse, RouteOptionOut,
    RouteRequest, RouteResponse, VesselOut,
)
from polaris.db.models import (
    Advisory, DataSource, Iceberg, IcebergFix, Route, RouteProfile, Severity,
    Vessel,
)
from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.routing import astar
from polaris.routing.alternatives import compare, plan_routes
from polaris.routing.avoidance import plan_clear_route
from polaris.routing.baseline import Baseline, plan_baseline, saving_against
from polaris.routing.conflicts import berg_forecast_since, find_conflicts
from polaris.routing.relaxation import RelaxedRoute, plan_relaxed
from polaris.routing.scoring import risk_band
from polaris.services.advisory import (
    advisories_for_route, besetment_along_route, compare_advisory,
    polar_code_advisory,
)
from polaris.voyage import timeline as tl
from polaris.voyage.engine import ENDPOINT_TOLERANCE_KM, connector_leg

log = get_logger(__name__)
router = APIRouter(prefix="/routes", tags=["routes"])


def _field_for(service, when: date | None, lead_day: int):
    """(sic field, forecast date, data source, model version) for routing."""
    store = service.store
    result = service.forecast(when)
    if lead_day == 0:
        index = store.nearest_index(result.init_date)
        return (store.sic(index), store.dates[index], store.sic_source, None)
    return (result.at_lead(lead_day), result.lead_date(lead_day),
            result.data_source, result.model_version)


def _berg_positions(service, when: date, include: bool):
    """(positions, ids, lengths_km) for the bergs on a given day.

    Lengths come back alongside the positions because the cost grid measures
    its standoff from the berg's EDGE. The catalogue spans two-kilometre
    growlers to A23A at 104 km, and a standoff from the centroid means
    something completely different at each end of that range.
    """
    if not include:
        return [], [], []
    try:
        bergs = service.iceberg_positions_on(when)
    except Exception as exc:
        log.warning("Iceberg hazard field unavailable: %s", exc)
        return [], [], []
    return ([(b["lon"], b["lat"]) for b in bergs],
            [b["iceberg_id"] for b in bergs],
            [float(b.get("length_km") or 0.0) for b in bergs])


def _option_out(option, route_id: str | None, include_segments: bool,
                saving: dict | None = None,
                polar_code: dict | None = None,
                escape: dict | None = None,
                ice_risk: dict | None = None,
                stress: dict | None = None) -> RouteOptionOut:
    data = option.as_dict(include_segments=include_segments)
    return RouteOptionOut(
        saving=saving or {},
        polar_code=polar_code, escape=escape, ice_risk=ice_risk, stress=stress,
        route_id=route_id,
        profile=data["profile"], waypoints=data["waypoints"],
        distance_km=data["distance_km"], duration_hours=data["duration_hours"],
        fuel_tonnes=data["fuel_tonnes"], risk_score=data["risk_score"],
        risk_band=data["risk_band"], max_sic=data["max_sic"],
        mean_sic=data["mean_sic"], heavy_ice_km=data["heavy_ice_km"],
        closest_iceberg_km=data["closest_iceberg_km"],
        mean_speed_kn=data["mean_speed_kn"],
        risk_breakdown=data["risk_breakdown"], weights=data["weights"],
        diversified=data["diversified"],
        segments=data.get("segments") if include_segments else None,
    )


def _relaxed_response(payload, vessel_row, forecast_date, source,
                      model_version, relaxed: RelaxedRoute, profile,
                      elapsed_ms: float) -> RouteResponse:
    """A 200 carrying the closure rather than a 409 carrying nothing.

    The route is returned as a single option so a client can draw it, and it
    is labelled `advisory_only` everywhere it appears. The advisory attached
    to it is CRITICAL whenever the track crosses ice the hull is not rated
    for, because that is not a route with a caveat, it is a route this ship
    cannot sail.
    """
    from polaris.services.advisory import AdvisoryItem

    score = relaxed.score
    unsailable = relaxed.blocked_cells > 0

    advisory = AdvisoryItem(
        code="NO_LEGAL_CORRIDOR",
        severity=Severity.CRITICAL if unsailable else Severity.WARNING,
        title=("No legal corridor: route shown is not sailable by this hull"
               if unsailable else
               "No legal corridor at your iceberg tolerance"),
        message=relaxed.reason,
        lat=payload.destination.lat, lon=payload.destination.lon,
        evidence={
            "relaxed": relaxed.relaxed,
            "vessel_limit": relaxed.vessel_limit,
            "limit_used": relaxed.limit_used,
            "cells_above_limit": relaxed.blocked_cells,
            "km_above_limit": round(relaxed.blocked_km, 1),
            "worst_sic": round(relaxed.worst_sic, 3),
            "ice_class": profile.ice_class.value,
        },
    )

    option = RouteOptionOut(
        route_id=None, profile="ADVISORY", waypoints=relaxed.waypoints or [],
        distance_km=round(score.distance_km, 2),
        duration_hours=round(score.duration_hours, 2),
        fuel_tonnes=round(score.fuel_tonnes, 3),
        risk_score=100.0 if unsailable else round(score.risk_score, 1),
        risk_band="severe" if unsailable else risk_band(score.risk_score),
        max_sic=round(score.max_sic, 4), mean_sic=round(score.mean_sic, 4),
        heavy_ice_km=round(score.heavy_ice_km, 2),
        closest_iceberg_km=None,
        mean_speed_kn=round(score.mean_speed_kn, 2),
        risk_breakdown={}, weights={}, diversified=False,
        segments=[s.as_dict() for s in score.segments]
        if payload.include_segments else None,
    )

    return RouteResponse(
        request=payload, vessel=VesselOut.model_validate(vessel_row),
        forecast_date=forecast_date, lead_day=payload.lead_day,
        options=[option], comparison={}, advisories=[AdvisoryOut(**advisory.as_dict())],
        iceberg_count=0, relaxation=relaxed.as_dict(), baseline={},
        computation_ms=round(elapsed_ms, 1),
        meta=build_meta(source, model_version, notes=(
            "ADVISORY ONLY. No route exists inside this vessel's own limits; "
            "this one was found by lifting them and is shown to locate the "
            "closure, not to be sailed. Where it crosses ice above the "
            "ice-class limit the fuel and time figures are a floor: the "
            "performance model cannot represent escort, delay or besetment.")),
    )


def _time_safe(options, *, service, departure, profile, store, origin, destination,
               berg_xy, berg_len, berg_field, block_p, escape_hours=None):
    """Keep only corridors that are legal at the times the ship would sail them.

    Every corridor is planned on one day's field, and a passage lasts a week
    or more. A route inside the hull's limit on day 1 can meet ice above it
    by day 4, when the ship actually gets there - a besetment condition the
    planner did not see. Each option is therefore checked against the
    forecast lead for its arrival time. One that fails is replanned under
    the SAME objective against the ice at arrival time, and failing that
    against the heaviest ice in the window; if neither is legal, it is
    dropped rather than returned. Fast, balanced and safe are all required to
    be safe - they differ in margin, not in legality.

    Returns (options, notes, projected_field) - the field is reused if every
    option drops and the no-legal-corridor path takes over.
    """
    from polaris.routing.timeaware import (
        ice_at_arrival, lead_fields, projected_field, worst_field,
    )

    fields, _ = lead_fields(service, departure)
    limit = float(profile.max_sic)
    kept, notes, proj = [], [], None
    for opt in options:
        check = ice_at_arrival([seg.as_dict() for seg in opt.score.segments],
                               fields, limit)
        if not check["violations"]:
            kept.append(opt)
            continue
        first = check["violations"][0]
        if proj is None:
            proj = projected_field(fields, origin[0], origin[1], 0.0,
                                   profile.service_speed_kmh)
        replacement = None
        for field in (proj, worst_field(fields, 0, max(fields))):
            try:
                alt = plan_routes(
                    sic=field, land_mask=store.land_mask, valid_mask=store.valid_mask,
                    vessel=profile, origin=origin, destination=destination,
                    berg_positions=berg_xy, berg_sizes_km=berg_len,
                    profiles=[opt.profile], berg_probability=berg_field,
                    berg_block_probability=block_p, escape_hours=escape_hours)[0]
            except astar.NoRouteFound:
                continue
            if not ice_at_arrival([seg.as_dict() for seg in alt.score.segments],
                                  fields, limit)["violations"]:
                replacement = alt
                break
        if replacement is not None:
            kept.append(replacement)
            notes.append(("replanned", opt.profile, first))
        else:
            notes.append(("dropped", opt.profile, first))
    return kept, notes, proj


def _per_corridor(options, compute) -> dict[str, dict]:
    """`compute(option)` for each option, keyed by profile, worked out once
    per distinct corridor.

    In light ice every weighting often finds the same line. The checks
    below read nothing of an option but its segments, so options whose
    segments are identical (field for field) get the same answer, and it is
    computed once.
    """
    out: dict[str, dict] = {}
    done: dict[tuple, dict] = {}
    for o in options:
        key = tuple(tuple(vars(seg).values()) for seg in o.score.segments)
        if key not in done:
            done[key] = compute(o)
        out[o.profile] = done[key]
    return out


def _polar_code(options, service, departure, profile) -> dict[str, dict]:
    """IMO POLARIS for each option, keyed by profile, at arrival-time ice.

    The readings are `timeaware.arrival_readings` on the same forecast
    `_time_safe` judged the options against, so the Polar Code outcome and
    the hull-limit check describe the same ice at the same times.
    """
    from polaris.routing import polar_code as pc
    from polaris.routing.timeaware import arrival_readings, lead_fields

    fields, _ = lead_fields(service, departure)
    return _per_corridor(options, lambda o: pc.route_assessment(
        arrival_readings([s.as_dict() for s in o.score.segments], fields),
        profile.ice_class))


def _retreat_for(service, departure, profile, store, origin, t0_hours=0.0,
                 include_icebergs=True):
    """(lead fields, grounded footprint, projected retreat) for one plan.

    Grounded bergs are fixed obstacles, so their footprints close water to
    the escape check as land does; drifting bergs are the router's business.
    """
    from polaris.routing import escape as esc
    from polaris.routing.timeaware import lead_fields
    from polaris.voyage.forecast import berg_catalogue

    fields, result = lead_fields(service, departure)
    bergs = berg_catalogue(service, result.init_date) if include_icebergs else []
    footprint = esc.grounded_footprint(bergs)
    retreat = esc.projected_retreat(fields, store.land_mask, store.valid_mask, profile,
                                    origin[0], origin[1], t0_hours=t0_hours,
                                    footprint=footprint)
    return fields, footprint, retreat, bergs, result.init_date


def _stress(options, service, bergs, day) -> dict[str, dict]:
    """The particle stress test for each option, keyed by profile."""
    from polaris.routing.stress import route_stress

    return _per_corridor(options, lambda o: route_stress(
        [s.as_dict() for s in o.score.segments], day, bergs, service))


def _stress_advisories(options, stress: dict[str, dict]) -> list:
    from polaris.services.advisory import stress_advisory

    groups: dict[tuple, list[str]] = {}
    for o in options:
        s = stress[o.profile]
        groups.setdefault((s["fragility"], s["worst"]), []).append(o.profile)
    out = []
    for names in groups.values():
        item = stress_advisory(names, stress[names[0]])
        if item is not None:
            out.append(item)
    return out


def _most_robust(options, stress: dict[str, dict]) -> str | None:
    """The spec's tie-break: among options within 5% on fuel and time, the
    least fragile, when fragility actually differs between them."""
    frag = {o.profile: stress[o.profile]["fragility"] for o in options}
    if len(options) < 2 or max(frag.values()) - min(frag.values()) < 0.01:
        return None
    fuel = min(o.score.fuel_tonnes for o in options)
    hours = min(o.score.duration_hours for o in options)
    near = [o for o in options if o.score.fuel_tonnes <= 1.05 * fuel
            and o.score.duration_hours <= 1.05 * hours]
    return min(near, key=lambda o: frag[o.profile]).profile if near else None


def _escape(options, fields, store, profile, destination, footprint) -> dict[str, dict]:
    """The way back to the open sea along each option, keyed by profile,
    read through `timeaware.arrival_readings` like the other arrival checks."""
    from polaris.routing import escape as esc
    from polaris.routing.timeaware import arrival_readings

    return _per_corridor(options, lambda o: esc.route_escape(
        arrival_readings([s.as_dict() for s in o.score.segments], fields),
        fields, store.land_mask, store.valid_mask, profile, destination, footprint))


def _ice_risk(options, service, departure, profile) -> dict[str, dict]:
    """The calibrated chance of ice above the limit along each option.

    The same arrival-time readings as the hull-limit check and the Polar
    Code, with the ensemble spread at each leg's cell."""
    from polaris.routing import ice_risk as ir
    from polaris.routing.timeaware import arrival_readings, lead_fields, lead_spread

    fields, result = lead_fields(service, departure)
    calib = ir.load(result.model_version)
    spread = lead_spread(result) if result.n_members else None
    return _per_corridor(options, lambda o: ir.route_risk(
        arrival_readings([s.as_dict() for s in o.score.segments], fields, spread=spread),
        float(profile.max_sic), calib, result.init_date))


def _ice_risk_advisories(options, risk: dict[str, dict], profile) -> list:
    """One advisory per distinct worst leg, naming every route in it."""
    from polaris.services.advisory import ice_risk_advisory

    groups: dict[tuple, list[str]] = {}
    for o in options:
        s = risk[o.profile]
        groups.setdefault((str(s.get("worst")), s.get("expected_km_above")), []).append(o.profile)
    out = []
    for names in groups.values():
        item = ice_risk_advisory(names, risk[names[0]], profile)
        if item is not None:
            out.append(item)
    return out


def _escape_advisories(options, escape: dict[str, dict]) -> list:
    """One advisory per distinct escape outcome, naming every route in it."""
    from polaris.services.advisory import escape_advisory

    groups: dict[tuple, list[str]] = {}
    for o in options:
        s = escape[o.profile]
        key = (s["cut_off"], s["cut_off_km"], s["longest_hours"], s["km_beyond_a_day"],
               str(s["first_cut_off"]), str(s["longest"]))
        groups.setdefault(key, []).append(o.profile)
    out = []
    for names in groups.values():
        item = escape_advisory(names, escape[names[0]])
        if item is not None:
            out.append(item)
    return out


def _polar_code_advisories(options, polar: dict[str, dict]) -> list:
    """One advisory per distinct Polar Code outcome, naming every route in it.

    Corridors that meet the same worst ice with the same outcome describe
    one fact; three copies of it would only bury the other advisories.
    """
    groups: dict[tuple, list[str]] = {}
    for o in options:
        s = polar[o.profile]
        if s["level"] not in ("elevated", "special"):
            continue
        w = s["worst"]
        key = (s["level"], s["rio_min"], w["lat"], w["lon"], w["at_hours"],
               s["km"]["elevated"], s["km"]["special"])
        groups.setdefault(key, []).append(o.profile)
    out = []
    for names in groups.values():
        item = polar_code_advisory(names, polar[names[0]])
        if item is not None:
            out.append(item)
    return out


def _time_notes_as_advisories(notes, profile) -> list:
    from polaris.services.advisory import AdvisoryItem

    out = []
    for kind, prof, first in notes:
        where = (f"{first['sic']:.0%} ice at T+{first['at_hours']:.0f} h "
                 f"(forecast lead {first['lead_day']})")
        if kind == "replanned":
            out.append(AdvisoryItem(
                code="REPLANNED_FOR_ARRIVAL_TIME", severity=Severity.INFO,
                title=f"{prof} corridor planned against the ice at arrival time",
                message=(f"On the day-1 ice this corridor would have met {where}, "
                         f"above the {profile.max_sic:.0%} limit for a "
                         f"{profile.ice_class.value}, by the time the ship got "
                         f"there. It was replanned under the same objective "
                         f"against the forecast at arrival times."),
                lat=first["lat"], lon=first["lon"],
                evidence={"profile": prof, **first}))
        else:
            out.append(AdvisoryItem(
                code="NO_SAFE_ROUTE_FOR_PROFILE", severity=Severity.WARNING,
                title=f"No safe {prof} corridor at arrival times",
                message=(f"Every {prof} corridor meets ice above this hull's "
                         f"{profile.max_sic:.0%} limit by the time the ship "
                         f"would reach it - first {where}. It is not offered: "
                         f"all corridors must stay inside the hard limits."),
                lat=first["lat"], lon=first["lon"],
                evidence={"profile": prof, **first}))
    return out


@router.post("/optimize", response_model=RouteResponse,
             summary="Plan alternative routes with fuel, time and risk figures")
def optimize(
    payload: RouteRequest, service: Inference, db: DbSession, user: OptionalUser,
) -> RouteResponse:
    """Plan one route per weight profile over the forecast ice field.

    Returns up to three genuinely different options with the numbers a
    navigator needs to choose between them, plus rule-based advisories with
    traceable evidence. Fuel and risk are parametric estimates, labelled as
    such in the advisory text.

    Errors: 404 if the ship_id is unknown; 422 if either endpoint is outside
    the grid or on land; 409 if no navigable route exists for that hull.
    """
    grid = get_grid()
    vessel_row, profile = resolve_vessel(db, payload.ship_id)

    for label, point in (("origin", payload.origin), ("destination", payload.destination)):
        if not grid.contains_lonlat(point.lon, point.lat):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"error": "OUT_OF_DOMAIN",
                        "message": (f"The {label} ({point.lat}, {point.lon}) is outside "
                                    f"the Antarctic grid, which reaches to about 40 S.")},
            )
    require_distinct_cells(payload.origin, payload.destination)
    require_date_in_store(service, payload.departure_date)

    with Timer() as timer:
        store = service.store
        sic, forecast_date, source, model_version = _field_for(
            service, payload.departure_date, payload.lead_day)
        berg_xy, berg_ids, berg_len = _berg_positions(
            service, forecast_date, payload.include_icebergs)

        berg_field = None
        if payload.include_icebergs and payload.use_iceberg_posterior:
            berg_field = service.iceberg_hazard_field(forecast_date)
            if berg_field is None:
                log.warning("Posterior hazard field unavailable; falling back "
                            "to the fixed exclusion radius.")

        # The way back to the open sea, on the ice each cell will have when
        # the ship reaches it. Priced into every plan below, never blocked on.
        lead_ice, footprint, retreat, bergs_now, issue_day = _retreat_for(
            service, payload.departure_date, profile, store,
            (payload.origin.lon, payload.origin.lat),
            include_icebergs=payload.include_icebergs)

        try:
            options = plan_routes(
                sic=sic, land_mask=store.land_mask, valid_mask=store.valid_mask,
                vessel=profile,
                origin=(payload.origin.lon, payload.origin.lat),
                destination=(payload.destination.lon, payload.destination.lat),
                berg_positions=berg_xy, berg_sizes_km=berg_len,
                profiles=payload.profiles,
                diversify=payload.diversify, berg_probability=berg_field,
                berg_block_probability=payload.berg_block_probability,
                escape_hours=retreat,
            )
            options, time_notes, projected = _time_safe(
                options, service=service, departure=payload.departure_date,
                profile=profile, store=store,
                origin=(payload.origin.lon, payload.origin.lat),
                destination=(payload.destination.lon, payload.destination.lat),
                berg_xy=berg_xy, berg_len=berg_len, berg_field=berg_field,
                block_p=payload.berg_block_probability, escape_hours=retreat)
            if not options:
                # Every corridor is illegal by the time the ship would sail
                # it. The advisory route below is then drawn on the ice at
                # arrival time, so it locates the closure where it will be.
                if projected is not None:
                    sic = projected
                raise astar.NoRouteFound(
                    "No corridor stays inside the hull's limit at the times "
                    "the ship would reach it.")
        except astar.NoRouteFound as exc:
            # A refusal is true but not useful on its own: the navigator still
            # has to decide something, and "closed" does not say closed by
            # what, by how much, or where. Lift the constraints in order and
            # show the closure instead of hiding behind it.
            relaxed = plan_relaxed(
                sic=sic, land_mask=store.land_mask, valid_mask=store.valid_mask,
                vessel=profile,
                origin=(payload.origin.lon, payload.origin.lat),
                destination=(payload.destination.lon, payload.destination.lat),
                berg_positions=berg_xy, berg_sizes_km=berg_len,
                berg_probability=berg_field,
                berg_block_probability=payload.berg_block_probability)

            if not relaxed.found:
                log_prediction(db, "/routes/optimize", timer.elapsed_ms, user=user,
                               success=False, error=str(exc),
                               data_source=source.value)
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={"error": "NO_ROUTE_FOUND", "message": relaxed.reason,
                            "detail": {"ice_class": profile.ice_class.value,
                                       "max_sic": profile.max_sic,
                                       "forecast_date": forecast_date.isoformat(),
                                       "hint": ("The obstruction is land or the "
                                                "domain edge, not a limit that "
                                                "could be relaxed.")}},
                ) from exc

            log_prediction(db, "/routes/optimize", timer.elapsed_ms, user=user,
                           success=True, data_source=source.value,
                           request_summary={"ship_id": payload.ship_id,
                                            "relaxed": relaxed.relaxed})
            return _relaxed_response(payload, vessel_row, forecast_date, source,
                                     model_version, relaxed, profile,
                                     timer.elapsed_ms)

        advisories = list(_time_notes_as_advisories(time_notes, profile))

        # IMO POLARIS along each corridor, on exactly the arrival-time ice the
        # hull-limit check above just read.
        polar = _polar_code(options, service, payload.departure_date, profile)
        advisories.extend(_polar_code_advisories(options, polar))
        escape = _escape(options, lead_ice, store, profile,
                         (payload.destination.lon, payload.destination.lat), footprint)
        advisories.extend(_escape_advisories(options, escape))
        ice_chance = _ice_risk(options, service, payload.departure_date, profile)
        advisories.extend(_ice_risk_advisories(options, ice_chance, profile))
        stress = _stress(options, service, bergs_now, issue_day)
        advisories.extend(_stress_advisories(options, stress))

        for option in options:
            advisories.extend(advisories_for_route(
                option, profile, forecast_date, payload.lead_day,
                source.value, berg_ids))
            # The closure test, run along the corridor rather than at a
            # single position. High concentration alone did not detect the
            # 2013 besetment; having nowhere left to withdraw to did.
            beset = besetment_along_route(option, sic, profile)
            if beset is not None:
                advisories.append(beset)
        trade_off = compare_advisory(options)
        if trade_off is not None:
            advisories.append(trade_off)

        # Deduplicate by advisory_id, preserving the worst-first ordering.
        seen: set[str] = set()
        unique = []
        for item in advisories:
            if item.advisory_id in seen:
                continue
            seen.add(item.advisory_id)
            unique.append(item)

        route_ids: dict[str, str | None] = {o.profile: None for o in options}
        if payload.persist:
            route_ids = _persist(db, options, vessel_row, forecast_date,
                                 payload.lead_day, source, unique)

        # The counterfactual every saving is quoted against. It is planned on
        # climatology and scored on the same field the options were scored on,
        # so the only difference between it and them is what the planner knew.
        baseline = Baseline(False, None, None, 0, "Baseline not requested.")
        if payload.include_baseline:
            baseline = plan_baseline(
                climatology=store.climatology_for(forecast_date),
                actual=sic, land_mask=store.land_mask,
                valid_mask=store.valid_mask, vessel=profile,
                origin=(payload.origin.lon, payload.origin.lat),
                destination=(payload.destination.lon, payload.destination.lat))

        response = RouteResponse(
            request=payload,
            vessel=VesselOut.model_validate(vessel_row),
            forecast_date=forecast_date, lead_day=payload.lead_day,
            options=[_option_out(o, route_ids.get(o.profile),
                                 payload.include_segments,
                                 saving_against(baseline, o.score.fuel_tonnes,
                                                o.score.duration_hours),
                                 polar_code=polar[o.profile],
                                 escape=escape[o.profile],
                                 ice_risk=ice_chance[o.profile],
                                 stress=stress[o.profile])
                     for o in options],
            baseline=baseline.as_dict(),
            comparison={**compare(options), "most_robust": _most_robust(options, stress)},
            advisories=[AdvisoryOut(**a.as_dict()) for a in unique],
            iceberg_count=len(berg_xy),
            computation_ms=round(timer.elapsed_ms, 1),
            meta=build_meta(source, model_version, notes=(
                "Fuel and risk are parametric estimates from a documented vessel "
                "model, not certified naval-architecture calculations. Routing is "
                "decision support for a human navigator.")),
        )
    response.computation_ms = round(timer.elapsed_ms, 1)
    log_prediction(db, "/routes/optimize", timer.elapsed_ms,
                   model_kind="seaice_convlstm", model_version=model_version,
                   user=user, data_source=source.value,
                   request_summary={"ship_id": payload.ship_id,
                                    "lead_day": payload.lead_day,
                                    "n_options": len(options)})
    return response


def _persist(db, options, vessel_row: Vessel, forecast_date: date, lead_day: int,
             source: DataSource, advisories) -> dict[str, str]:
    """Save routes and their advisories. Returns profile -> route_id."""
    mapping: dict[str, str] = {}
    for option in options:
        route_id = f"RT-{uuid.uuid4().hex[:12]}"
        score = option.score
        row = Route(
            route_id=route_id, voyage_id=None,
            profile=RouteProfile(option.profile), forecast_date=forecast_date,
            lead_day=lead_day, distance_km=score.distance_km,
            duration_hours=score.duration_hours, fuel_tonnes=score.fuel_tonnes,
            risk_score=score.risk_score, max_sic=score.max_sic,
            mean_sic=score.mean_sic, closest_iceberg_km=score.closest_iceberg_km,
            data_source=source, waypoints=option.waypoints,
            segment_stats=[s.as_dict() for s in score.segments[:400]],
        )
        db.add(row)
        db.flush()
        mapping[option.profile] = route_id
        for item in advisories:
            db.add(Advisory(
                advisory_id=f"{item.advisory_id}-{route_id[-6:]}",
                route_id=row.id, severity=item.severity, code=item.code,
                title=item.title, message=item.message, lat=item.lat, lon=item.lon,
                valid_from=forecast_date, valid_to=forecast_date,
                evidence=item.evidence, generated_by="rules",
            ))
    db.commit()
    return mapping


@router.post("/reroute", response_model=RerouteResponse,
             summary="Recompute from the vessel's current position")
def reroute(
    payload: RerouteRequest, service: Inference, db: DbSession, user: OptionalUser,
) -> RerouteResponse:
    """Mid-voyage re-plan.

    Recomputes from `current_position` on the current cost grid and, when
    `original_route_id` is supplied, returns the delta against the route being
    replaced along with a reason naming what changed.
    """
    grid = get_grid()
    _, profile = resolve_vessel(db, payload.ship_id)

    for label, point in (("current_position", payload.current_position),
                         ("destination", payload.destination)):
        if not grid.contains_lonlat(point.lon, point.lat):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"error": "OUT_OF_DOMAIN",
                        "message": f"The {label} is outside the Antarctic grid."})
    require_distinct_cells(payload.current_position, payload.destination,
                           ("current position", "destination"))
    require_date_in_store(service, payload.departure_date)

    with Timer() as timer:
        store = service.store
        sic, forecast_date, source, model_version = _field_for(
            service, payload.departure_date, payload.lead_day)
        berg_xy, berg_ids, berg_len = _berg_positions(service, forecast_date, True)

        try:
            options = plan_routes(
                sic=sic, land_mask=store.land_mask, valid_mask=store.valid_mask,
                vessel=profile,
                origin=(payload.current_position.lon, payload.current_position.lat),
                destination=(payload.destination.lon, payload.destination.lat),
                berg_positions=berg_xy, berg_sizes_km=berg_len,
                profiles=[payload.profile],
            )
        except astar.NoRouteFound as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"error": "NO_ROUTE_FOUND", "message": str(exc)}) from exc

        new_option = options[0]
        original_row = None
        if payload.original_route_id:
            original_row = db.scalar(
                select(Route).where(Route.route_id == payload.original_route_id))

        delta: dict[str, float] = {}
        if original_row is not None:
            delta = {
                "distance_km": round(new_option.score.distance_km
                                     - original_row.distance_km, 2),
                "duration_hours": round(new_option.score.duration_hours
                                        - original_row.duration_hours, 2),
                "fuel_tonnes": round(new_option.score.fuel_tonnes
                                     - original_row.fuel_tonnes, 3),
                "risk_score": round(new_option.score.risk_score
                                    - original_row.risk_score, 1),
            }

        reason = _reroute_reason(new_option, berg_ids, payload.trigger, forecast_date)
        advisories = advisories_for_route(new_option, profile, forecast_date,
                                          payload.lead_day, source.value, berg_ids)

        original_out = None
        if original_row is not None:
            original_out = RouteOptionOut(
                route_id=original_row.route_id, profile=original_row.profile.value,
                waypoints=original_row.waypoints,
                distance_km=original_row.distance_km,
                duration_hours=original_row.duration_hours,
                fuel_tonnes=original_row.fuel_tonnes,
                risk_score=original_row.risk_score,
                risk_band=risk_band(original_row.risk_score),
                max_sic=original_row.max_sic, mean_sic=original_row.mean_sic,
                heavy_ice_km=0.0,
                closest_iceberg_km=original_row.closest_iceberg_km,
                mean_speed_kn=(original_row.distance_km
                               / max(original_row.duration_hours, 1e-9) / 1.852),
                risk_breakdown={}, weights={}, diversified=False,
            )

        response = RerouteResponse(
            trigger=payload.trigger, reason=reason,
            new_route=_option_out(new_option, None, False),
            original=original_out, delta=delta,
            advisories=[AdvisoryOut(**a.as_dict()) for a in advisories],
            meta=build_meta(source, model_version),
        )
    log_prediction(db, "/routes/reroute", timer.elapsed_ms, user=user,
                   data_source=source.value,
                   request_summary={"trigger": payload.trigger,
                                    "ship_id": payload.ship_id})
    return response


def _reroute_reason(option, berg_ids: list[str], trigger: str,
                    forecast_date: date) -> str:
    score = option.score
    parts = [f"Recomputed from the current position on the {forecast_date.isoformat()} "
             f"cost grid (trigger: {trigger})."]
    if score.max_sic >= 0.6:
        parts.append(f"The new track peaks at {score.max_sic:.0%} concentration over "
                     f"{score.heavy_ice_km:.0f} km of heavy ice.")
    else:
        parts.append(f"The new track stays below {max(score.max_sic, 0.01):.0%} "
                     f"concentration throughout.")
    if score.closest_iceberg_km is not None and berg_ids:
        parts.append(f"Closest tracked iceberg is {score.closest_iceberg_km:.0f} km off "
                     f"track ({', '.join(berg_ids[:3])}).")
    parts.append(f"Risk {score.risk_score:.0f}/100 ({risk_band(score.risk_score)}).")
    return " ".join(parts)


@router.get("/{route_id}", response_model=RouteOptionOut,
            summary="Retrieve a persisted route")
def get_route(route_id: str, db: DbSession,
              include_segments: bool = Query(False)) -> RouteOptionOut:
    row = db.scalar(select(Route).where(Route.route_id == route_id))
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "ROUTE_NOT_FOUND",
                    "message": f"No stored route with id {route_id!r}. Routes are "
                               f"only stored when the request sets persist=true."})
    return RouteOptionOut(
        route_id=row.route_id, profile=row.profile.value, waypoints=row.waypoints,
        distance_km=row.distance_km, duration_hours=row.duration_hours,
        fuel_tonnes=row.fuel_tonnes, risk_score=row.risk_score,
        risk_band=risk_band(row.risk_score), max_sic=row.max_sic,
        mean_sic=row.mean_sic, heavy_ice_km=0.0,
        closest_iceberg_km=row.closest_iceberg_km,
        mean_speed_kn=row.distance_km / max(row.duration_hours, 1e-9) / 1.852,
        risk_breakdown={}, weights={}, diversified=False,
        segments=row.segment_stats if include_segments else None,
    )


@router.post("/conflicts", response_model=ConflictResponse,
             summary="Space-time conflicts between a track and drifting icebergs")
def conflicts(payload: ConflictRequest, service: Inference,
              db: DbSession) -> ConflictResponse:
    """Closest point of approach, and time to it, for every berg that matters.

    A route is checked in TIME, not just in space. Each waypoint carries the
    hours the vessel model says it takes to get there, each berg carries a
    forecast track, and the two are put on one clock. A berg sitting on your
    line is harmless if you pass two days before it arrives, and this is what
    tells them apart.

    `cpa_km` is the closest the hull comes to the berg's forecast position.
    `tcpa_hours` is when. `inside_r90` says the track passes within the berg's
    90% credible radius, which is a calibrated statement about where the berg
    probably is, not a collision probability. We do not publish one of those:
    it would need the berg's directional distribution and the hull's own
    position error, and inventing it would undo the point of calibrating the
    radii.
    """
    vessel, profile = resolve_vessel(db, payload.ship_id)
    require_date_in_store(service, payload.departure_date)

    with Timer() as timer:
        sic, forecast_date, source, model_version = _field_for(
            service, payload.departure_date, payload.lead_day)

        # Score the supplied track with this hull so the clock reflects how
        # fast it actually moves through the ice on that day, not a nominal
        # service speed.
        grid = get_grid()
        cells = []
        for wp in payload.waypoints:
            r, c = grid.lonlat_to_rowcol(wp.lon, wp.lat)
            cell = (int(r), int(c))
            if not cells or cells[-1] != cell:
                cells.append(cell)
        if len(cells) < 2:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error": "TRACK_TOO_SHORT",
                        "message": "The waypoints collapse to a single grid "
                                   "cell, so there is no passage to check."})

        from polaris.routing.ice_cost import build_cost_grid
        from polaris.routing.scoring import score_route

        store = service.store
        cost = build_cost_grid(sic, store.land_mask, store.valid_mask,
                               profile, "BALANCED")
        score = score_route(cells, cost, profile, has_icebergs=False)
        segments = [s.as_dict() for s in score.segments]

        # Screen the catalogue at the DEPARTURE day, not the forecast valid
        # day. BYU/NIC reports most bergs weekly, so asking for positions one
        # day later pushes the anchor offset past the rollout horizon and
        # silently drops all but the handful tracked daily. The bergs' future
        # positions come from their own drift forecasts below, which is where
        # the time dimension belongs anyway.
        #
        # The wider screening horizon is for the same reason: a berg last
        # fixed six days ago is still the best information available about it,
        # and refusing to consider it would leave a real hazard off the board.
        depart_day = service.forecast(payload.departure_date).init_date
        try:
            bergs_now = service.iceberg_positions_on(depart_day, horizon_days=10)
        except Exception as exc:
            log.warning("Iceberg catalogue unavailable: %s", exc)
            bergs_now = []

        # `iceberg_positions_on` returns positions only. A bridge display
        # needs the berg's size to judge a conflict at all, so join the
        # registry back on in one query rather than per berg.
        if bergs_now:
            ids = [b["iceberg_id"] for b in bergs_now]
            meta = {
                v.iceberg_id: v for v in db.scalars(
                    select(Iceberg).where(Iceberg.iceberg_id.in_(ids))).all()
            }
            # Grounded state is derived from observed mobility, not stored,
            # so reuse the registry's own definition rather than inventing a
            # second one that could disagree with the icebergs endpoint.
            from datetime import timedelta as _td

            from polaris.api.routers.icebergs import (
                GROUNDED_LOOKBACK_DAYS, _is_grounded,
            )

            recent = db.scalars(
                select(IcebergFix)
                .where(IcebergFix.iceberg_pk.in_([v.id for v in meta.values()]),
                       IcebergFix.is_prediction.is_(False),
                       IcebergFix.observed_at
                       >= depart_day - _td(days=GROUNDED_LOOKBACK_DAYS),
                       IcebergFix.observed_at <= depart_day)
                .order_by(IcebergFix.iceberg_pk, IcebergFix.observed_at)
            ).all()
            by_pk: dict[int, list] = {}
            for fix in recent:
                by_pk.setdefault(fix.iceberg_pk, []).append(fix)

            for b in bergs_now:
                berg = meta.get(b["iceberg_id"])
                if berg is not None:
                    b["length_km"] = berg.length_km
                    b["width_km"] = berg.width_km
                    b["draft_m"] = berg.draft_m
                    b["is_grounded"] = _is_grounded(by_pk.get(berg.id, []))

        found = find_conflicts(
            segments, depart_day, bergs_now, service,
            horizon_days=payload.horizon_days, max_bergs=payload.max_bergs)

    log_prediction(db, "/routes/conflicts", timer.ms,
                   request_summary={"ship_id": payload.ship_id,
                                    "waypoints": len(payload.waypoints),
                                    "conflicts": len(found)},
                   data_source=source.value)

    return ConflictResponse(
        departure_date=forecast_date,
        total_hours=round(score.duration_hours, 2),
        conflicts=found,
        screened=len(bergs_now),
        quantity="closest point of approach against the forecast berg position",
        not_a_claim_about="the probability of collision",
        meta=build_meta(source, model_version=model_version, notes=(
            "Berg tracks from the hybrid drift model; credible radii from the "
            "particle filter, with a moving berg's r90 widened by the conformal "
            "factor verified on held-out tracks (a grounded berg's is kept as "
            "the filter gives it). The passage clock uses this hull's speed "
            "through the forecast ice.")),
    )


def _berg_envelopes(service, berg_ids: list[str], depart_day: date,
                    horizon_days: int) -> list[dict]:
    """Forecast track and credible radii for each named berg.

    Built straight from the catalogue rather than from a prior conflict
    check, so a diversion can be planned from berg ids alone.
    """
    try:
        catalogue = service.iceberg_positions_on(depart_day, horizon_days=10)
    except Exception as exc:
        log.warning("Iceberg catalogue unavailable for avoidance: %s", exc)
        return []

    by_id = {b["iceberg_id"]: b for b in catalogue}
    out: list[dict] = []
    for berg_id in berg_ids:
        berg = by_id.get(berg_id)
        if berg is None:
            log.info("Berg %s is not in the catalogue at %s; cannot avoid what "
                     "we cannot locate.", berg_id, depart_day)
            continue
        # Dated from departure, without look-ahead assimilation: the same
        # forecast the conflict check used, so the envelope avoids the berg
        # where the warning said it would be.
        track, posterior = berg_forecast_since(service, berg_id, depart_day,
                                               horizon_days)
        out.append({
            "iceberg_id": berg_id,
            "anchor_lat": float(berg["lat"]), "anchor_lon": float(berg["lon"]),
            # The exclusion is built around the ice, not around the pin.
            "length_km": float(berg.get("length_km") or 0.0),
            "track": track, "posterior": posterior,
        })
    return out


@router.post("/avoid", response_model=AvoidResponse,
             summary="Plan a passage that keeps clear of named icebergs")
def avoid(payload: AvoidRequest, service: Inference, db: DbSession,
          user: OptionalUser) -> AvoidResponse:
    """Divert around specific bergs, and verify that the result actually does.

    The named bergs become a HARD exclusion built from the swept envelope of
    their forecast tracks, each point inflated by that lead's calibrated r90.
    Unlike the ordinary berg treatments this cannot be traded against fuel or
    time at any weighting: an instruction to keep clear of a named berg is not
    a preference.

    The returned track is then put back through the same space-time conflict
    check that raised the warning. If any named berg is still inside its
    credible radius the envelope is widened and the search runs again. The
    route is only reported as clear when the conflict engine agrees it is.

    `found: false` is a real answer, not an error: it means no route exists
    that keeps this hull clear of those bergs today, and the navigator needs
    to know that rather than be handed something that merely looks like a
    solution.
    """
    grid = get_grid()
    _, profile = resolve_vessel(db, payload.ship_id)

    for label, point in (("origin", payload.origin),
                         ("destination", payload.destination)):
        if not grid.contains_lonlat(point.lon, point.lat):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error": "OUT_OF_DOMAIN",
                        "message": f"The {label} is outside the Antarctic grid."})
    require_distinct_cells(payload.origin, payload.destination)
    require_date_in_store(service, payload.departure_date)

    # A diversion from mid-passage: the part already sailed is kept exactly
    # as it was, and the route returned is the whole voyage, so its totals,
    # its risk and the passage clock all describe the route actually sailed.
    history: list[tl.TimedSegment] = []
    if payload.sailed_segments:
        try:
            history = tl.from_scored_segments(payload.sailed_segments, t_start=0.0)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error": "BAD_SAILED_SEGMENTS",
                        "message": f"The sailed segments cannot be read: {exc}"})
        end_lat, end_lon = tl.destination(history)
        gap = float(haversine_km(payload.origin.lon, payload.origin.lat,
                                 end_lon, end_lat))
        if gap > ENDPOINT_TOLERANCE_KM:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error": "SAILED_TRACK_MISMATCH",
                        "message": (f"The sailed track ends {gap:.0f} km from the "
                                    "origin; a diversion starts where the vessel is.")})
    elapsed = tl.end_time(history)

    with Timer() as timer:
        store = service.store
        sic, forecast_date, source, model_version = _field_for(
            service, payload.departure_date, payload.lead_day)
        depart_day = service.forecast(payload.departure_date).init_date

        envelopes = _berg_envelopes(service, payload.iceberg_ids, depart_day,
                                    payload.horizon_days)
        if not envelopes:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": "ICEBERG_NOT_FOUND",
                        "message": ("None of the requested icebergs are in the "
                                    "catalogue for this date, so no exclusion "
                                    "can be built around them."),
                        "detail": {"requested": payload.iceberg_ids,
                                   "departure": depart_day.isoformat()}})

        berg_xy, berg_ids, berg_len = _berg_positions(service, forecast_date, True)
        try:
            bergs_now = service.iceberg_positions_on(depart_day, horizon_days=10)
        except Exception:
            bergs_now = []

        named = set(payload.iceberg_ids)

        def verifier(segments: list[dict]) -> list[str]:
            """Ids of named bergs still inside their credible radius."""
            found = find_conflicts(segments, depart_day, bergs_now, service,
                                   horizon_days=payload.horizon_days,
                                   max_bergs=max(len(named) + 4, 8),
                                   t0_hours=elapsed)
            return [c["iceberg_id"] for c in found
                    if c["iceberg_id"] in named and c.get("inside_safety")]

        # The exclusion only needs to hold for as long as the hull could still
        # be in the area, so bound it by a generous estimate of the passage.
        horizon_hours = float(payload.horizon_days) * 24.0

        _, _, retreat, _, _ = _retreat_for(
            service, payload.departure_date, profile, store,
            (payload.origin.lon, payload.origin.lat), t0_hours=elapsed)
        result = plan_clear_route(
            sic=sic, land_mask=store.land_mask, valid_mask=store.valid_mask,
            vessel=profile,
            origin=(payload.origin.lon, payload.origin.lat),
            destination=(payload.destination.lon, payload.destination.lat),
            conflicts=envelopes, horizon_hours=horizon_hours,
            profile=payload.profile, berg_positions=berg_xy,
            berg_sizes_km=berg_len, verifier=verifier, escape_hours=retreat,
        )

        route_out = None
        advisories: list = []
        # A partial result carries a real track: the widest berth available.
        # It is returned so the navigator has something to act on, flagged so
        # nothing mistakes it for a verified-clear corridor.
        if result.score is not None:
            data = result.score.as_dict(include_segments=True)
            waypoints = result.waypoints or []
            if history:
                new = data["segments"]
                legs = connector_leg(tl.destination(history),
                                     (new[0]["from_lon"], new[0]["from_lat"]),
                                     sic, profile) + new
                track = tl.join(history, tl.from_scored_segments(legs, t_start=elapsed))
                data = {**data, **tl.totals(track), **tl.score(track, profile),
                        "segments": [s.as_dict() for s in track]}
                waypoints = ([[round(track[0].from_lon, 5), round(track[0].from_lat, 5)]]
                             + [[round(s.to_lon, 5), round(s.to_lat, 5)] for s in track])
            route_out = RouteOptionOut(
                route_id=None, profile=payload.profile,
                waypoints=waypoints,
                distance_km=data["distance_km"],
                duration_hours=data["duration_hours"],
                fuel_tonnes=data["fuel_tonnes"], risk_score=data["risk_score"],
                risk_band=risk_band(data["risk_score"]),
                max_sic=data["max_sic"], mean_sic=data["mean_sic"],
                heavy_ice_km=data["heavy_ice_km"],
                closest_iceberg_km=data["closest_iceberg_km"],
                mean_speed_kn=data["mean_speed_kn"],
                risk_breakdown=data["risk_breakdown"],
                weights={}, diversified=False,
                segments=data.get("segments") if payload.include_segments else None,
            )

    log_prediction(db, "/routes/avoid", timer.elapsed_ms, user=user,
                   data_source=source.value, success=result.found,
                   request_summary={"ship_id": payload.ship_id,
                                    "iceberg_ids": payload.iceberg_ids,
                                    "attempts": result.attempts,
                                    "found": result.found})

    return AvoidResponse(
        found=result.found, partial=result.partial,
        achieved_km=round(result.achieved_km, 1), route=route_out,
        avoided_ids=result.avoided_ids, residual_ids=result.residual_ids,
        clearance_km=round(result.clearance_km, 1), attempts=result.attempts,
        excluded_cells=result.excluded_cells, reason=result.reason,
        advisories=[AdvisoryOut(**a.as_dict()) for a in advisories],
        meta=build_meta(source, model_version, notes=(
            "The exclusion is the swept envelope of each berg's forecast "
            "track inflated by its calibrated r90, and the returned track was "
            "re-checked against the conflict engine before being returned.")),
    )
