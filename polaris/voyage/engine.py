"""The voyage: sail a planned route through the forecast, and decide with the
navigator when it should change.

THE ONE RULE
------------
Nothing in this module changes the active route except `decide(..., approve
=True)`. The monitor can find a hazard, the engine can plan a replacement
and hold it as a proposal, and the voyage can refuse to sail on into a hard
violation - but the route the ship is following changes only when a person
approves the change. "Replan triggered" is never the same thing as "route
changed", and the state and the event history both keep them apart.

STATES
------
  NORMAL                       the remaining route is clear
  WATCH                        legal, but something ahead is worth watching
  REPLAN_RECOMMENDED           a soft threshold is crossed; a proposal is due
                               once the post-decision cooldown has run
  AWAITING_NAVIGATOR_APPROVAL  a replacement is planned and held; the active
                               route is unchanged; the clock is held
  ROUTE_INVALID                the route ahead breaks a hard constraint and
                               the navigator has declined the replacement:
                               the ship does not sail on into it, and another
                               decision is required
  NO_SAFE_ROUTE                the route ahead breaks a hard constraint and
                               no replacement satisfies them either
  ARRIVED

A navigator decision is recorded as REROUTE_APPROVED or REROUTE_REJECTED in
`last_decision` and the event history; the state then moves on.

WHAT A DIVERSION IS
-------------------
Whatever corridor the navigator chose at departure, a replacement is planned
under the safest-route criteria (`REROUTE_OBJECTIVE`), from the ship's
current position, with every berg's safety zone - half-length, 90% credible
radius and standoff - as a hard constraint rather than a cost. The route a
navigator approves therefore becomes the passage's safest route, and the
console shows it as exactly that: one option, "Safest (Rerouted)", in place
of the safest corridor planned at departure. Until a diversion is approved
nothing about the planned options changes.

NOT FLAPPING
------------
Checks run every `check_interval_h` of simulated time, never every frame.
A soft finding the navigator has declined, or that has no better
alternative, is acknowledged and does not raise the question again unless it
ESCALATES: a higher level, or a berg clearance that has shrunk by more than
`material_delta_km`. After any decision, soft triggers wait out
`cooldown_h` before another proposal. Leaving WATCH needs
`clear_confirmations` consecutive clear checks. A replacement that is the
same line as the current route is not offered at all. Hard violations
override the cooldown - a safety boundary is not subject to a timer.

DETERMINISM
-----------
There is no wall clock and no randomness here. Time is hours since
departure; proposal ids are sequential. The same voyage run twice produces
the same events, proposals and routes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from enum import Enum

import numpy as np

from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.routing import astar
from polaris.routing.alternatives import plan_routes
from polaris.routing.avoidance import plan_clear_route
from polaris.routing.conflicts import find_conflicts
from polaris.routing.ice_cost import WEIGHT_PROFILES
from polaris.routing.vessels import VesselProfile, co2_tonnes
from polaris.voyage import monitor as mon
from polaris.voyage import timeline as tl

log = get_logger(__name__)

# Simulated departure time of day, matching the console's ETA convention.
DEPARTURE_HOUR_UTC = 8

# Geometry tolerances for accepting a route to sail.
ENDPOINT_TOLERANCE_KM = 40.0
MAX_STEP_KM = 40.0

# The weighting every replacement is planned under. A diversion becomes the
# passage's safest route, so it is planned the way the safest route is.
REROUTE_OBJECTIVE = "SAFETY_FIRST"
# How many times a candidate is re-planned to keep out of a berg whose safety
# zone it turned out to cross. Each round adds those bergs to the hard
# exclusion; a candidate still inside one after that is not offered.
EXTRA_BERG_ROUNDS = 2


class State(str, Enum):
    NORMAL = "NORMAL"
    WATCH = "WATCH"
    REPLAN_RECOMMENDED = "REPLAN_RECOMMENDED"
    AWAITING_NAVIGATOR_APPROVAL = "AWAITING_NAVIGATOR_APPROVAL"
    ROUTE_INVALID = "ROUTE_INVALID"
    NO_SAFE_ROUTE = "NO_SAFE_ROUTE"
    ARRIVED = "ARRIVED"


HALTED = {State.AWAITING_NAVIGATOR_APPROVAL, State.ROUTE_INVALID,
          State.NO_SAFE_ROUTE, State.ARRIVED}


class VoyageError(ValueError):
    """A request the voyage cannot honour, stated in words."""


@dataclass
class Event:
    seq: int
    type: str
    sim_hours: float
    sim_time: str
    position: tuple[float, float]
    route_version: int
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"seq": self.seq, "type": self.type,
                "sim_hours": round(self.sim_hours, 2), "sim_time": self.sim_time,
                "position": {"lat": round(self.position[0], 4),
                             "lon": round(self.position[1], 4)},
                "route_version": self.route_version, "details": self.details}


@dataclass
class Proposal:
    proposal_id: str
    created_at_hours: float
    position: tuple[float, float]
    objective: str
    trigger: list[dict]
    route: list[tl.TimedSegment]
    route_invalid_when_proposed: bool
    before: dict
    after: dict
    status: str = "pending"          # pending | approved | rejected

    def deltas(self) -> dict:
        return {
            "distance_km": round(self.after["distance_km"] - self.before["distance_km"], 1),
            "eta_hours": round(self.after["duration_hours"] - self.before["duration_hours"], 2),
            "fuel_tonnes": round(self.after["fuel_tonnes"] - self.before["fuel_tonnes"], 2),
            "co2_tonnes": round(co2_tonnes(self.after["fuel_tonnes"]
                                           - self.before["fuel_tonnes"]), 2),
        }

    def as_dict(self, include_route: bool = True) -> dict:
        out = {
            "proposal_id": self.proposal_id,
            "created_at_hours": round(self.created_at_hours, 2),
            "position": {"lat": round(self.position[0], 4),
                         "lon": round(self.position[1], 4)},
            "objective": self.objective, "trigger": self.trigger,
            "route_invalid_when_proposed": self.route_invalid_when_proposed,
            "before": self.before, "after": self.after, "deltas": self.deltas(),
            "status": self.status,
        }
        if include_route:
            out["route"] = {"segments": [s.as_dict() for s in self.route],
                            "totals": tl.totals(self.route),
                            "replaced_from_hours": round(self.created_at_hours, 2)}
        return out


def _risk_summary(assessment: mon.Assessment) -> dict:
    return {"level": assessment.level,
            "min_berg_clearance_km": (None if assessment.min_berg_clearance_km is None
                                      else round(assessment.min_berg_clearance_km, 1)),
            "max_sic_ahead": (None if assessment.max_sic_ahead is None
                              else round(assessment.max_sic_ahead, 3)),
            "hazards": len(assessment.at_least("watch"))}


def connector_leg(here: tuple[float, float], to_lonlat: tuple[float, float],
                  field_now, vessel: VesselProfile) -> list[dict]:
    """A short leg from the ship to the first cell centre of a new path.

    `here` is (lat, lon); `to_lonlat` is (lon, lat). The router plans cell to
    cell, and the ship is rarely at a cell centre. Without this leg the
    replacement would start up to half a cell away from where the ship
    actually is.
    """
    km = float(haversine_km(here[1], here[0], to_lonlat[0], to_lonlat[1]))
    if km < 0.01:
        return []
    r, c = (int(v) for v in get_grid().lonlat_to_rowcol(here[1], here[0]))
    sic = float(np.nan_to_num(field_now[r, c], nan=0.0)) if field_now is not None else 0.0
    sic = min(sic, vessel.max_sic)
    hours = km * float(vessel.hours_per_km(sic))
    return [{"from_lat": here[0], "from_lon": here[1],
             "to_lat": to_lonlat[1], "to_lon": to_lonlat[0],
             "distance_km": km, "hours": hours,
             "fuel_tonnes": km * float(vessel.tonnes_per_km(sic)),
             "sic": sic,
             "speed_kn": float(vessel.service_speed_kn * vessel.speed_factor(sic))}]


def validate_route_geometry(track: list[tl.TimedSegment],
                            origin: tuple[float, float],
                            destination: tuple[float, float]) -> None:
    """Refuse to sail a route that is not a route.

    `origin` and `destination` are (lon, lat). The checks are the geometric
    invariants every route must satisfy whoever planned it: it starts where
    the voyage starts, ends where it ends, is continuous, takes time, and has
    no step longer than one diagonal grid cell.
    """
    if not track:
        raise VoyageError("The route has no segments.")
    for s in track:
        for v in (s.from_lat, s.from_lon, s.to_lat, s.to_lon, s.t0, s.t1):
            if not np.isfinite(v):
                raise VoyageError("The route contains a non-finite value.")
        if not (-90 <= s.from_lat <= 90 and -90 <= s.to_lat <= 90):
            raise VoyageError("The route contains an impossible latitude.")
        if s.t1 < s.t0:
            raise VoyageError("The route goes backwards in time.")
        step = float(haversine_km(s.from_lon, s.from_lat, s.to_lon, s.to_lat))
        if step > MAX_STEP_KM:
            raise VoyageError(f"The route jumps {step:.0f} km in one step.")
    for a, b in zip(track[:-1], track[1:]):
        if abs(a.to_lat - b.from_lat) > 1e-6 or abs(a.to_lon - b.from_lon) > 1e-6:
            raise VoyageError("The route is not continuous.")
    if tl.end_time(track) <= tl.start_time(track):
        raise VoyageError("The route takes no time to sail.")
    o = tl.origin(track)
    d = tl.destination(track)
    if float(haversine_km(origin[0], origin[1], o[1], o[0])) > ENDPOINT_TOLERANCE_KM:
        raise VoyageError("The route does not start at the voyage origin.")
    if float(haversine_km(destination[0], destination[1], d[1], d[0])) > ENDPOINT_TOLERANCE_KM:
        raise VoyageError("The route does not end at the voyage destination.")


def validate_hull_limit(track: list[tl.TimedSegment], vessel: VesselProfile) -> None:
    """Refuse a route its planner already knows breaks the hull's limit.

    Each segment carries the concentration the planner costed it at. A legal
    corridor never exceeds the hull's rated limit there; the advisory route
    drawn when no legal corridor exists does, and says so. Sailing it would
    only defer the violation to the day it enters the forecast window, so it
    is refused up front: an advisory route is for reading, not for sailing.
    """
    limit = float(vessel.max_sic)
    over = [s for s in track if s.sic is not None and float(s.sic) > limit + 1e-6]
    if over:
        worst = max(over, key=lambda s: float(s.sic))
        raise VoyageError(
            f"The route meets {float(worst.sic):.0%} ice at "
            f"{worst.to_lat:.2f}, {worst.to_lon:.2f}, above the "
            f"{limit:.0%} limit for a {vessel.ice_class.value}. No safe route: "
            f"it can be read as an advisory, not sailed.")


class Voyage:
    """One voyage, from departure to arrival, with the navigator in the loop."""

    def __init__(self, *, vessel: VesselProfile, objective: str, forecast,
                 segments: list[dict], origin: tuple[float, float],
                 destination: tuple[float, float], voyage_id: str = "",
                 check_interval_h: float = 6.0, cooldown_h: float = 12.0,
                 material_delta_km: float = 10.0, clear_confirmations: int = 2,
                 reissue=None, reroute_objective: str = REROUTE_OBJECTIVE):
        for name in (objective, reroute_objective):
            if name not in WEIGHT_PROFILES:
                raise VoyageError(f"Unknown routing objective {name!r}; expected one "
                                  f"of {sorted(WEIGHT_PROFILES)}.")
        track = tl.from_scored_segments(segments, t_start=0.0)
        validate_route_geometry(track, origin, destination)
        validate_hull_limit(track, vessel)

        self.voyage_id = voyage_id
        self.vessel = vessel
        # The weighting of the route being followed: the corridor chosen at
        # departure, then the reroute objective once a diversion is approved.
        self.objective = objective
        self.reroute_objective = reroute_objective
        self.fc = forecast
        # `reissue(day_index) -> forecast | None`: the forecast re-run on the
        # archived observation of that voyage day (a hindcast), or None when
        # the archive has no such day. Without it, one forecast issued at
        # departure serves the whole voyage.
        self._reissue = reissue
        self.forecast_policy = "daily_reissue" if reissue else "issued_at_departure"
        self._archive_end_reported = False
        self.origin_request = origin
        self.destination_request = destination
        self.check_interval_h = float(check_interval_h)
        self.cooldown_h = float(cooldown_h)
        self.material_delta_km = float(material_delta_km)
        self.clear_confirmations = int(clear_confirmations)

        self.track: list[tl.TimedSegment] = track
        self.route_version = 1
        self.route_log: list[dict] = [{"version": 1, "from_hours": 0.0,
                                       "reason": "initial plan",
                                       "objective": objective}]
        self.clock = 0.0
        self.state = State.NORMAL
        self.route_valid = True
        self.pending: Proposal | None = None
        self.standing: Proposal | None = None
        self.last_decision: dict | None = None
        self.last: mon.Assessment | None = None
        self.events: list[Event] = []
        self.counters = {"checks": 0, "proposals": 0, "approved": 0,
                         "rejected": 0, "no_alternative": 0}

        self._next_check = 0.0
        self._clear_streak = 0
        self._ack: dict[tuple, dict] = {}
        self._seen: dict[tuple, str] = {}
        self._decision_at: float | None = None
        self._proposal_seq = 0
        self._departed = False
        self._horizon_reported = False
        self._ahead: dict | None = None      # see `_ahead_memo`

        self._emit("VOYAGE_PLANNED", {
            "vessel": vessel.ship_id, "ice_class": vessel.ice_class.value,
            "objective": objective,
            "forecast_issued": getattr(self.fc, "issued", self.fc.departure).isoformat(),
            "forecast_policy": self.forecast_policy,
            "forecast_horizon_hours": self.fc.horizon_hours,
            **tl.totals(track)})
        self._emit("ROUTE_SELECTED", {"objective": objective, **tl.totals(track)})
        # The pre-departure check: the route as planned, judged against the
        # forecast at the times the hull will reach each part of it.
        self._check()
        self._next_check = self.check_interval_h

    # ------------------------------------------------------------ plumbing
    @property
    def position(self) -> tuple[float, float]:
        return tl.position_at(self.track, self.clock)

    def sim_time(self, hours: float) -> str:
        epoch = datetime.combine(self.fc.departure, time(DEPARTURE_HOUR_UTC),
                                 tzinfo=timezone.utc)
        return (epoch + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")

    def _emit(self, kind: str, details: dict | None = None) -> None:
        self.events.append(Event(
            seq=len(self.events) + 1, type=kind, sim_hours=self.clock,
            sim_time=self.sim_time(self.clock), position=self.position,
            route_version=self.route_version, details=details or {}))

    # --------------------------------------------------------------- clock
    def advance(self, to_hours: float) -> list[Event]:
        """Sail forward to `to_hours` since departure, checking as it goes.

        Stops early - and stays stopped - at any point that needs a navigator
        decision, or at arrival. Moving backwards is not possible: the part
        of the voyage already sailed is history.
        """
        first_new = len(self.events)
        if self.state in HALTED:
            return self.events[first_new:]
        end = tl.end_time(self.track)
        target = min(float(to_hours), end)

        while self.clock < target - 1e-9:
            step_to = min(target, self._next_check) if self._next_check > self.clock else target
            day_before = int(self.clock // 24)
            self.clock = step_to
            if not self._departed and self.clock > 0:
                self._departed = True
                self._emit("VOYAGE_STARTED", {"objective": self.objective})
            if self.clock >= end - 1e-9:
                self._arrive()
                break
            if self.clock >= self._next_check - 1e-9:
                self._check()
                self._next_check = self.clock + self.check_interval_h
                if int(self.clock // 24) > day_before and self.state not in HALTED:
                    self._daily()
                if self.state in HALTED:
                    break
        return self.events[first_new:]

    def _arrive(self) -> None:
        self.clock = tl.end_time(self.track)
        self.state = State.ARRIVED
        self._emit("VOYAGE_ARRIVED", {**tl.totals(self.track),
                                      "route_versions": self.route_version,
                                      **self.counters})

    def _daily(self) -> None:
        a = self.last
        summary = _risk_summary(a) if a else {}
        if a:
            # `monitor_level` is what the forecast says; `state` is what the
            # voyage is doing about it. They differ when a finding has been
            # acknowledged - declined by the navigator, or with no better
            # alternative - and the count says so rather than leaving a
            # "replan" level beside a WATCH state unexplained.
            summary["monitor_level"] = summary.pop("level")
            summary["acknowledged_hazards"] = sum(
                1 for f in a.at_least("replan") if not self._escalated(f))
        self._emit("DAILY_STATUS", {
            "day": int(self.clock // 24), "state": self.state.value, **summary})

    # ------------------------------------------------------------- monitor
    def _escalated(self, f: mon.Finding) -> bool:
        ack = self._ack.get(f.key)
        if ack is None:
            return True
        if mon.RANK[f.level] > mon.RANK[ack["level"]]:
            return True
        clearance = f.metrics.get("clearance_km")
        if clearance is not None and ack.get("clearance_km") is not None:
            return clearance < ack["clearance_km"] - self.material_delta_km
        return False

    def _acknowledge(self, findings: list[mon.Finding]) -> None:
        for f in findings:
            self._ack[f.key] = {"level": f.level,
                                "clearance_km": f.metrics.get("clearance_km"),
                                "at_hours": self.clock}

    def _maybe_reissue(self) -> None:
        """Re-issue the forecast at the first check of each new voyage day.

        Only ever from the archived observation of THAT day and iceberg fixes
        up to it: nothing later than the simulated day is used, and the event
        says exactly what happened - a forecast re-run on archived data, not
        a detection.
        """
        if self._reissue is None:
            return
        day = int(self.clock // 24)
        issued_day = int(round(float(getattr(self.fc, "offset_hours", 0.0)) / 24.0))
        if day <= issued_day:
            return
        fresh = self._reissue(day)
        if fresh is None:
            if not self._archive_end_reported:
                self._archive_end_reported = True
                self._emit("FORECAST_NOT_REISSUED", {
                    "reason": ("No archived observation exists for this voyage "
                               "day, so the forecast issued on "
                               f"{self.fc.issued.isoformat()} stays in force.")})
            return
        self.fc = fresh
        self._horizon_reported = False
        self._emit("FORECAST_REISSUED", {
            "issued": fresh.issued.isoformat(),
            "basis": "archived observation for the issue day (hindcast)",
            "horizon_until_hours": fresh.horizon_hours,
            "model_version": getattr(fresh, "model_version", None)})

    def _check(self) -> None:
        self.counters["checks"] += 1
        self._maybe_reissue()
        a = mon.assess(self.track, self.clock, self.fc, self.vessel,
                       memo=self._ahead_memo())
        self.last = a

        for f in a.at_least("watch"):
            prev = self._seen.get(f.key)
            if prev is None:
                self._emit("HAZARD_PROJECTED", {"hazard": f.as_dict()})
            elif mon.RANK[f.level] > mon.RANK[prev]:
                self._emit("HAZARD_ESCALATED", {"hazard": f.as_dict(), "from": prev})
            self._seen[f.key] = f.level
        if not self._horizon_reported and any(f.kind == "HORIZON" for f in a.findings):
            self._horizon_reported = True
            h = next(f for f in a.findings if f.kind == "HORIZON")
            self._emit("FORECAST_HORIZON", {"reason": h.reason, **h.metrics})

        invalid = mon.hard_violations(a)
        self.route_valid = not invalid

        if invalid:
            if self.standing is not None:
                self.state = State.ROUTE_INVALID
                return
            self._emit("ROUTE_INVALID", {"violations": [f.as_dict() for f in invalid]})
            self._propose(invalid, route_invalid=True)
            return

        triggers = [f for f in a.at_least("replan") if self._escalated(f)]
        if triggers:
            cooling = (self._decision_at is not None
                       and self.clock - self._decision_at < self.cooldown_h)
            if cooling:
                if self.state != State.REPLAN_RECOMMENDED:
                    self.state = State.REPLAN_RECOMMENDED
                    self._emit("REPLAN_RECOMMENDED", {
                        "trigger": [f.as_dict() for f in triggers],
                        "deferred_until_hours": round(self._decision_at + self.cooldown_h, 2),
                        "reason": "cooldown after the last navigator decision"})
                return
            self._propose(triggers, route_invalid=False)
            return

        if a.at_least("watch"):
            self._clear_streak = 0
            if self.state != State.WATCH:
                self.state = State.WATCH
                self._emit("ROUTE_MONITOR_WATCH", _risk_summary(a))
            return

        self._clear_streak += 1
        if self.state == State.NORMAL:
            return
        if self._clear_streak >= self.clear_confirmations:
            self.state = State.NORMAL
            self._emit("ROUTE_MONITOR_CLEAR", _risk_summary(a))

    # ------------------------------------------------------------ proposals
    def _propose(self, triggers: list[mon.Finding], route_invalid: bool) -> None:
        before = self.last
        self._emit("REPLAN_TRIGGERED", {
            "trigger": [f.as_dict() for f in triggers],
            "route_invalid": route_invalid, "risk_before": _risk_summary(before)})
        outcome = self._plan_candidate(triggers, before)

        if outcome in (None, "same"):
            self.counters["no_alternative"] += 1
            if route_invalid:
                self.state = State.NO_SAFE_ROUTE
                self._emit("NO_SAFE_ROUTE", {
                    "reason": ("The route ahead breaks a hard safety constraint and "
                               "no route from the current position satisfies them "
                               f"under the {self.reroute_objective} objective. The vessel "
                               "should not proceed on this route; the decision is "
                               "an operational one outside what this system can "
                               "plan."),
                    "violations": [f.as_dict() for f in triggers]})
            else:
                self._acknowledge(triggers)
                self.state = State.WATCH
                self._emit("REPLAN_NO_ALTERNATIVE", {
                    "reason": ("No route from the current position resolves the "
                               "trigger while keeping to the hard constraints and "
                               f"the {self.reroute_objective} objective"
                               + (" - the best replacement is the route already "
                                  "being followed" if outcome == "same" else "")
                               + ". Continuing on the current route, watching."),
                    "trigger": [f.as_dict() for f in triggers]})
            return

        new_track, after = outcome
        self._proposal_seq += 1
        self.counters["proposals"] += 1
        proposal = Proposal(
            proposal_id=f"P{self._proposal_seq}", created_at_hours=self.clock,
            position=self.position, objective=self.reroute_objective,
            trigger=[f.as_dict() for f in triggers], route=new_track,
            route_invalid_when_proposed=route_invalid,
            before={**tl.totals(self.track), **_risk_summary(before)},
            after={**tl.totals(new_track), **_risk_summary(after)})
        self.pending = proposal
        self.state = State.AWAITING_NAVIGATOR_APPROVAL
        self._emit("REROUTE_PROPOSED", proposal.as_dict(include_route=False))
        self._emit("NAVIGATOR_APPROVAL_PENDING", {
            "proposal_id": proposal.proposal_id,
            "active_route_version": self.route_version,
            "note": "The active route is unchanged until the navigator decides."})

    def _connector(self, here: tuple[float, float], to_lonlat: tuple[float, float],
                   field_now) -> list[dict]:
        return connector_leg(here, to_lonlat, field_now, self.vessel)

    def _berg_envelopes(self, berg_findings: list[mon.Finding]) -> list[dict]:
        """Named bergs' forecast tracks, re-anchored at the current time.

        The avoidance envelope is swept along the berg's track from NOW on:
        where the berg was at departure is behind the ship in time and is no
        hazard to a route that starts here.
        """
        rel = self.clock - float(getattr(self.fc, "offset_hours", 0.0))
        now_day = rel / 24.0
        by_id = {b["iceberg_id"]: b for b in self.fc.bergs_now}
        out = []
        for f in berg_findings:
            berg = by_id.get(f.ref)
            if berg is None:
                continue
            track, post = self.fc.provider(f.ref)
            from polaris.voyage.forecast import _interp_track
            lat, lon = _interp_track(track, (berg["lat"], berg["lon"]), rel)
            out.append({
                "iceberg_id": f.ref, "length_km": berg.get("length_km") or 0.0,
                "anchor_lat": lat, "anchor_lon": lon,
                "track": [{**p, "lead_day": float(p["lead_day"]) - now_day}
                          for p in track if float(p["lead_day"]) > now_day],
                "posterior": [{**p, "lead_day": float(p["lead_day"]) - now_day}
                              for p in post if float(p["lead_day"]) > now_day]})
        return out

    def _plan_candidate(self, triggers: list[mon.Finding], before: mon.Assessment):
        """A replacement from where the ship is, or None, or "same".

        Planned under the reroute objective (the safest-route criteria): on
        the forecast for the current day, then on the ice each cell will have
        when the ship gets there, then on the heaviest forecast ice over the
        rest of the voyage. A candidate is accepted only if it breaks no hard
        constraint at the times the ship would sail it, resolves the findings
        that triggered it, keeps out of EVERY berg's safety zone - not just
        the berg that raised the alert - and is no worse overall than the
        route it would replace.
        """
        history, here, remainder = tl.split_at(self.track, self.clock)
        if not remainder:
            return None
        dest = tl.destination(self.track)
        origin = (here[1], here[0])
        destination = (dest[1], dest[0])
        grid = get_grid()
        if tuple(grid.lonlat_to_rowcol(*origin)) == tuple(grid.lonlat_to_rowcol(*destination)):
            return None

        trigger_keys = {f.key for f in triggers}
        # A stress-test trigger names a berg too, and is kept clear of the same way.
        berg_triggers = [f for f in triggers if f.kind in ("ICEBERG", "STRESS")]
        end = tl.end_time(self.track)
        field_now = self.fc.field_at(self.clock)
        if field_now is None:
            field_now = self.fc.worst_field(self.clock, self.clock)
        # Today's ice first; then the ice each cell will have when the ship
        # reaches it - a time-dependent plan; then, as the conservative last
        # resort, the heaviest ice anywhere over the rest of the voyage. Each
        # candidate is re-checked at arrival times before it is offered, so
        # the order only decides which safe route is found first.
        fields = [field_now,
                  self.fc.projected_field(here[1], here[0], self.clock,
                                          self.vessel.service_speed_kmh),
                  self.fc.worst_field(self.clock, end)]
        positions, sizes, _ = self.fc.berg_positions_at(self.clock)

        found_same = False
        for sic in fields:
            # The bergs this plan keeps out of. It starts with the ones that
            # raised the alert; a candidate that crosses another berg's safety
            # zone adds that berg and is planned again.
            avoid = list(berg_triggers)
            for _ in range(EXTRA_BERG_ROUNDS + 1):
                segs = self._plan_on(sic, origin, destination, avoid,
                                     positions, sizes)
                if segs is None:
                    break
                first = (segs[0]["from_lon"], segs[0]["from_lat"])
                segs = self._connector(here, first, field_now) + segs
                new_remainder = tl.from_scored_segments(segs, t_start=self.clock)
                candidate = tl.join(history, new_remainder)
                try:
                    validate_route_geometry(candidate, self.origin_request,
                                            self.destination_request)
                except VoyageError as exc:
                    log.info("Replacement rejected on geometry: %s", exc)
                    break
                after = mon.assess(candidate, self.clock, self.fc, self.vessel)
                inside = [f for f in after.findings if f.kind in ("ICEBERG", "STRESS")
                          and mon.RANK[f.level] >= mon.RANK["replan"]]
                named = {f.key for f in avoid}
                crossed = [f for f in inside if f.key not in named]
                if crossed:
                    avoid += crossed
                    continue
                if inside or mon.hard_violations(after):
                    break
                if any(f.key in trigger_keys and mon.RANK[f.level] >= mon.RANK["replan"]
                       for f in after.findings):
                    break
                if mon.RANK[after.level] > mon.RANK[before.level]:
                    break
                if _same_line(remainder, new_remainder):
                    found_same = True
                    break
                return candidate, after
        return "same" if found_same else None

    def _plan_on(self, sic, origin, destination, bergs, positions, sizes):
        """Scored segment dicts for one planning field, or None.

        `bergs` are the berg findings whose safety zones are a hard
        exclusion for this plan; the route is only returned once the
        conflict engine agrees it keeps out of every one of them.
        """
        fc = self.fc
        # The way back to the open sea, from here, on the ice each cell will
        # have when the ship reaches it: priced into every replacement.
        retreat = fc.projected_retreat(origin[0], origin[1], self.clock, self.vessel)
        try:
            if bergs:
                envelopes = self._berg_envelopes(bergs)
                named = {f.ref for f in bergs}
                rel = self.clock - float(getattr(fc, "offset_hours", 0.0))

                def verifier(segments):
                    found = find_conflicts(
                        segments, getattr(fc, "issued", fc.departure), fc.bergs_now,
                        getattr(fc, "service", None), horizon_days=fc.horizon_days,
                        max_bergs=len(named) + 8, t0_hours=rel,
                        provider=fc.provider)
                    return [c["iceberg_id"] for c in found
                            if c["iceberg_id"] in named and c.get("inside_safety")]

                result = plan_clear_route(
                    sic=sic, land_mask=fc.land_mask, valid_mask=fc.valid_mask,
                    vessel=self.vessel, origin=origin, destination=destination,
                    conflicts=envelopes,
                    horizon_hours=max(fc.horizon_hours - self.clock, 24.0),
                    profile=self.reroute_objective, berg_positions=positions,
                    berg_sizes_km=sizes, verifier=verifier, allow_partial=False,
                    escape_hours=retreat)
                # Only a VERIFIED clear route may be proposed. The widest-berth
                # fallback is not verified clear and is never offered here.
                if not result.found or result.score is None:
                    return None
                return [s.as_dict() for s in result.score.segments]

            options = plan_routes(sic, fc.land_mask, fc.valid_mask, self.vessel,
                                  origin, destination, berg_positions=positions,
                                  berg_sizes_km=sizes, profiles=[self.reroute_objective],
                                  simplify=False, escape_hours=retreat)
            return [s.as_dict() for s in options[0].score.segments]
        except astar.NoRouteFound as exc:
            log.info("No replacement on this field: %s", exc)
            return None

    # ------------------------------------------------------------ decisions
    def decide(self, proposal_id: str, approve: bool) -> list[Event]:
        """The navigator's decision on a proposal. The only way the route changes."""
        first_new = len(self.events)
        proposal = self.pending or self.standing
        if proposal is None:
            raise VoyageError("There is no reroute proposal awaiting a decision.")
        if proposal.proposal_id != proposal_id:
            raise VoyageError(f"Proposal {proposal_id!r} is not the one awaiting a "
                              f"decision ({proposal.proposal_id!r}).")
        trigger_keys = {(t["kind"], t["ref"]) for t in proposal.trigger}
        self._decision_at = self.clock

        if approve:
            old = tl.totals(self.track)
            proposal.status = "approved"
            self.track = proposal.route
            self.route_version += 1
            # The approved route is the passage's safest route now, planned
            # under the reroute objective; the voyage follows that weighting.
            self.objective = proposal.objective
            self.route_log.append({"version": self.route_version,
                                   "from_hours": round(self.clock, 2),
                                   "reason": "; ".join(t["reason"][:80] for t in proposal.trigger),
                                   "objective": proposal.objective,
                                   "proposal_id": proposal.proposal_id})
            self.counters["approved"] += 1
            self.last_decision = {"decision": "REROUTE_APPROVED",
                                  "proposal_id": proposal_id,
                                  "at_hours": round(self.clock, 2)}
            self.pending = self.standing = None
            for k in trigger_keys:
                self._ack.pop(k, None)
                self._seen.pop(k, None)
            self._emit("REROUTE_APPROVED", {"proposal_id": proposal_id})
            new = tl.totals(self.track)
            self._emit("ROUTE_UPDATED", {
                "proposal_id": proposal_id, "old_route": old, "new_route": new,
                "distance_delta_km": round(new["distance_km"] - old["distance_km"], 1),
                "eta_delta_hours": round(new["duration_hours"] - old["duration_hours"], 2),
                "fuel_delta_tonnes": round(new["fuel_tonnes"] - old["fuel_tonnes"], 2),
                "co2_delta_tonnes": round(co2_tonnes(new["fuel_tonnes"]
                                                     - old["fuel_tonnes"]), 2),
                "replaced_from_hours": round(self.clock, 2)})
            self.state = State.NORMAL
            self._clear_streak = self.clear_confirmations
            self._check()
            self._next_check = self.clock + self.check_interval_h
            if self.state not in HALTED:
                self._emit("VOYAGE_RESUMED", {"state": self.state.value})
            return self.events[first_new:]

        proposal.status = "rejected"
        self.counters["rejected"] += 1
        self.last_decision = {"decision": "REROUTE_REJECTED",
                              "proposal_id": proposal_id,
                              "at_hours": round(self.clock, 2)}
        self._emit("REROUTE_REJECTED", {"proposal_id": proposal_id})
        if not self.route_valid:
            # The route ahead is still invalid. Nothing is selected on the
            # navigator's behalf; the ship does not sail on into it; the
            # declined proposal stays available and another decision is
            # required.
            self.pending = None
            self.standing = proposal
            self.state = State.ROUTE_INVALID
            self._emit("ROUTE_INVALID_DECISION_REQUIRED", {
                "proposal_id": proposal_id,
                "reason": ("The current route breaks a hard safety constraint ahead. "
                           "It is retained as declined, but the voyage will not "
                           "proceed along it; the proposal remains available.")})
            return self.events[first_new:]

        self.pending = None
        self._acknowledge([f for f in (self.last.findings if self.last else [])
                           if f.key in trigger_keys])
        self.state = State.WATCH
        self._emit("CURRENT_ROUTE_RETAINED", {"route_version": self.route_version})
        return self.events[first_new:]

    # -------------------------------------------------------------- output
    def _ahead_memo(self) -> dict:
        """The route-ahead readings for the route, hour and forecast now.

        A check and the snapshot returned after it read the same route ahead
        on the same forecast; this lets them share one computation. Anything
        else - another hour, a re-issued forecast, a new route - starts a
        fresh one, so nothing is ever read from a different state.
        """
        m = self._ahead
        if (m is None or m["clock"] != self.clock or m["fc"] is not self.fc
                or m["track"] is not self.track):
            m = self._ahead = {"clock": self.clock, "fc": self.fc,
                               "track": self.track, "readings": {}}
        return m["readings"]

    def snapshot(self, include_route: bool = True) -> dict:
        proposal = self.pending or self.standing
        ahead = self._ahead_memo()
        out = {
            "voyage_id": self.voyage_id,
            "state": self.state.value,
            "route_valid": self.route_valid,
            "paused_for_decision": self.state in {State.AWAITING_NAVIGATOR_APPROVAL,
                                                  State.ROUTE_INVALID},
            "objective": self.objective,
            "reroute_objective": self.reroute_objective,
            "clock_hours": round(self.clock, 3),
            "sim_time": self.sim_time(self.clock),
            "position": {"lat": round(self.position[0], 5),
                         "lon": round(self.position[1], 5)},
            "next_check_hours": round(self._next_check, 2),
            "vessel": {"ship_id": self.vessel.ship_id,
                       "ice_class": self.vessel.ice_class.value,
                       "max_sic": self.vessel.max_sic},
            "forecast": {"policy": self.forecast_policy,
                         "voyage_departure": self.fc.departure.isoformat(),
                         "issued": getattr(self.fc, "issued", self.fc.departure).isoformat(),
                         "horizon_hours": self.fc.horizon_hours,
                         "model_version": getattr(self.fc, "model_version", None)},
            "active_route": {"version": self.route_version,
                             "history_until_hours": round(self.clock, 3),
                             "totals": tl.totals(self.track),
                             # Risk and ice statistics of the whole route being
                             # followed, scored as a planned route is.
                             "score": tl.score(self.track, self.vessel),
                             # IMO POLARIS on the route AHEAD of the ship,
                             # against the forecast in force now.
                             "polar_code": mon.polar_code_ahead(
                                 self.track, self.clock, self.fc, self.vessel, ahead),
                             # The way back to the open sea along the route
                             # ahead, on the same forecast.
                             "escape": mon.escape_ahead(
                                 self.track, self.clock, self.fc, self.vessel, ahead),
                             # The calibrated chance of ice above the limit
                             # on the route ahead.
                             "ice_risk": mon.ice_risk_ahead(
                                 self.track, self.clock, self.fc, self.vessel, ahead),
                             "stress": mon.stress_ahead(self.track, self.clock, self.fc,
                                                        ahead),
                             "log": self.route_log},
            "assessment": self.last.as_dict() if self.last else None,
            "pending_proposal": proposal.as_dict(include_route) if proposal else None,
            "proposal_declined_route_invalid": self.standing is not None,
            "last_decision": self.last_decision,
            "counters": dict(self.counters),
            "events": [e.as_dict() for e in self.events],
        }
        if include_route:
            out["active_route"]["segments"] = [s.as_dict() for s in self.track]
        return out


def _same_line(a: list[tl.TimedSegment], b: list[tl.TimedSegment]) -> bool:
    """Whether two remainders are, for a navigator, the same route.

    Within one percent of each other in length and never more than half a
    grid cell apart. Offering that as a "new route" would be noise.
    """
    if not a or not b:
        return False
    la = sum(s.distance_km for s in a)
    lb = sum(s.distance_km for s in b)
    if abs(la - lb) > max(1.0, 0.01 * la):
        return False
    pa = np.array([(s.to_lat, s.to_lon) for s in a])
    for s in b:
        d = haversine_km(s.to_lon, s.to_lat, pa[:, 1], pa[:, 0])
        if float(np.min(d)) > 12.5:
            return False
    return True
