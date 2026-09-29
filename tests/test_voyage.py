"""Voyage execution with the navigator in the loop.

Each test states one requirement from the specification and checks it
against the engine directly, on synthetic forecasts (see _voyage_fixtures).
The numbered comments map to the specification's own test list.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from polaris.db.models import IceClass
from polaris.voyage import engine as eng
from polaris.voyage import monitor as mon
from polaris.voyage import timeline as tl
from polaris.voyage.engine import State, Voyage, VoyageError, _same_line

from tests._voyage_fixtures import (
    ROW, SyntheticForecast, berg, endpoints, ice_wall, lonlat, open_water,
    planned_segments, vessel,
)


def make(fc=None, objective="BALANCED", v=None, reissue=None, **kw) -> Voyage:
    v = v or vessel()
    o, d = endpoints()
    return Voyage(vessel=v, objective=objective, forecast=fc or SyntheticForecast(),
                  segments=planned_segments(v, objective), origin=o, destination=d,
                  voyage_id="T", reissue=reissue, **kw)


def types(voyage) -> list[str]:
    return [e.type for e in voyage.events]


def reissue_with(**issues):
    """A re-issue factory: day index -> list of bergs (and optional fields)."""
    def factory(day):
        spec = issues.get(f"d{day}", issues.get("default"))
        if spec is None:
            return None
        bergs, fields = spec if isinstance(spec, tuple) else (spec, None)
        return SyntheticForecast(fields=fields, bergs=bergs, issued_offset_days=day)
    return factory


# A berg that appears in the day-1 forecast, one row (25.6 km) off the line at
# column 150, which the ship reaches at about T+69 h: inside the safety zone,
# outside the footprint and the 50% radius. A soft trigger, mid-voyage.
def midvoyage(**more):
    b = berg("B1", ROW + 1, 150)
    return reissue_with(d1=[b], default=[b], **more)


# ------------------------------------------------------------ baseline
def test_a_clear_voyage_sails_to_arrival_without_a_single_proposal():
    v = make()
    v.advance(1e9)
    assert v.state == State.ARRIVED
    assert v.counters["proposals"] == 0
    assert v.route_version == 1
    assert "VOYAGE_ARRIVED" in types(v)


def test_checks_are_periodic_not_per_frame():
    """A 92-hour voyage checked every 6 h is ~16 checks, however it is advanced."""
    a, b = make(), make()
    a.advance(1e9)
    for h in np.arange(0.1, 100, 0.1):          # a frame-by-frame client
        b.advance(float(h))
    assert a.counters["checks"] == b.counters["checks"] <= 20


# ------------------------------------------- 1-4, 8-11: the approval chain
def test_1_hazard_detected_means_no_automatic_route_change():
    v = make(reissue=midvoyage())
    route_before = list(v.track)
    v.advance(1e9)
    assert v.state == State.AWAITING_NAVIGATOR_APPROVAL
    assert v.track == route_before, "the active route changed without approval"
    assert v.route_version == 1


def test_2_hazard_detected_means_a_candidate_is_generated():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    assert v.pending is not None
    chain = types(v)
    for kind in ("HAZARD_PROJECTED", "REPLAN_TRIGGERED", "REROUTE_PROPOSED",
                 "NAVIGATOR_APPROVAL_PENDING"):
        assert kind in chain, kind
    assert chain.index("REPLAN_TRIGGERED") < chain.index("REROUTE_PROPOSED") \
        < chain.index("NAVIGATOR_APPROVAL_PENDING")


def test_3_the_candidate_is_not_active_before_approval():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    assert v.pending.route != v.track
    assert v.snapshot()["active_route"]["version"] == 1
    # The clock is held: the ship does not sail on past a pending decision.
    held = v.clock
    v.advance(1e9)
    assert v.clock == held


def test_4_approval_activates_the_candidate():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    proposal = v.pending
    v.decide(proposal.proposal_id, approve=True)
    assert v.track == proposal.route
    assert v.route_version == 2
    chain = types(v)
    i = chain.index("REROUTE_APPROVED")
    assert chain[i + 1] == "ROUTE_UPDATED"
    assert "VOYAGE_RESUMED" in chain[i + 2:]
    v.advance(1e9)
    assert v.state == State.ARRIVED


def test_8_the_reroute_starts_at_the_ships_actual_position():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    here = v.position
    assert v.clock > 0, "this must be a MID-voyage replan"
    history, _, _ = tl.split_at(v.track, v.clock)
    first_new = v.pending.route[len(history)]
    assert (first_new.from_lat, first_new.from_lon) == pytest.approx(here, abs=1e-9)
    assert first_new.t0 == pytest.approx(v.clock)


def test_9_the_travelled_path_is_unchanged_by_approval():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    history, here, _ = tl.split_at(v.track, v.clock)
    position, clock = v.position, v.clock
    v.decide(v.pending.proposal_id, approve=True)
    assert v.track[:len(history)] == history
    # Never moved backward, never teleported.
    assert v.clock == clock
    assert v.position == pytest.approx(position, abs=1e-9)


def test_10_the_destination_never_changes():
    v = make(reissue=midvoyage())
    destination = tl.destination(v.track)
    v.advance(1e9)
    assert tl.destination(v.pending.route) == pytest.approx(destination, abs=1e-9)
    v.decide(v.pending.proposal_id, approve=True)
    assert tl.destination(v.track) == pytest.approx(destination, abs=1e-9)


@pytest.mark.parametrize("objective", ["SAFETY_FIRST", "BALANCED", "SPEED_FIRST"])
def test_11_a_diversion_is_planned_as_the_safest_route(monkeypatch, objective):
    """Whatever corridor was chosen at departure, the replacement is planned
    under the safest-route criteria: it becomes "Safest (Rerouted)", so it
    has to be one. The navigator's own choice stands until they approve."""
    seen = []
    real = eng.plan_clear_route

    def spy(**kw):
        seen.append(kw["profile"])
        return real(**kw)

    monkeypatch.setattr(eng, "plan_clear_route", spy)
    v = make(objective=objective, reissue=midvoyage())
    v.advance(1e9)
    assert v.pending is not None
    assert eng.REROUTE_OBJECTIVE == "SAFETY_FIRST"
    assert seen and set(seen) == {"SAFETY_FIRST"}
    assert v.pending.objective == "SAFETY_FIRST"
    assert v.objective == objective              # nothing changes before approval
    v.decide(v.pending.proposal_id, approve=True)
    assert v.objective == "SAFETY_FIRST"
    assert v.route_log[0]["objective"] == objective
    assert v.route_log[-1]["objective"] == "SAFETY_FIRST"
    assert v.snapshot()["reroute_objective"] == "SAFETY_FIRST"


def test_11b_declining_keeps_the_chosen_objective():
    v = make(objective="BALANCED", reissue=midvoyage())
    v.advance(1e9)
    v.decide(v.pending.proposal_id, approve=False)
    assert v.objective == "BALANCED"
    assert v.route_version == 1
    assert v.route_log[-1]["objective"] == "BALANCED"


def test_11c_a_second_hazard_on_the_rerouted_route_is_decided_the_same_way():
    """Already on the rerouted route, another berg: the navigator is asked
    again, the replacement is planned the same way, and approving it moves
    the one safest route on to its next version rather than adding another."""
    first = berg("B1", ROW + 1, 150)
    second = berg("B2", ROW, 165)
    v = make(reissue=reissue_with(d1=[first], d2=[first, second],
                                  default=[first, second]))
    v.advance(1e9)
    v.decide(v.pending.proposal_id, approve=True)
    assert v.route_version == 2
    v.advance(1e9)
    # Held for the navigator again; nothing changed on its own.
    assert v.state == State.AWAITING_NAVIGATOR_APPROVAL
    assert v.route_version == 2
    assert v.pending.trigger[0]["ref"] == "B2"
    assert v.pending.objective == "SAFETY_FIRST"
    v.decide(v.pending.proposal_id, approve=True)
    assert v.route_version == 3
    assert [r["objective"] for r in v.route_log] == ["BALANCED", "SAFETY_FIRST",
                                                     "SAFETY_FIRST"]
    assert _inside_a_safety_zone(v.track, v.clock, v.fc, v.vessel) == []


def _crowded():
    """B1 sits on the line; B2 and B3 flank it two rows either side, where a
    detour hugging B1's exclusion would pass. Without the router's soft berg
    costs (removed here) the first plan does exactly that, so the test sees
    the engine refuse to stop at a route that is clear only of the berg that
    raised the alert."""
    fc = SyntheticForecast(bergs=[berg("B1", ROW, 150), berg("B2", ROW - 2, 150),
                                  berg("B3", ROW + 2, 150)])
    fc.berg_positions_at = lambda hours: ([], [], [])
    return fc


def _inside_a_safety_zone(track, clock, fc, v):
    a = mon.assess(track, clock, fc, v)
    return [f.ref for f in a.findings
            if f.kind == "ICEBERG" and mon.RANK[f.level] >= mon.RANK["replan"]]


def test_a_diversion_keeps_out_of_every_bergs_safety_zone(monkeypatch):
    calls = []
    real = Voyage._plan_on

    def spy(self, sic, origin, destination, bergs, positions, sizes):
        calls.append(sorted(f.ref for f in bergs))
        return real(self, sic, origin, destination, bergs, positions, sizes)

    monkeypatch.setattr(Voyage, "_plan_on", spy)
    fc = _crowded()
    v = make(fc=fc)
    v.advance(1e9)
    assert v.state == State.AWAITING_NAVIGATOR_APPROVAL
    # Planned around B1 first; that candidate crossed a flanking berg's zone,
    # so the berg joined the hard exclusion and the route was planned again.
    assert calls[0] == ["B1"]
    assert len(calls) > 1 and len(calls[-1]) > 1
    assert _inside_a_safety_zone(v.pending.route, v.clock, fc, v.vessel) == []
    v.decide(v.pending.proposal_id, approve=True)
    assert _inside_a_safety_zone(v.track, v.clock, fc, v.vessel) == []


def test_a_candidate_inside_any_safety_zone_is_never_offered(monkeypatch):
    monkeypatch.setattr(eng, "EXTRA_BERG_ROUNDS", 0)
    v = make(fc=_crowded())
    v.advance(1e9)
    # Without the re-plan every candidate crosses B2 or B3, so none is
    # offered; B1 on the line leaves the route itself invalid.
    assert v.pending is None
    assert v.state == State.NO_SAFE_ROUTE


def test_the_active_route_is_scored_the_way_a_planned_route_is():
    from polaris.routing.alternatives import plan_routes
    v0 = vessel()
    o, d = endpoints()
    grid_shape = open_water().shape
    field = ice_wall(120, 140, sic=0.45)
    opt = plan_routes(field, np.zeros(grid_shape, dtype=bool),
                      np.ones(grid_shape, dtype=bool), v0, o, d,
                      profiles=["BALANCED"], simplify=False)[0]
    v = Voyage(vessel=v0, objective="BALANCED", forecast=SyntheticForecast(),
               segments=[s.as_dict() for s in opt.score.segments], origin=o,
               destination=d, voyage_id="S")
    score = v.snapshot()["active_route"]["score"]
    assert opt.score.risk_score > 5          # the ice makes the number mean something
    assert score["risk_score"] == pytest.approx(opt.score.risk_score, abs=0.2)
    assert score["max_sic"] == pytest.approx(opt.score.max_sic, abs=1e-3)
    assert score["mean_sic"] == pytest.approx(opt.score.mean_sic, abs=1e-3)
    assert score["heavy_ice_km"] == pytest.approx(opt.score.heavy_ice_km, abs=0.5)
    assert score["mean_speed_kn"] == pytest.approx(opt.score.mean_speed_kn, abs=0.05)


def test_after_a_diversion_the_score_is_the_new_routes():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    before = v.snapshot()["active_route"]
    v.decide(v.pending.proposal_id, approve=True)
    after = v.snapshot()["active_route"]
    assert after["score"] == tl.score(v.track, v.vessel)
    assert after["totals"] != before["totals"]
    kn = after["totals"]["distance_km"] / after["totals"]["duration_hours"] / 1.852
    assert after["score"]["mean_speed_kn"] == pytest.approx(kn, abs=0.01)


def test_a_split_keeps_each_legs_berg_distance():
    segs = planned_segments(vessel())
    segs[3] = {**segs[3], "iceberg_distance_km": 42.0}
    segs[4] = {**segs[4], "iceberg_distance_km": float("inf")}
    track = tl.from_scored_segments(segs)
    assert track[3].iceberg_distance_km == 42.0
    assert track[4].iceberg_distance_km is None      # never a non-finite value
    mid = (track[3].t0 + track[3].t1) / 2
    history, _, remainder = tl.split_at(track, mid)
    assert history[-1].iceberg_distance_km == 42.0
    assert remainder[0].iceberg_distance_km == 42.0
    json.dumps([s.as_dict() for s in track])            # serialisable as served


# ------------------------------------------------ 5-7: rejection
def test_5_rejection_does_not_activate_the_candidate():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    route, proposal = list(v.track), v.pending
    v.decide(proposal.proposal_id, approve=False)
    assert v.track == route
    assert proposal.status == "rejected"
    assert "REROUTE_REJECTED" in types(v) and "CURRENT_ROUTE_RETAINED" in types(v)


def test_6_a_still_valid_route_is_kept_after_rejection_and_the_voyage_goes_on():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    v.decide(v.pending.proposal_id, approve=False)
    assert v.route_valid
    v.advance(1e9)
    assert v.state == State.ARRIVED
    assert v.route_version == 1


def test_7_an_invalid_route_is_never_silently_replaced():
    """A berg ON the line from departure: a hard violation. Declining the
    replacement must not select anything - the voyage halts and waits."""
    b = berg("ON", ROW, 130)
    v = make(fc=SyntheticForecast(bergs=[b]))
    assert not v.route_valid
    assert v.state == State.AWAITING_NAVIGATOR_APPROVAL
    route = list(v.track)
    v.decide(v.pending.proposal_id, approve=False)
    assert v.state == State.ROUTE_INVALID
    assert v.track == route
    assert "ROUTE_INVALID_DECISION_REQUIRED" in types(v)
    # It does not sail on into the violation...
    v.advance(1e9)
    assert v.clock == 0.0
    # ...and the declined proposal is still there to approve.
    assert v.standing is not None
    v.decide(v.standing.proposal_id, approve=True)
    assert v.route_valid and v.route_version == 2
    v.advance(1e9)
    assert v.state == State.ARRIVED


# ------------------------------------------ 12, 13, 17: no nagging, no loops
def test_12_no_repeat_request_for_the_same_unchanged_hazard():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    v.decide(v.pending.proposal_id, approve=False)
    v.advance(1e9)       # the berg persists, unchanged, in every later issue
    assert types(v).count("REROUTE_PROPOSED") == 1
    assert v.state == State.ARRIVED


def test_13_small_fluctuations_do_not_raise_the_alert_again():
    """After a rejection, the berg wobbles by a few km issue to issue - less
    than the material threshold. No new proposal."""
    lon, lat = lonlat(ROW + 1, 150)
    def wobble(day):
        entry, (track, post) = berg("B1", ROW + 1, 150)
        shift = 0.02 * (-1) ** day              # ~1 km each way
        entry = {**entry, "lat": lat + shift}
        track = [{**p, "lat": lat + shift} for p in track]
        return SyntheticForecast(bergs=[(entry, (track, post))], issued_offset_days=day)
    v = make(reissue=wobble)
    v.advance(1e9)
    assert v.pending is not None
    v.decide(v.pending.proposal_id, approve=False)
    v.advance(1e9)
    assert types(v).count("REROUTE_PROPOSED") == 1


def test_a_material_escalation_raises_it_again_after_the_cooldown():
    """Declined at one row off the line; later issues put the berg ON the
    line. That is not a fluctuation - it is a hard violation - and must be
    raised again whatever the cooldown."""
    near = berg("B1", ROW + 1, 150)
    on = berg("B1", ROW, 150)
    v = make(reissue=reissue_with(d1=[near], d2=[on], default=[on]))
    v.advance(1e9)
    v.decide(v.pending.proposal_id, approve=False)
    v.advance(1e9)
    assert types(v).count("REROUTE_PROPOSED") == 2
    assert "ROUTE_INVALID" in types(v)


def test_17_rejecting_every_proposal_never_loops():
    v = make(reissue=midvoyage())
    for _ in range(50):
        v.advance(1e9)
        if v.pending is None:
            break
        v.decide(v.pending.proposal_id, approve=False)
    assert v.state == State.ARRIVED
    assert v.counters["proposals"] <= 2


def test_cooldown_defers_a_new_soft_trigger_after_a_decision():
    """A second berg appears soon after the navigator decided on the first:
    REPLAN_RECOMMENDED, and the proposal waits out the cooldown."""
    first = berg("B1", ROW + 1, 150)
    second = berg("B2", ROW + 1, 165)
    v = make(reissue=reissue_with(d1=[first], d2=[first, second],
                                  default=[first, second]),
             cooldown_h=36.0)
    v.advance(1e9)
    decided_at = v.clock
    v.decide(v.pending.proposal_id, approve=False)
    v.advance(1e9)
    # Deferred while the cooldown runs...
    deferred = next(e for e in v.events if e.type == "REPLAN_RECOMMENDED")
    assert deferred.sim_hours < decided_at + 36.0
    assert deferred.details["trigger"][0]["ref"] == "B2"
    # ...and proposed for B2 once it has run, not before.
    second = [e for e in v.events if e.type == "REROUTE_PROPOSED"][1]
    assert second.sim_hours >= decided_at + 36.0
    assert second.details["trigger"][0]["ref"] == "B2"


# ------------------------------------------------- 14, 15, 16: what triggers
def test_14_a_hazard_outside_the_corridor_does_not_trigger():
    far = berg("FAR", ROW + 8, 150)            # ~205 km off the line
    v = make(reissue=reissue_with(d1=[far], default=[far]))
    v.advance(1e9)
    assert v.counters["proposals"] == 0
    assert v.state == State.ARRIVED


def test_15_a_hazard_behind_the_vessel_does_not_trigger():
    """Appears in the day-2 issue at column 100 - which the ship passed at
    about T+11 h. It is on the line, and it is behind her."""
    behind = berg("BEHIND", ROW, 100)
    v = make(reissue=reissue_with(d2=[behind], default=[behind]))
    v.advance(1e9)
    assert v.counters["proposals"] == 0
    assert v.state == State.ARRIVED


def test_16_an_envelope_intersecting_the_route_ahead_does_trigger():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    assert v.pending is not None
    trigger = v.pending.trigger[0]
    assert trigger["kind"] == "ICEBERG" and trigger["ref"] == "B1"
    assert trigger["metrics"]["clearance_km"] < 0, "inside the safety zone"
    assert trigger["level"] == "replan"


def test_growing_uncertainty_without_a_conflict_is_watch_not_alarm():
    """Three rows off the line, r90 growing issue by issue: never inside the
    safety zone, so the voyage watches and does not propose."""
    def growing(day):
        entry, (track, _) = berg("W", ROW + 3, 150)
        post = [{"lead_day": d, "r50_km": 5.0 + 2 * day, "r90_km": 10.0 + 4 * day}
                for d in range(1, 8)]
        return SyntheticForecast(bergs=[(entry, (track, post))], issued_offset_days=day)
    v = make(reissue=growing)
    v.advance(1e9)
    assert v.counters["proposals"] == 0
    assert "ROUTE_MONITOR_WATCH" in types(v)
    assert v.state == State.ARRIVED


# ------------------------------------------------- the hard boundary
def test_the_proposed_route_breaks_no_hard_constraint_and_clears_the_berg():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    after = mon.assess(v.pending.route, v.clock, v.fc, v.vessel)
    assert mon.hard_violations(after) == []
    assert not any(f.ref == "B1" and mon.RANK[f.level] >= mon.RANK["replan"]
                   for f in after.findings)


def test_ice_closing_ahead_after_departure_invalidates_the_route():
    """Open water today; the forecast closes a band across the route on day 2
    to 0.99 - above any hull's limit. The route is invalid from the start,
    and there is no way round a band that spans the grid."""
    wall = ice_wall(125, 135)
    fc = SyntheticForecast(fields={2: wall, 3: wall, 4: wall, 5: wall, 6: wall, 7: wall})
    v = make(fc=fc)
    assert not v.route_valid
    assert v.state == State.NO_SAFE_ROUTE
    assert "NO_SAFE_ROUTE" in types(v)
    v.advance(1e9)
    assert v.clock == 0.0, "it must not sail into a besetment condition"


def test_ice_closing_only_later_is_avoided_by_a_route_through_open_water():
    """A partial wall, closing on day 2, with open sea to the south. The
    replacement must go round it, and the planner must use the ice at the
    times the ship gets there - not today's open water."""
    wall = ice_wall(125, 135)
    wall[ROW + 6:, :] = 0.0                     # a gap well south of the line
    fc = SyntheticForecast(fields={k: wall for k in range(2, 8)})
    v = make(fc=fc)
    assert not v.route_valid
    assert v.state == State.AWAITING_NAVIGATOR_APPROVAL
    after = mon.assess(v.pending.route, 0.0, v.fc, v.vessel)
    assert mon.hard_violations(after) == []


def test_vessel_class_changes_the_verdict():
    """0.80 ice: legal for a PC5 (0.85), a besetment condition for a 1A (0.55)."""
    band = ice_wall(125, 135, sic=0.80)
    fields = {k: band for k in range(8)}
    pc5 = make(fc=SyntheticForecast(fields=fields), v=vessel(IceClass.PC5))
    ia = make(fc=SyntheticForecast(fields=fields), v=vessel(IceClass.IA))
    assert pc5.route_valid
    assert not ia.route_valid


# ------------------------------------------- horizon, short and odd routes
def test_route_beyond_the_horizon_is_reported_unassessed_not_assumed():
    fc = SyntheticForecast(horizon_days=1)       # 48 h of forecast for 92 h
    v = make(fc=fc)
    assert v.last.unassessed_km > 0
    assert "FORECAST_HORIZON" in types(v)
    assert any(f.kind == "HORIZON" for f in v.last.findings)
    v.advance(1e9)
    assert "FORECAST_NOT_REISSUED" not in types(v)   # no factory: single issue


def test_the_archive_ending_mid_voyage_is_stated():
    v = make(reissue=lambda day: None)
    v.advance(1e9)
    assert "FORECAST_NOT_REISSUED" in types(v)
    assert v.state == State.ARRIVED


def test_a_very_short_route_sails():
    v0 = vessel()
    o, d = endpoints(col_a=120, col_b=123)
    v = Voyage(vessel=v0, objective="BALANCED", forecast=SyntheticForecast(),
               segments=planned_segments(v0, "BALANCED", col_a=120, col_b=123),
               origin=o, destination=d)
    v.advance(1e9)
    assert v.state == State.ARRIVED


def test_a_route_that_does_not_start_at_the_origin_is_refused():
    v0 = vessel()
    o, d = endpoints()
    far_origin = lonlat(ROW, 60)
    with pytest.raises(VoyageError):
        Voyage(vessel=v0, objective="BALANCED", forecast=SyntheticForecast(),
               segments=planned_segments(v0), origin=far_origin, destination=d)


def test_a_teleporting_route_is_refused():
    v0 = vessel()
    segs = planned_segments(v0)
    segs[10] = {**segs[10], "to_lon": segs[10]["to_lon"] + 5.0}
    o, d = endpoints()
    with pytest.raises(VoyageError):
        Voyage(vessel=v0, objective="BALANCED", forecast=SyntheticForecast(),
               segments=segs, origin=o, destination=d)


def test_an_advisory_route_over_the_hull_limit_is_refused_as_no_safe_route():
    # The planner's advisory route says where it breaks the limit; sailing it
    # would only defer the violation until it entered the forecast window.
    v0 = vessel()
    segs = planned_segments(v0)
    far = len(segs) - 3                      # well past the forecast horizon
    segs[far] = {**segs[far], "sic": v0.max_sic + 0.2}
    o, d = endpoints()
    with pytest.raises(VoyageError, match="No safe route"):
        Voyage(vessel=v0, objective="BALANCED", forecast=SyntheticForecast(),
               segments=segs, origin=o, destination=d)


def test_an_unknown_objective_is_refused():
    v0 = vessel()
    o, d = endpoints()
    with pytest.raises(VoyageError):
        Voyage(vessel=v0, objective="FASTEST", forecast=SyntheticForecast(),
               segments=planned_segments(v0, "BALANCED"), origin=o, destination=d)


def test_a_replacement_identical_to_the_current_route_is_not_offered(monkeypatch):
    """If the best replacement is the line already being sailed, offering it
    as a 'new route' would be noise."""
    v = make()
    _, _, remainder = tl.split_at(v.track, 0.0)
    assert _same_line(remainder, list(remainder))

    def same(self, sic, origin, destination, bergs, positions, sizes):
        return [s.as_dict() for s in tl.split_at(self.track, self.clock)[2]]

    monkeypatch.setattr(Voyage, "_plan_on", same)
    v2 = make(reissue=midvoyage())
    v2.advance(1e9)
    assert v2.counters["proposals"] == 0
    assert "REPLAN_NO_ALTERNATIVE" in types(v2)


def test_a_decision_on_the_wrong_proposal_is_refused():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    with pytest.raises(VoyageError):
        v.decide("P99", approve=True)
    with pytest.raises(VoyageError):
        make().decide("P1", approve=True)


# ----------------------------------------------- 18, 19: determinism, purity
def test_18_the_same_voyage_twice_gives_the_same_events_and_proposals():
    def run():
        v = make(reissue=midvoyage())
        v.advance(1e9)
        v.decide(v.pending.proposal_id, approve=True)
        v.advance(1e9)
        return json.dumps(v.snapshot(), sort_keys=True, default=str)
    assert run() == run()


def test_19_the_forecast_is_never_written_to():
    b = berg("B1", ROW + 1, 150)
    fields = {k: np.random.default_rng(k).random(open_water().shape).astype(np.float32) * 0.3
              for k in range(8)}
    fc = SyntheticForecast(fields=fields, bergs=[b])
    before = {k: v.copy() for k, v in fc._fields.items()}
    tracks_before = copy.deepcopy(fc._tracks)
    v = make(fc=fc)
    v.advance(1e9)
    if v.pending:
        v.decide(v.pending.proposal_id, approve=True)
        v.advance(1e9)
    for k in before:
        assert np.array_equal(before[k], fc._fields[k]), f"lead {k} was modified"
    assert fc._tracks == tracks_before


# ------------------------------------------------------ the event record
def test_every_event_carries_time_position_and_route_version():
    v = make(reissue=midvoyage())
    v.advance(1e9)
    v.decide(v.pending.proposal_id, approve=True)
    v.advance(1e9)
    seqs = [e.seq for e in v.events]
    assert seqs == list(range(1, len(seqs) + 1))
    times = [e.sim_hours for e in v.events]
    assert times == sorted(times), "events are recorded in simulated-time order"
    updated = next(e for e in v.events if e.type == "ROUTE_UPDATED")
    for k in ("distance_delta_km", "eta_delta_hours", "old_route", "new_route"):
        assert k in updated.details
    assert all(e.sim_time.endswith("Z") for e in v.events)


def test_the_snapshot_is_what_the_api_serves():
    from polaris.api.schemas import Meta, VoyageState
    from datetime import datetime, timezone
    v = make(reissue=midvoyage())
    v.advance(1e9)
    VoyageState(**v.snapshot(), meta=Meta(data_source="model", synthetic=False,
                                          generated_at=datetime.now(timezone.utc)))


def test_one_voyage_being_advanced_does_not_block_another():
    # A fortnight sailed in one request must not hold up a second voyage.
    import threading

    from polaris.voyage import store

    a, b = make(), make()
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.lock_for(a):
            held.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    try:
        assert store.lock_for(b).acquire(timeout=0.5)
        store.lock_for(b).release()
        assert not store.lock_for(a).acquire(timeout=0.1)   # same voyage: serialised
    finally:
        release.set()
        t.join()
