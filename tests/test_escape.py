"""The way back to the open sea: retreat time, its price, and its alert.

Synthetic fields on the real grid, with no land, so each test controls
exactly where the ice is and when. The scenario for the router and the
monitor is a walled box with a gap in its west and east walls: both gaps are
open on lead 0 and lead 2 and closed on lead 1, so a hull inside the box on
lead 1 is legal but has no way back.
"""

from __future__ import annotations

import numpy as np
import pytest

from polaris.db.models import IceClass
from polaris.grid import get_grid
from polaris.routing import escape as esc
from polaris.routing.alternatives import plan_routes
from polaris.routing.ice_cost import build_cost_grid, clear_cost_cache
from polaris.routing.timeaware import arrival_readings
from tests._voyage_fixtures import SyntheticForecast, lonlat, vessel

SHAPE = get_grid().shape
LAND = np.zeros(SHAPE, dtype=bool)
VALID = np.ones(SHAPE, dtype=bool)


@pytest.fixture(autouse=True)
def _fresh():
    clear_cost_cache()
    esc._CACHE.clear()
    yield


def water() -> np.ndarray:
    return np.zeros(SHAPE, dtype=np.float32)


# ------------------------------------------------------------ the metric --
def test_retreat_along_a_channel_is_its_steaming_time():
    from polaris.routing.astar import _ground_ratio

    v = vessel(IceClass.PC5)                      # limit 0.85
    f = water()
    f[140:161, 100:116] = 1.0                     # impassable block
    f[150, 100:111] = 0.5                         # a one-cell channel into it
    hours, labels = esc.retreat_field(f, LAND, VALID, v)
    step = get_grid().cell_size_m / 1000.0
    ratio = _ground_ratio(get_grid())
    h = lambda c: float(v.hours_per_km(float(f[150, c]))) * float(ratio[150, c])
    expected = sum(step * 0.5 * (h(c) + h(c - 1)) for c in range(100, 111))
    assert hours[150, 110] == pytest.approx(expected, rel=1e-5)
    assert hours[150, 99] == 0.0                  # open sea itself
    assert np.isnan(hours[145, 105])              # ice this hull may not enter
    # Retreat grows along the channel, one step at a time.
    assert all(hours[150, c] < hours[150, c + 1] for c in range(100, 110))


def test_a_pocket_has_no_way_back_and_its_own_label():
    v = vessel(IceClass.PC5)
    f = water()
    f[130:171, 100:151] = 1.0
    f[131:170, 101:150] = 0.0                     # open water, walled in
    hours, labels = esc.retreat_field(f, LAND, VALID, v)
    assert np.isinf(hours[150, 120])
    assert labels[150, 120] != labels[150, 90] and labels[150, 120] > 0
    assert hours[150, 90] == 0.0


def test_a_polynya_is_not_an_exit():
    v = vessel(IceClass.PC5)
    f = water()
    f[130:171, 100:151] = 0.5                     # navigable pack
    f[145:156, 120:131] = 0.0                     # a polynya inside it
    hours, _ = esc.retreat_field(f, LAND, VALID, v)
    assert hours[150, 125] > 0.0 and np.isfinite(hours[150, 125])
    assert hours[150, 125] > hours[150, 102]      # the polynya is deep in the pack


def test_a_grounded_berg_closes_water_like_land():
    v = vessel(IceClass.PC5)
    f = water()
    f[140:161, 100:116] = 1.0
    f[150, 100:111] = 0.5
    lon, lat = lonlat(150, 104)
    fp = esc.grounded_footprint([{"iceberg_id": "G", "lat": lat, "lon": lon,
                                  "length_km": 10.0, "is_grounded": True},
                                 {"iceberg_id": "D", "lat": lat, "lon": lon,
                                  "length_km": 300.0, "is_grounded": False}])
    assert fp[150, 104] and fp.sum() < 5         # only the grounded one counts
    hours, _ = esc.retreat_field(f, LAND, VALID, v, footprint=fp)
    assert np.isinf(hours[150, 110])              # the channel is plugged


def test_the_price_ramps_from_the_free_allowance_to_a_forecast_day():
    h = np.array([0.0, 6.0, 15.0, 24.0, 30.0, np.inf, np.nan])
    assert esc.escape_cost(h).tolist() == pytest.approx([0.0, 0.0, 2.0, 4.0, 4.0, 4.0, 0.0])


def test_the_heuristic_stays_admissible_and_the_cache_sees_the_field():
    v = vessel(IceClass.PC5)
    f = water()
    f[130:171, 100:151] = 0.5
    hours, _ = esc.retreat_field(f, LAND, VALID, v)
    plain = build_cost_grid(f, LAND, VALID, v, "SAFETY_FIRST")
    priced = build_cost_grid(f, LAND, VALID, v, "SAFETY_FIRST", escape_hours=hours)
    assert plain.min_density == priced.min_density == pytest.approx(1.0)
    assert (plain.blocked == priced.blocked).all()          # priced, never blocked
    deep = np.isfinite(hours) & (hours >= esc.CAP_HOURS)
    assert deep.any()
    added = (priced.density - plain.density)[deep]
    assert added == pytest.approx(0.70 * esc.ESCAPE_RISK, abs=1e-5)
    assert (priced.density == plain.density)[hours == 0.0].all()


# --------------------------------------------- the closing box scenario --
def box_fields() -> dict[int, np.ndarray]:
    """Walls with a west and an east gap: open on leads 0 and 2+, closed on 1."""
    base = water()
    base[130, 100:151] = base[170, 100:151] = 1.0
    base[130:171, 100] = base[130:171, 150] = 1.0
    open_ = base.copy()
    open_[150, 100] = open_[150, 150] = 0.0
    return {k: (base if k == 1 else open_) for k in range(8)}


def test_the_router_prefers_the_route_that_keeps_an_exit_open():
    v = vessel(IceClass.PC5)
    fields = box_fields()
    o, d = lonlat(150, 90), lonlat(150, 160)
    retreat = esc.projected_retreat(fields, LAND, VALID, v, *o)
    for label, eh in (("plain", None), ("priced", retreat)):
        opt = plan_routes(fields[0], LAND, VALID, v, o, d, profiles=["SAFETY_FIRST"],
                          escape_hours=eh)[0]
        s = esc.route_escape(arrival_readings([g.as_dict() for g in opt.score.segments],
                                              fields), fields, LAND, VALID, v, d)
        if label == "plain":
            assert s["cut_off"], "the straight line must cross the box on lead 1"
            plain_km = opt.score.distance_km
        else:
            assert not s["cut_off"], s
            assert opt.score.distance_km > plain_km           # it pays to go round


def test_the_final_approach_is_not_a_lost_corridor():
    v = vessel(IceClass.PC5)
    fields = box_fields()
    o, d = lonlat(150, 90), lonlat(150, 125)      # the destination is IN the box
    opt = plan_routes(fields[0], LAND, VALID, v, o, d, profiles=["SAFETY_FIRST"])[0]
    s = esc.route_escape(arrival_readings([g.as_dict() for g in opt.score.segments],
                                          fields), fields, LAND, VALID, v, d)
    assert not s["cut_off"] and s["final_approach_km"] > 0


def test_the_monitor_raises_escape_corridor_lost_and_proposes_a_replan():
    from polaris.voyage import monitor as mon
    from polaris.voyage.engine import State, Voyage

    v = vessel(IceClass.PC5)
    fields = box_fields()
    fc = SyntheticForecast(fields=fields)
    o, d = lonlat(150, 90), lonlat(150, 160)
    straight = plan_routes(fields[0], LAND, VALID, v, o, d, profiles=["BALANCED"],
                           simplify=False)[0]
    voyage = Voyage(vessel=v, objective="BALANCED", forecast=fc,
                    segments=[s.as_dict() for s in straight.score.segments],
                    origin=o, destination=d, voyage_id="ESC")
    a = mon.assess(voyage.track, 0.0, fc, v)
    lost = [f for f in a.findings if f.kind == "ESCAPE"]
    assert lost and lost[0].level == "replan" and lost[0].ref == "corridor-lost"
    assert "Escape corridor lost" in lost[0].reason
    assert not mon.hard_violations(a)             # legal: the way back is the issue
    assert voyage.snapshot()["active_route"]["escape"]["cut_off"]

    voyage.advance(1e9)
    assert voyage.state == State.AWAITING_NAVIGATOR_APPROVAL
    p = voyage.pending
    assert any(t["kind"] == "ESCAPE" for t in p.trigger)
    assert voyage.route_version == 1               # nothing changes until approved
    after = mon.assess(p.route, voyage.clock, fc, v)
    assert not [f for f in after.findings if f.kind == "ESCAPE" and f.level == "replan"]


def test_open_water_raises_nothing():
    from polaris.voyage import monitor as mon
    from tests._voyage_fixtures import endpoints, planned_segments
    from polaris.voyage.engine import Voyage

    v = vessel(IceClass.PC5)
    fc = SyntheticForecast()
    o, d = endpoints()
    voyage = Voyage(vessel=v, objective="BALANCED", forecast=fc,
                    segments=planned_segments(v), origin=o, destination=d, voyage_id="OW")
    assert not [f for f in mon.assess(voyage.track, 0.0, fc, v).findings
                if f.kind == "ESCAPE"]
    s = voyage.snapshot()["active_route"]["escape"]
    assert s["longest_hours"] == 0.0 and not s["cut_off"]


def test_the_advisory_says_what_was_found():
    from polaris.services.advisory import escape_advisory

    cut = {"cut_off": True, "cut_off_km": 530.2, "final_approach_km": 0.0,
           "first_cut_off": {"at_hours": 30.0, "lead_day": 1, "lat": -60.1,
                             "lon": 150.2, "hours": None},
           "longest_hours": 3.0, "longest": None, "km_beyond_a_day": 0.0,
           "cap_hours": 24.0}
    item = escape_advisory(["SAFETY_FIRST", "BALANCED"], cut)
    assert item.code == "ESCAPE_CORRIDOR_LOST" and item.severity.value == "warning"
    assert "530 km" in item.message and "T+30 h" in item.message
    long = {**cut, "cut_off": False, "first_cut_off": None, "longest_hours": 32.1,
            "km_beyond_a_day": 108.5,
            "longest": {"at_hours": 95.0, "lead_day": 3, "lat": -66.2, "lon": 140.1,
                        "hours": 32.1}}
    item = escape_advisory("BALANCED", long)
    assert item.code == "ESCAPE_LONG_RETREAT" and item.severity.value == "caution"
    assert "32 h" in item.message and "108 km" in item.message
    short = {**long, "longest_hours": 5.0, "km_beyond_a_day": 0.0}
    assert escape_advisory("BALANCED", short) is None
    assert "—" not in cut.get("method", "") + item.message
