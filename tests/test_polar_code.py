"""IMO POLARIS (MSC.1/Circ.1519): the tables, the formula, the criteria, and
the route assessment built on them.

MSC.1/Circ.1519 publishes no worked numerical examples, so the formula is
tested on regimes whose outcome follows by hand from 1.2.2 and Table 1.1,
and the two Risk Index Value tables are tested cell by cell against the rows
below. Those rows were generated from the circular's own PDF (the Nautical
Institute's copy of the IMO edocs final document), not typed, so a slip in
the module's hand-entered tables cannot hide behind the same slip here.
"""

from __future__ import annotations

import numpy as np
import pytest

from polaris.db.models import IceClass
from polaris.routing import polar_code as pc
from polaris.routing.timeaware import arrival_readings, ice_at_arrival

# ---- MSC.1/Circ.1519 Appendix, pages 7 and 8, row by row ------------------
TABLE_1_3 = """
    PC1 | 3 3 3 3 2 2 2 2 2 2 1 1
    PC2 | 3 3 3 3 2 2 2 2 2 1 1 0
    PC3 | 3 3 3 3 2 2 2 2 2 1 0 -1
    PC4 | 3 3 3 3 2 2 2 2 1 0 -1 -2
    PC5 | 3 3 3 3 2 2 1 1 0 -1 -2 -2
    PC6 | 3 2 2 2 2 1 1 0 -1 -2 -3 -3
    PC7 | 3 2 2 2 1 1 0 -1 -2 -3 -3 -3
    IA Super | 3 2 2 2 2 1 0 -1 -2 -3 -4 -4
    IA | 3 2 2 2 1 0 -1 -2 -3 -4 -5 -5
    IB | 3 2 2 1 0 -1 -2 -3 -4 -5 -6 -6
    IC | 3 2 1 0 -1 -2 -3 -4 -5 -6 -7 -8
    Not Ice Strengthened | 3 1 0 -1 -2 -3 -4 -5 -6 -7 -8 -8
"""

TABLE_1_4 = """
    PC1 | 3 3 3 3 2 2 2 2 2 2 1 1
    PC2 | 3 3 3 3 2 2 2 2 2 1 1 0
    PC3 | 3 3 3 3 2 2 2 2 2 1 0 -1
    PC4 | 3 3 3 3 2 2 2 2 1 0 -1 -2
    PC5 | 3 3 3 3 2 2 2 2 1 -1 -2 -2
    PC6 | 3 2 2 2 2 1 2 1 0 -2 -3 -3
    PC7 | 3 2 2 2 1 1 1 0 -1 -3 -3 -3
    IA Super | 3 2 2 2 2 1 1 0 -1 -3 -4 -4
    IA | 3 2 2 2 1 0 0 -1 -2 -4 -5 -5
    IB | 3 2 2 1 0 -1 -1 -2 -3 -5 -6 -6
    IC | 3 2 1 0 -1 -2 -2 -3 -4 -6 -7 -8
    Not Ice Strengthened | 3 1 0 -1 -2 -3 -3 -4 -5 -7 -8 -8
"""

HEADINGS = ["Ice-Free", "New Ice", "Grey Ice", "Grey White Ice",
            "Thin First Year Ice 1st Stage", "Thin First Year Ice 2nd Stage",
            "Medium First Year Ice less than 1 m thick", "Medium First Year Ice",
            "Thick First Year Ice", "Second Year Ice",
            "Light Multi Year Ice, less than 2.5 m thick", "Heavy Multi Year Ice"]


def _parse(block: str) -> dict[str, tuple[int, ...]]:
    rows = {}
    for line in block.strip().splitlines():
        name, values = line.split("|")
        rows[name.strip()] = tuple(int(v) for v in values.split())
    return rows


# ------------------------------------------------------------------ tables --
def test_table_1_3_is_the_circulars_cell_for_cell():
    assert pc.RIV_TABLE == _parse(TABLE_1_3)


def test_table_1_4_is_the_circulars_cell_for_cell():
    assert pc.RIV_TABLE_DECAYED == _parse(TABLE_1_4)


def test_columns_are_the_circulars_ice_types_in_its_order():
    assert [label for _, label in pc.ICE_TYPES] == HEADINGS


def test_every_hull_class_in_the_system_has_its_row():
    for ice_class in IceClass:
        assert pc.class_row(ice_class) in pc.RIV_TABLE
    assert pc.class_row(IceClass.IA_SUPER) == "IA Super"
    assert pc.class_row(IceClass.IA) == "IA"
    assert pc.class_row(IceClass.NONE) == "Not Ice Strengthened"


def test_standard_values_are_used_unless_decay_is_asked_for():
    assert pc.riv(IceClass.PC5, "thick_fy") == 0
    assert pc.riv(IceClass.PC5, "thick_fy", decayed=True) == 1
    assert pc.riv(IceClass.IA, "medium_fy_lt_1m") == -1
    assert pc.riv(IceClass.IA, "medium_fy_lt_1m", decayed=True) == 0


def test_an_unknown_ice_type_is_refused():
    with pytest.raises(ValueError):
        pc.riv(IceClass.PC5, "pancake")


# ----------------------------------------------------------------- formula --
@pytest.mark.parametrize("ice_class, regime, expected", [
    # 1.2.2 by hand: tenths x RIV, ice-free water included.
    (IceClass.PC5, {"thick_fy": 10}, 0.0),
    (IceClass.PC5, {"second_year": 10}, -10.0),
    (IceClass.PC5, {"second_year": 5, "ice_free": 5}, 10.0),        # -5 + 15
    (IceClass.PC3, {"heavy_my": 3, "second_year": 4, "ice_free": 3}, 10.0),  # -3 + 4 + 9
    (IceClass.IA, {"thick_fy": 6, "ice_free": 4}, -6.0),           # -18 + 12
    (IceClass.IA, {"thick_fy": 5, "ice_free": 5}, 0.0),            # -15 + 15
    (IceClass.IA_SUPER, {"thick_fy": 6, "ice_free": 4}, 0.0),      # -12 + 12
    (IceClass.PC7, {"heavy_my": 10}, -30.0),
    (IceClass.NONE, {"ice_free": 10}, 30.0),
])
def test_rio_is_the_sum_of_tenths_times_riv(ice_class, regime, expected):
    assert pc.rio(regime, ice_class) == pytest.approx(expected, abs=1e-12)


def test_a_regime_must_account_for_all_ten_tenths():
    with pytest.raises(ValueError):
        pc.rio({"thick_fy": 6}, IceClass.PC5)              # the ice-free 4 missing
    with pytest.raises(ValueError):
        pc.rio({"thick_fy": 11, "ice_free": -1}, IceClass.PC5)


def test_concentration_form_equals_the_regime_form_everywhere():
    for ice_class in IceClass:
        for ice_type in pc.ICE_TYPE_KEYS:
            for c in (0.0, 0.1, 0.25, 0.5, 0.63, 0.9, 1.0):
                regime = {ice_type: 10 * c, "ice_free": 10 * (1 - c)} \
                    if ice_type != "ice_free" else {"ice_free": 10.0}
                assert pc.rio_from_concentration(c, ice_class, ice_type) == pytest.approx(
                    pc.rio(regime, ice_class), abs=1e-9), (ice_class, ice_type, c)


def test_array_and_scalar_agree():
    c = np.linspace(0, 1, 11)
    arr = pc.rio_from_concentration(c, IceClass.IA)
    assert arr == pytest.approx([pc.rio_from_concentration(v, IceClass.IA) for v in c])


def test_float32_noise_cannot_cross_a_threshold():
    # 6 tenths of thick first-year ice for IA Super is exactly RIO 0 (normal);
    # float32 stores 0.6 as 0.6000000238.
    value = pc.rio_from_concentration(np.float32(0.6), IceClass.IA_SUPER)
    assert value == pytest.approx(0.0, abs=1e-9)
    assert pc.operation_level(value, IceClass.IA_SUPER) == "normal"


# ---------------------------------------------------------------- criteria --
@pytest.mark.parametrize("value, polar_class, below_pc7", [
    (0.0, "normal", "normal"),
    (5.0, "normal", "normal"),
    (-0.1, "elevated", "special"),
    (-10.0, "elevated", "special"),
    (-10.1, "special", "special"),
])
def test_table_1_1(value, polar_class, below_pc7):
    for c in (IceClass.PC3, IceClass.PC5, IceClass.PC7):
        assert pc.operation_level(value, c) == polar_class
    for c in (IceClass.IA_SUPER, IceClass.IA, IceClass.NONE):
        assert pc.operation_level(value, c) == below_pc7


def test_table_1_2_speed_limits():
    assert pc.ELEVATED_SPEED_LIMIT_KN["PC1"] == 11
    assert pc.ELEVATED_SPEED_LIMIT_KN["PC2"] == 8
    for row in ("PC3", "PC4", "PC5"):
        assert pc.ELEVATED_SPEED_LIMIT_KN[row] == 5
    for row in ("PC6", "PC7", "IA Super", "IA", "IB", "IC", "Not Ice Strengthened"):
        assert pc.ELEVATED_SPEED_LIMIT_KN[row] == 3
    assert set(pc.ELEVATED_SPEED_LIMIT_KN) == set(pc.RIV_TABLE)


# -------------------------------------------------------- route assessment --
def _reading(sic, km=10.0, h=1.0):
    return {"distance_km": km, "sic": sic, "at_hours": h, "lead_day": 0,
            "lat": -66.0, "lon": 140.0}


def test_route_assessment_levels_km_and_worst():
    # PC5 in thick first-year: RIO = 30 - 30c, never below 0, so normal.
    s = pc.route_assessment([_reading(0.2), _reading(1.0), _reading(None)], IceClass.PC5)
    assert s["level"] == "normal" and s["rio_min"] == 0.0
    assert s["km"] == {"normal": 20.0, "elevated": 0.0, "special": 0.0}
    assert s["unassessed_km"] == 10.0 and s["speed_limit_kn"] is None
    assert s["worst"]["sic"] == 1.0

    # IA in thick first-year: RIO = 30 - 60c; 0.52 gives -1.2, special.
    s = pc.route_assessment([_reading(0.4, h=1), _reading(0.52, h=2)], IceClass.IA)
    assert s["level"] == "special" and s["rio_min"] == pytest.approx(-1.2)
    assert s["km"]["special"] == 10.0 and s["km"]["normal"] == 10.0
    assert s["first_non_normal"]["at_hours"] == 2.0

    # PC5 in second-year ice: RIO = 30 - 40c; 1.0 gives -10, elevated, 5 kn.
    s = pc.route_assessment([_reading(1.0)], IceClass.PC5, ice_type="second_year")
    assert s["level"] == "elevated" and s["speed_limit_kn"] == 5


def test_a_route_beyond_the_forecast_has_no_outcome():
    s = pc.route_assessment([_reading(None)], IceClass.PC5)
    assert s["level"] is None and s["rio_min"] is None and s["worst"] is None


def test_a_zero_outcome_never_reads_negative():
    s = pc.route_assessment([_reading(0.5)], IceClass.IA)       # 30 - 60 x 0.5
    assert str(s["rio_min"]) == "0.0"


def test_the_assumption_travels_with_every_result():
    s = pc.route_assessment([_reading(0.3)], IceClass.PC5)
    assert s["table"] == "1.3" and s["ice_type"] == "thick_fy"
    assert "Thick First Year Ice" in s["assumption"]
    assert "MSC.1/Circ.1519" in s["method"]


# ---------------------------------------------- same ice as the hull check --
def _fields():
    rng = np.random.default_rng(7)
    from polaris.grid import get_grid
    shape = get_grid().shape
    return {k: rng.uniform(0.0, 0.9, shape).astype(np.float32) for k in range(8)}


def _segments():
    from polaris.grid import get_grid
    grid = get_grid()
    lons, lats = grid.rowcol_to_lonlat(np.array([150, 160, 170, 180]),
                                       np.array([100, 110, 120, 130]))
    return [{"to_lon": float(lo), "to_lat": float(la), "hours": 60.0,
             "distance_km": 25.0} for lo, la in zip(lons, lats)]


def test_arrival_readings_are_what_the_hull_limit_check_reads():
    fields, segs = _fields(), _segments()
    readings = arrival_readings(segs, fields)
    check = ice_at_arrival(segs, fields, limit=0.5)
    assessed = [r["sic"] for r in readings if r["sic"] is not None]
    assert check["worst_sic"] == max(assessed)
    assert check["unassessed_km"] == sum(r["distance_km"] for r in readings
                                         if r["sic"] is None)
    assert [v["at_hours"] for v in check["violations"]] == [
        round(r["at_hours"], 2) for r in readings
        if r["sic"] is not None and r["sic"] > 0.5 + 1e-6]
    # 60 h per leg: leads 2, 5 and (at 180 h) 7; 240 h is past the horizon.
    assert [r["lead_day"] for r in readings] == [2, 5, 7, None]


# --------------------------------------------- the voyage, and the planner --
def test_the_voyage_reads_the_ice_the_monitor_reads():
    """RIO ahead is computed from the monitor's own arrival-time readings."""
    from polaris.voyage import monitor as mon
    from polaris.voyage.engine import Voyage
    from tests._voyage_fixtures import (
        SyntheticForecast, endpoints, open_water, planned_segments, vessel,
    )

    v = vessel(IceClass.IA)                    # limit 0.55
    field = open_water()
    field[:, 120:140] = 0.52                   # legal for the hull, RIO -1.2
    fc = SyntheticForecast(fields={k: field for k in range(8)})
    o, d = endpoints()
    voyage = Voyage(vessel=v, objective="BALANCED", forecast=fc,
                    segments=planned_segments(v), origin=o, destination=d,
                    voyage_id="PC")
    ahead = voyage.snapshot()["active_route"]["polar_code"]
    seen = mon.assess(voyage.track, 0.0, fc, v).max_sic_ahead

    assert seen == pytest.approx(0.52, abs=1e-6)
    assert ahead["worst"]["sic"] == pytest.approx(seen, abs=1e-3)
    assert ahead["rio_min"] == pytest.approx(
        round(pc.rio_from_concentration(seen, IceClass.IA), 2), abs=1e-9)
    assert ahead["level"] == "special"          # stricter than the 0.55 limit
    assert not mon.hard_violations(mon.assess(voyage.track, 0.0, fc, v))


def test_the_advisory_quotes_the_circular_and_only_when_needed():
    from polaris.services.advisory import polar_code_advisory

    normal = pc.route_assessment([_reading(0.3)], IceClass.PC5)
    assert polar_code_advisory("BALANCED", normal) is None

    special = pc.route_assessment([_reading(0.52)], IceClass.IA)
    item = polar_code_advisory("BALANCED", special)
    assert item.code == "POLAR_CODE_SPECIAL_CONSIDERATION"
    assert item.severity.value == "warning" and "1.5.3" in item.message

    elevated = pc.route_assessment([_reading(1.0)], IceClass.PC5, ice_type="second_year")
    item = polar_code_advisory("SAFETY_FIRST", elevated)
    assert item.code == "POLAR_CODE_ELEVATED_RISK"
    assert item.severity.value == "caution" and "5 knots" in item.message


def test_every_planned_option_carries_its_polar_code(client):
    body = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "lead_day": 0}).json()
    codes = {a["code"] for a in body["advisories"]}
    for option in body["options"]:
        s = option["polar_code"]
        assert s["ice_class_row"] == "PC5" and s["table"] == "1.3"
        worst = s["worst"]
        # `worst.sic` is shown to 3 decimals: recomputing from it can differ by
        # up to 0.0005 x 30 (PC5's slope in thick first-year) + 0.005.
        assert s["rio_min"] == pytest.approx(
            round(pc.rio_from_concentration(worst["sic"], "PC5"), 2), abs=0.021)
        assert s["level"] == pc.operation_level(s["rio_min"], "PC5")
        assert (s["km"]["normal"] + s["km"]["elevated"] + s["km"]["special"]
                == pytest.approx(s["assessed_km"], abs=0.5))
    # PC5 in first-year ice never leaves normal operation (RIO = 30 - 30c).
    assert all(o["polar_code"]["level"] == "normal" for o in body["options"])
    assert not {"POLAR_CODE_ELEVATED_RISK", "POLAR_CODE_SPECIAL_CONSIDERATION"} & codes


def test_one_advisory_names_every_route_that_shares_an_outcome():
    from polaris.services.advisory import polar_code_advisory

    special = pc.route_assessment([_reading(0.52)], IceClass.IA)
    item = polar_code_advisory(["SAFETY_FIRST", "BALANCED", "SPEED_FIRST"], special)
    assert item.title.endswith("on the SAFETY_FIRST, BALANCED and SPEED_FIRST routes")
    assert "on these routes" in item.message
    assert item.evidence["profiles"] == ["SAFETY_FIRST", "BALANCED", "SPEED_FIRST"]


def test_a_legal_route_can_still_need_special_consideration(client):
    """Hobart to Dumont d'Urville, 15 Nov 2023, 1A Super: the corridor stays
    inside the hull's 65% limit at arrival time, and still meets ice for
    which the Polar Code says operation is subject to special consideration.
    That is the case the concentration limit alone cannot show."""
    places = {p["place_id"]: p for p in client.get("/api/v1/places").json()["places"]}
    at = lambda pid: {"lon": places[pid]["approach"]["lon"], "lat": places[pid]["approach"]["lat"]}
    body = client.post("/api/v1/routes/optimize", json={
        "origin": at("PORT-HBA"), "destination": at("STN-DDU"),
        "ship_id": "POLARIS-DEMO-4", "departure_date": "2023-11-15", "lead_day": 1,
        "include_icebergs": False}).json()
    assert body["options"], body
    for option in body["options"]:
        s = option["polar_code"]
        assert s["ice_class_row"] == "IA Super"
        assert s["worst"]["sic"] <= 0.65 + 1e-6          # legal for the hull
        assert s["level"] == "special" and s["rio_min"] < 0
        # 0.0005 x 50 (IA Super's slope) + 0.005 from the displayed rounding.
        assert s["rio_min"] == pytest.approx(
            round(pc.rio_from_concentration(s["worst"]["sic"], "IA Super"), 2), abs=0.031)
    polar = [a for a in body["advisories"] if a["code"].startswith("POLAR_CODE")]
    outcomes = {(o["polar_code"]["rio_min"], o["polar_code"]["worst"]["lat"],
                 o["polar_code"]["worst"]["lon"]) for o in body["options"]}
    assert len(polar) == len(outcomes)                    # one per distinct outcome
    assert all(a["severity"] == "warning" for a in polar)


def test_vectorised_readings_equal_point_by_point_reads():
    """One array projection must give exactly the cells per-point calls give."""
    from polaris.grid import get_grid
    from polaris.routing.timeaware import lead_for

    grid = get_grid()
    fields = _fields()
    rng = np.random.default_rng(3)
    lons, lats = grid.rowcol_to_lonlat(rng.integers(0, 332, 200), rng.integers(0, 316, 200))
    segs = [{"to_lon": float(lo), "to_lat": float(la), "hours": 0.9, "distance_km": 25.0}
            for lo, la in zip(lons, lats)]
    readings = arrival_readings(segs, fields)
    t = 0.0
    for s, r in zip(segs, readings):
        t += s["hours"]
        k = lead_for(t, 7)
        row, col = (int(v) for v in grid.lonlat_to_rowcol(s["to_lon"], s["to_lat"]))
        expected = float(np.nan_to_num(fields[k][row, col], nan=1.0))
        assert r["sic"] == expected and r["lead_day"] == k


def test_the_voyage_summary_equals_one_built_from_sic_at():
    from polaris.voyage import monitor as mon
    from polaris.voyage.engine import Voyage
    from tests._voyage_fixtures import (
        SyntheticForecast, endpoints, planned_segments, vessel,
    )

    rng = np.random.default_rng(11)
    from polaris.grid import get_grid
    shape = get_grid().shape
    fc = SyntheticForecast(fields={k: rng.uniform(0, 0.8, shape).astype(np.float32)
                                   for k in range(8)})
    v = vessel(IceClass.IA_SUPER)
    o, d = endpoints()
    voyage = Voyage(vessel=v, objective="BALANCED", forecast=fc,
                    segments=planned_segments(v), origin=o, destination=d, voyage_id="EQ")
    _, _, remainder = mon.tl.split_at(voyage.track, 0.0)
    by_point = pc.route_assessment(
        [{"at_hours": s.t1, "lead_day": fc.lead_at(s.t1), "lat": s.to_lat, "lon": s.to_lon,
          "distance_km": s.distance_km, "sic": fc.sic_at(s.t1, s.to_lat, s.to_lon)}
         for s in remainder], v.ice_class)
    assert mon.polar_code_ahead(voyage.track, 0.0, fc, v) == by_point
