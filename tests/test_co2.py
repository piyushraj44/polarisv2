"""CO2 beside every fuel figure, and the alert's CPA/TCPA wording.

CO2 is the fuel estimate times one published factor, so what these tests pin
is that the factor is the IMO's, that every surface derives it from the fuel
figure beside it, and that the console formats what the API sends rather
than computing numbers of its own.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from polaris.routing.vessels import CO2_PER_TONNE_FUEL, co2_tonnes

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
CONSOLE = FRONTEND / "assets" / "js" / "console.js"
LIB = FRONTEND / "assets" / "js" / "lib.js"
NODE = shutil.which("node")


# ----------------------------------------------------------- the factor --
def test_the_factor_is_the_imo_one_for_gas_oil():
    # MEPC.364(79), 2.2.1: diesel/gas oil, carbon content 0.8744, CF 3.206.
    assert CO2_PER_TONNE_FUEL == 3.206
    assert 0.8744 * 44.0 / 12.0 == pytest.approx(CO2_PER_TONNE_FUEL, abs=5e-4)
    assert co2_tonnes(10.0) == pytest.approx(32.06)
    assert co2_tonnes(0.0) == 0.0


def test_a_route_option_reports_co2_from_its_own_fuel_figure():
    from polaris.api.schemas import RouteOptionOut

    o = RouteOptionOut(profile="BALANCED", waypoints=[], distance_km=2251.0,
                       duration_hours=87.0, fuel_tonnes=70.082, risk_score=17.0,
                       risk_band="low", max_sic=0.24, mean_sic=0.05,
                       heavy_ice_km=0.0, closest_iceberg_km=None,
                       mean_speed_kn=13.9, risk_breakdown={}, weights={},
                       diversified=False)
    assert o.model_dump()["co2_tonnes"] == 224.683        # 70.082 x 3.206
    props = RouteOptionOut.model_json_schema(mode="serialization")["properties"]
    assert "3.206" in props["co2_tonnes"]["description"]


def test_the_saving_against_the_conventional_plan_carries_co2():
    from polaris.routing.baseline import Baseline, saving_against
    from polaris.routing.scoring import RouteScore

    score = RouteScore(distance_km=2000.0, duration_hours=80.0, fuel_tonnes=20.0,
                       risk_score=10.0, max_sic=0.3, mean_sic=0.1,
                       heavy_ice_km=0.0, closest_iceberg_km=None,
                       mean_speed_kn=13.5, risk_breakdown={}, segments=[])
    base = Baseline(available=True, waypoints=[], score=score, beset_cells=0,
                    reason="")
    sv = saving_against(base, fuel_tonnes=18.0, duration_hours=79.0)
    assert sv["fuel_saved_tonnes"] == 2.0
    assert sv["co2_saved_tonnes"] == pytest.approx(6.412)
    assert sv["baseline_co2_tonnes"] == pytest.approx(64.12)
    assert base.as_dict()["co2_tonnes"] == pytest.approx(64.12)


def test_voyage_totals_proposals_and_the_route_update_carry_co2():
    from polaris.voyage import timeline as tl
    from tests.test_voyage import make, midvoyage

    v = make(reissue=midvoyage())
    v.advance(1e9)
    p = v.pending
    assert p is not None
    t = tl.totals(v.track)
    assert t["co2_tonnes"] == pytest.approx(t["fuel_tonnes"] * 3.206, abs=1e-3)
    d = p.deltas()
    assert d["co2_tonnes"] == pytest.approx(
        round((p.after["fuel_tonnes"] - p.before["fuel_tonnes"]) * 3.206, 2), abs=1e-9)

    v.decide(p.proposal_id, approve=True)
    upd = next(e for e in v.events if e.type == "ROUTE_UPDATED").details
    moved = upd["new_route"]["fuel_tonnes"] - upd["old_route"]["fuel_tonnes"]
    assert upd["co2_delta_tonnes"] == pytest.approx(round(moved * 3.206, 2), abs=1e-9)
    assert upd["new_route"]["co2_tonnes"] == pytest.approx(
        upd["new_route"]["fuel_tonnes"] * 3.206, abs=1e-3)


def test_the_advisories_that_quote_fuel_quote_its_co2():
    from polaris.services.advisory import _fuel_delta

    # At whole tonnes this read "0 t of fuel more".
    assert _fuel_delta(0.3) == "0.3 t of fuel more (1.0 t of CO₂)"
    assert _fuel_delta(-2.0) == "2.0 t of fuel less (6.4 t of CO₂)"
    assert _fuel_delta(0.01) == "no change in fuel"


def test_the_optimize_response_carries_co2_wherever_it_carries_fuel(client):
    body = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "lead_day": 0}).json()
    assert body["options"], body
    # Rounded fuel is 3 decimals; CO2 from the unrounded figure can differ by
    # 0.0005 x 3.206 plus its own rounding.
    tol = 0.0005 * 3.206 + 0.0005 + 1e-9
    for o in body["options"]:
        assert o["co2_tonnes"] == round(o["fuel_tonnes"] * 3.206, 3)
        sv = o["saving"]
        if sv.get("available"):
            assert sv["co2_saved_tonnes"] == pytest.approx(
                sv["fuel_saved_tonnes"] * 3.206, abs=tol)
    b = body["baseline"]
    if b.get("available"):
        assert b["co2_tonnes"] == pytest.approx(b["fuel_tonnes"] * 3.206, abs=tol)
    cmp = body["comparison"]
    assert cmp["co2_spread_tonnes"] == pytest.approx(
        cmp["fuel_spread_tonnes"] * 3.206, abs=tol)
    passage = [a for a in body["advisories"] if a["code"] == "PASSAGE_ESTIMATE"]
    assert passage and all("t of CO₂" in a["message"] for a in passage)


# ------------------------------------------------------------ the console --
def _function(src: str, name: str) -> str:
    m = re.search(rf"^(?:export )?function {name}\(", src, re.M)
    assert m, f"no function {name}"
    i = src.index("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[m.start():j + 1].removeprefix("export ")
    raise AssertionError(f"unbalanced braces in {name}")


def _const(src: str, name: str) -> str:
    m = re.search(rf"^const {name} = .*?;\s*$", src, re.M | re.S)
    assert m, f"no const {name}"
    return m.group(0)


def _run(script: str):
    src = CONSOLE.read_text(encoding="utf-8")
    lib = LIB.read_text(encoding="utf-8")
    code = "\n".join(
        [_function(lib, "fmt")]
        + [_const(src, c) for c in ("attrText", "CO2_NOTE", "CPA", "TCPA")]
        + [_function(src, f) for f in ("signedFig", "costLine", "fmtDur", "_findingLine")]
        + ["let S = { clock: 0 };", script])
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True,
                         timeout=60, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_console_formats_co2_and_never_prints_minus_zero():
    got = _run("""console.log(JSON.stringify({
      signs: [signedFig(0.47, 1), signedFig(-0.02, 1), signedFig(-0.06, 1), signedFig(20.4, 0)],
      cost: costLine(20.3, 0.47, 1.51, 0.7),
      note: CO2_NOTE }));""")
    assert got["signs"] == ["+0.5", "0.0", "-0.1", "+20"]
    assert got["cost"] == ("+20 km &middot; +0.5 t fuel &middot; +1.5 t CO₂ "
                           "&middot; +42 min")
    assert str(CO2_PER_TONNE_FUEL) in got["note"]
    # The route cards' CO2 saved figure carries the same note as its tooltip.
    cards = CONSOLE.read_text(encoding="utf-8")
    assert "into the ice that verified. ${CO2_NOTE}" in cards
    assert "<span>CO₂ saved</span>" in cards


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_iceberg_alert_speaks_in_cpa_and_tcpa():
    got = _run("""console.log(JSON.stringify(_findingLine({ kind: 'ICEBERG',
      ref: 'B09B', at_hours: 82, metrics: { cpa_km: 98.2, length_km: 102,
      safety_radius_km: 108, r90_km: 27 } })));""")
    assert "<strong>B09B</strong> (102 km across): " in got
    assert 'CPA</abbr> <strong>98 km</strong>' in got
    assert 'TCPA</abbr> <strong>3 d 10 h</strong>' in got
    assert 'title="Closest point of approach' in got
    assert "108 km keep-out" in got
    assert "—" not in got
