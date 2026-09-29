"""The console's right rail: one ETA, compact route cards, one assessment.

Functions are lifted verbatim out of console.js and run in Node, so what is
checked is the code the browser runs. The rest are checks on the page and
the script as shipped: the copy that was taken out stays out, and each route
card carries only what separates the routes.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
JS = (FRONTEND / "assets" / "js" / "console.js").read_text(encoding="utf-8")
HTML = (FRONTEND / "console.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
node = pytest.mark.skipif(NODE is None, reason="Node is not installed")


def _function(name: str) -> str:
    m = re.search(rf"^(async )?function {name}\(", JS, re.M)
    assert m, f"console.js has no function {name}"
    i = JS.index("{", m.end())
    depth = 0
    for j in range(i, len(JS)):
        depth += {"{": 1, "}": -1}.get(JS[j], 0)
        if depth == 0:
            return JS[m.start():j + 1]
    raise AssertionError(name)


def _const(name: str) -> str:
    m = re.search(rf"^const {name} = .*?;\s*$", JS, re.M | re.S)
    assert m, f"console.js has no const {name}"
    return m.group(0)


def run(parts: list[str], script: str):
    code = "\n".join(parts + [script])
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True,
                         encoding="utf-8", timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


STUBS = """
const fmt = (v, d = 0) => Number(v).toLocaleString('en-GB',
  { minimumFractionDigits: d, maximumFractionDigits: d });
const cssVar = (name, fallback) => name;
const attrText = (s) => String(s);
const severityColour = () => '#c00';
const routeColour = () => '#00c';
let S = {};
"""


# ------------------------------------------------------------ removed copy
REMOVED = [
    "All three profiles returned the same corridor",
    "inventing a third option would be dishonest",
    "Change one thing and see the same corridor planned",
    "Closest approach and time to it, checked in time",
    "Track is clear",
    "Routing to the nearest navigable water",
    "of open ocean to the ice-routing",
    "Or click the chart to drop a waypoint",
    "How much iceberg probability you are willing",
    "With this off, bergs are avoided",
    "Estimated arrival",
    "days from 08:00 on",
]


@pytest.mark.parametrize("text", REMOVED)
def test_the_removed_copy_is_gone(text):
    flat = lambda s: re.sub(r"\s+", " ", s)  # noqa: E731
    assert text not in flat(HTML) and text not in flat(JS)


def test_the_passage_pane_is_its_eta():
    pane = re.search(r'<section class="pane pane--summary".*?</section>', HTML, re.S).group(0)
    assert re.search(r'<span class="sum__k">ETA</span>', pane)
    for gone in ("sumDist", "sumTime", "sumFuel", "sumSpeed", "sumSic", "sumRisk",
                 "sumEtaSub", "sumPc", "sumChecks"):
        assert gone not in pane and gone not in JS, gone
    summary = _function("renderSummary")
    assert "fmtDay(etaFor(o.duration_hours))" in summary


def test_the_two_fields_can_no_longer_be_switched_off():
    layers = _function("buildLayers")
    assert "Sea-ice concentration" not in layers
    assert "Iceberg probability field" not in layers
    assert re.search(r"layers: \{ ice: true, hazard: true", JS)


def test_no_route_card_carries_the_checks():
    cards = _function("renderOptions")
    for gone in ("routeChecks(", "polarCode(", "assessmentRows(", "Polar Code",
                 "Way back", "Ice above", "stress"):
        assert gone not in cards, gone
    for kept in ("ETA", "Fuel saved", "CO₂ saved", "savingOf(o)"):
        assert kept in cards, kept


def test_the_assessment_is_one_pane_for_the_selected_route():
    assert 'id="assessPane"' in HTML and HTML.count('id="assessRows"') == 1
    assert "renderAssessment();" in _function("renderSummary")


# ------------------------------------------------------ the figures shown
PARTS = [STUBS, _const("PC_TOKEN"), _const("PC_SHORT"), _const("pct"),
         _const("PROFILE_LABEL"), _const("SAFEST_REROUTED"),
         _function("signedRio") if re.search(r"^function signedRio", JS, re.M) else _const("signedRio"),
         _function("polarCode"), _function("polarCodeTip"), _function("fmtDur"),
         _function("routeChecks"), _function("assessmentRows"), _function("routeLabel"),
         _function("savingOf")]


@node
def test_the_saving_is_the_apis_for_a_planned_route():
    got = run(PARTS, """
      const o = { saving: { available: true, fuel_saved_tonnes: 9.8, co2_saved_tonnes: 31.4,
                            fuel_saved_pct: 3.7 } };
      console.log(JSON.stringify(savingOf(o)));""")
    assert got == {"fuel": 9.8, "co2": 31.4, "pct": 3.7}


@node
def test_a_rerouted_routes_saving_is_the_same_subtraction():
    got = run(PARTS, """
      S._payload = { baseline: { available: true, fuel_tonnes: 265.2, co2_tonnes: 850.2 } };
      const r = { rerouted: true, saving: {}, fuel_tonnes: 256.6, co2_tonnes: 822.7 };
      const first = savingOf(r);
      const planned = savingOf({ saving: {}, fuel_tonnes: 1, co2_tonnes: 3 });
      S._payload = { baseline: { available: false } };
      console.log(JSON.stringify([first, planned, savingOf(r)]));""")
    first, planned, unavailable = got
    assert planned is None           # only a rerouted route is worked out here
    assert first["fuel"] == pytest.approx(265.2 - 256.6)
    assert first["co2"] == pytest.approx(850.2 - 822.7)
    assert first["pct"] == pytest.approx(100 * (265.2 - 256.6) / 265.2)
    assert unavailable is None


@node
def test_the_assessment_reads_as_the_navigator_quoted_it():
    got = run(PARTS, """
      const o = {
        polar_code: { rio_min: 24.21, level: 'normal', level_label: 'Normal operation',
          method: 'IMO POLARIS', ice_class_row: 'PC5', assumption: 'all ice FY' },
        escape: { assessed_km: 100, cut_off: false, longest_hours: 1.38, cap_hours: 24,
          method: 'm' },
        ice_risk: { available: true, worst: null, limit: 0.85, method: 'm',
          fitted_on: ['a', 'b'], scored_on: ['c', 'd'], test_worst_reliability_gap: 0.05 },
        stress: { fragility: 0, worst: null, bergs: [], method: 'm', buffer_rule: 'b' },
      };
      const berg = { ...o, stress: { fragility: 0.004, worst: 'D30B', method: 'm',
        buffer_rule: 'b', bergs: [{ iceberg_id: 'D30B', sampled: true, p: 0.004 }] } };
      console.log(JSON.stringify([assessmentRows(o).map((r) => [r.label, r.value]),
        assessmentRows(berg).at(-1).value]));""")
    rows, with_berg = got
    assert rows == [["Polar Code RIO", "+24.2 · normal operation"],
                    ["Way back to open sea", "within 1 h 23"],
                    ["Ice above hull limit", "under 1% on every leg"],
                    ["Berg stress test", "under 1%"]]
    assert with_berg == "under 1% (D30B)"


@node
def test_advisories_are_one_line_and_keep_the_shokalskiy_comparison():
    parts = [STUBS, _function("renderAdvisories")]
    got = run(parts, """
      const host = { innerHTML: '' };
      global.document = { getElementById: (id) => (id === 'advList' ? host : null) };
      renderAdvisories([
        { code: 'ROUTE_BESETMENT_RISK', severity: 'warning',
          title: 'Besetment risk on the BALANCED route',
          message: 'The corridor passes through water where the pack is closing. This is the '
            + 'pattern that preceded the 2013 Akademik Shokalskiy besetment in Commonwealth '
            + 'Bay: move to open water on the upwind side while a route remains. A route may '
            + 'be drawn through this.' },
        { code: 'ICE_LIGHT', severity: 'info', title: 'Light ice', message: 'Open water.' },
      ]);
      console.log(JSON.stringify(host.innerHTML));""")
    beset, light = got.split("</details>")[:2]
    summary = re.search(r"<summary>(.*?)</summary>", beset, re.S).group(1)
    assert "2013 Akademik Shokalskiy besetment" in summary
    body = beset.split("</summary>", 1)[1]
    assert "Shokalskiy" not in body and "The corridor passes" in body
    assert "<details" in light and "Open water." not in re.search(
        r"<summary>(.*?)</summary>", light, re.S).group(1)


# -------------------------------------------------------------- the speed
def test_the_voyage_engine_runs_ahead_of_the_animation():
    pump = _function("pumpVoyage")
    assert "VOYAGE_CHUNK_H / 2" not in pump
    assert "if (!voyageHalted()) pumpVoyage();" in pump


def test_a_field_already_on_its_way_is_not_asked_for_again():
    load = _function("loadField")
    assert "fieldFlights.has(key)" in load and "fieldFlights.set(key, flight)" in load


def test_a_corridors_conflicts_are_asked_for_once():
    load = _function("loadConflicts")
    assert "conflictCache.get(key)" in load and "conflictCache.set(key, res)" in load
    assert "conflictCache.clear();" in _function("invalidate")
