"""The console's route options before and after a diversion.

The functions under test are lifted verbatim out of console.js and run in
Node, so what is checked is the code the navigator's browser runs, not a
re-implementation of it. Skipped when Node is not installed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

CONSOLE = Path(__file__).resolve().parents[1] / "frontend" / "assets" / "js" / "console.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node is not installed")

FUNCTIONS = ["routeLabel", "reroutedWhen", "installReroutedSafest", "fmtDur",
             "routeClock", "interp", "unwrapLons", "wrapLon", "vesselAt",
             "sailedSegments"]
CONSTS = ["PROFILE_LABEL", "SAFEST_REROUTED"]


def _extract(src: str, name: str) -> str:
    """One top-level function declaration, braces matched."""
    m = re.search(rf"^function {name}\(", src, re.M)
    assert m, f"console.js has no function {name}"
    i = src.index("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[m.start():j + 1]
    raise AssertionError(f"unbalanced braces in {name}")


def _const(src: str, name: str) -> str:
    m = re.search(rf"^const {name} = .*?;\s*$", src, re.M | re.S)
    assert m, f"console.js has no const {name}"
    return m.group(0)


def run(script: str):
    src = CONSOLE.read_text(encoding="utf-8")
    code = "\n".join([_const(src, c) for c in CONSTS]
                     + [_extract(src, f) for f in FUNCTIONS]
                     + ["let S = {};", script])
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


PLANNED = """
const planned = () => [
  { profile: 'SAFETY_FIRST', distance_km: 100 },
  { profile: 'BALANCED', distance_km: 90 },
  { profile: 'SPEED_FIRST', distance_km: 80 },
];
"""


def test_before_any_diversion_the_labels_are_unchanged():
    got = run(PLANNED + """
      S.options = planned();
      console.log(JSON.stringify(S.options.map(routeLabel)));""")
    assert got == ["Safest", "Balanced", "Fastest"]


def test_a_diversion_replaces_the_safest_option_in_place():
    got = run(PLANNED + """
      S.options = planned(); S.selected = S.options[1];
      const r = { profile: 'SAFETY_FIRST', rerouted: true, reroutedAt: 50.5, distance_km: 120 };
      installReroutedSafest(r);
      console.log(JSON.stringify({ labels: S.options.map(routeLabel), n: S.options.length,
        selected: S.selected === r, first: S.options[0] === r, when: reroutedWhen(r),
        others: S.options.slice(1).map((o) => o.distance_km) }));""")
    assert got["labels"] == ["Safest (Rerouted)", "Balanced", "Fastest"]
    assert got["n"] == 3 and got["selected"] and got["first"]
    assert got["when"] == "2 d 3 h into the passage"
    assert got["others"] == [90, 80]            # the other corridors are untouched


def test_a_second_diversion_updates_the_same_option():
    got = run(PLANNED + """
      S.options = planned();
      installReroutedSafest({ profile: 'SAFETY_FIRST', rerouted: true, reroutedAt: 10, version: 2 });
      installReroutedSafest({ profile: 'SAFETY_FIRST', rerouted: true, reroutedAt: 40, version: 3 });
      console.log(JSON.stringify({ labels: S.options.map(routeLabel),
        versions: S.options.map((o) => o.version || null),
        safest: S.options.filter((o) => routeLabel(o).startsWith('Safe')).length }));""")
    assert got["labels"] == ["Safest (Rerouted)", "Balanced", "Fastest"]
    assert got["versions"] == [3, None, None]
    assert got["safest"] == 1


def test_a_diversion_before_departure_says_so():
    got = run("console.log(JSON.stringify(reroutedWhen({ reroutedAt: 0 })));")
    assert got == "before departure"


def test_the_sailed_part_is_cut_exactly_at_the_hull():
    got = run("""
      const segs = [
        { from_lat: -60, from_lon: 10, to_lat: -61, to_lon: 10, hours: 10, distance_km: 111, fuel_tonnes: 3 },
        { from_lat: -61, from_lon: 10, to_lat: -62, to_lon: 10, hours: 10, distance_km: 111, fuel_tonnes: 3 },
        { from_lat: -62, from_lon: 10, to_lat: -63, to_lon: 10, hours: 10, distance_km: 111, fuel_tonnes: 3 },
      ];
      S.selected = { segments: segs }; S._clock = routeClock();
      const cut = sailedSegments(15);
      console.log(JSON.stringify({ n: cut.length, hours: cut.reduce((a, s) => a + s.hours, 0),
        km: cut.reduce((a, s) => a + s.distance_km, 0), end: [cut[1].to_lat, cut[1].to_lon],
        whole: sailedSegments(30).length, none: sailedSegments(0).length }));""")
    assert got["n"] == 2
    assert got["hours"] == pytest.approx(15)
    assert got["km"] == pytest.approx(166.5)
    assert got["end"] == pytest.approx([-61.5, 10])
    assert got["whole"] == 3 and got["none"] == 0


def test_no_leftover_route_categories():
    """Nothing in the console still creates a separate diverted-route card."""
    src = CONSOLE.read_text(encoding="utf-8")
    for gone in ("'REROUTE'", "'AVOIDANCE'", "Berg avoidance", "Rerouted (v",
                 "Take the widest berth"):
        assert gone not in src, gone
