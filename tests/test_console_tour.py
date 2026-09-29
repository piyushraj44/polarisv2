"""SIH Guide Tour Mode and the What-if panel, checked against the page they drive."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
TOUR = (FRONTEND / "assets" / "js" / "tour.js").read_text(encoding="utf-8")
CONSOLE_JS = (FRONTEND / "assets" / "js" / "console.js").read_text(encoding="utf-8")
HTML = (FRONTEND / "console.html").read_text(encoding="utf-8")
NODE = shutil.which("node")

STEPS = re.search(r"^const STEPS = \[(.*?)^\];", TOUR, re.S | re.M).group(1)


def test_the_tour_sails_rothera_to_port_louis():
    demo = re.search(r"const DEMO = \{(.*?)\};", TOUR).group(1)
    for token in ("'POLARIS-DEMO-1'", "'STN-ROT'", "'PORT-PLU'", "'2023-12-13'"):
        assert token in demo


def test_the_tour_day_is_kept_warm():
    from polaris.config import Settings

    assert "2023-12-13" in Settings().warm_forecast_dates.split(",")


def test_the_button_is_named_sih_guide_tour_mode():
    assert re.search(r'id="tourBtn"[^>]*>SIH Guide Tour Mode</button>', HTML, re.S)
    assert "assets/js/tour.js" in HTML


def test_it_has_five_steps_in_order():
    titles = re.findall(r"\{ title: '([^']+)'", STEPS)
    assert titles == ["Route setup", "Real-time iceberg diversion", "Radar mode",
                      "Route comparison", "Route assessment"]


def test_every_element_the_tour_points_at_or_presses_is_on_the_page():
    ids = set(re.findall(r"\$\('#([A-Za-z]+)'\)", TOUR)) | set(
        re.findall(r"target: '#([A-Za-z]+)", TOUR))
    assert {"planBtn", "gateDivert", "routeOpts", "vesselSel", "assessPane"} <= ids
    for i in ids:
        # gateDivert is drawn by console.js inside the alert, not in the HTML.
        where = CONSOLE_JS if i == "gateDivert" else HTML
        assert f'id="{i}"' in where, i
    for cls in re.findall(r"target: '\.([a-z_-]+)", TOUR):
        assert f'class="{cls}' in HTML or f' {cls}"' in HTML or f'"{cls}"' in HTML, cls


def test_the_tour_acts_by_itself_and_never_asks_the_presenter_to():
    # It plans, plays, takes the diversion and enters radar itself.
    assert "$('#planBtn').click()" in TOUR
    assert "$('#gateDivert')?.click()" in TOUR
    radar = re.search(r"async function radarToArrival\(.*?\n\}", TOUR, re.S).group(0)
    assert "api.radar()" in radar and "api.play()" in radar and "arrived" in radar
    # No caption tells the presenter to do anything.
    captions = " ".join(re.findall(r"'([^']*)'", STEPS))
    assert not re.search(r"\b(click|press|hit|tap|start)\b", captions, re.I)


def test_the_steps_move_on_by_themselves():
    assert "setTimeout(() => { if (live(token)) go(state.i + 1); }" in TOUR
    last = re.findall(r"\{ title: '[^']+'.*?(?=\{ title: |\Z)", STEPS, re.S)[-1]
    assert "final: true" in last


def test_the_step_one_panel_names_the_four_selections():
    step = re.search(r"async function setupAndPlan\(.*?\n\}", TOUR, re.S).group(0)
    for label in ("'Vessel'", "'From'", "'To'", "'Departure'"):
        assert label in step
    first = re.findall(r"\{ title: '[^']+'.*?(?=\{ title: |\Z)", STEPS, re.S)[0]
    text = "".join(re.findall(r"'([^']*)'", first.split("text:", 1)[1]))
    assert text.endswith("This is the route and vessel configuration being planned.")
    for word in ("vessel type", "departure point", "destination", "date"):
        assert word in text


def test_the_tour_drives_the_console_through_its_own_hooks():
    assert re.search(r"import \{ tour as api \} from './console\.js\?v=[0-9a-f]{8}'", TOUR)
    hooks = re.search(r"^export const tour = \{(.*?)^\};", CONSOLE_JS, re.S | re.M).group(1)
    for name in ("snapshot()", "async restore(snap)", "play()", "pause()", "radar()",
                 "chart()", "frame(lon, lat, km)", "state()"):
        assert name in hooks, name


def test_the_tour_puts_the_navigators_setup_back():
    start = re.search(r"export async function start\(\) \{.*?\n\}", TOUR, re.S).group(0)
    # The snapshot is taken only once the console has loaded the setup.
    assert start.index("await api.ready") < start.index("state.setup = api.snapshot()")
    end =re.search(r"export function end\(\) \{.*?\n\}", TOUR, re.S).group(0)
    assert "api.restore(setup)" in end


def test_the_what_if_panel_is_on_the_page_and_wired():
    for i in ("whatifPane", "wiVessel", "wiShift", "wiRun", "wiOut"):
        assert f'id="{i}"' in HTML, i
    assert "addEventListener('click', runWhatIf)" in CONSOLE_JS


def _function(name: str) -> str:
    m = re.search(rf"^function {name}\(", CONSOLE_JS, re.M)
    i = CONSOLE_JS.index("{", m.end())
    depth = 0
    for j in range(i, len(CONSOLE_JS)):
        depth += {"{": 1, "}": -1}.get(CONSOLE_JS[j], 0)
        if depth == 0:
            return CONSOLE_JS[m.start():j + 1]


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_what_if_dates_cross_month_and_year_ends():
    code = _function("shiftDate") + """
    console.log(JSON.stringify([shiftDate('2023-12-15', 3), shiftDate('2023-12-30', 3),
      shiftDate('2023-03-01', -1), shiftDate('2024-03-01', -1)]));"""
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=60)
    assert json.loads(out.stdout) == ["2023-12-18", "2024-01-02", "2023-02-28", "2024-02-29"]
