"""The landing page a judge reads, and the snapshot behind it.

The page is checked for the sections the problem statement is read against,
and the snapshot for staying in step with the code: the fleet, the stations
and the fuel study are the code's and the study's own, not a stale copy.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
HTML = (FRONTEND / "index.html").read_text(encoding="utf-8")
SNAPSHOT = json.loads((FRONTEND / "data" / "presentation.json").read_text(encoding="utf-8"))


def _section(section_id: str) -> str:
    m = re.search(rf'<section[^>]*id="{section_id}".*?</section>', HTML, re.S)
    assert m, f"no section #{section_id}"
    return m.group(0)


def test_the_page_answers_each_part_of_the_problem_statement():
    brief = _section("brief")
    for ask in ("Forecast sea-ice concentration", "Predict iceberg trajectories",
                "Safe, fuel-efficient routes", "Decision support, human in the loop"):
        assert ask in brief, ask
    # Each ask leads to the section that proves it.
    for target in ('href="#forecast"', 'href="#trajectory"', 'href="#fuel"',
                   'href="#navigator"'):
        assert target in brief, target


STORY = ["brief", "forecast", "trajectory", "fuel", "validation", "theatre",
         "navigator", "case", "landscape", "business", "data"]


def test_the_story_runs_in_order():
    """Prediction, then efficiency, validation, the human decision, the case,
    commercialisation, and the datasets last."""
    found = re.findall(r'<section[^>]*id="([a-z]+)"', HTML)
    assert found == STORY + ["finale"]
    numbers = re.findall(r'<div class="eyebrow"><span class="n">(\d+)</span>', HTML)
    assert numbers == [f"{i:02d}" for i in range(1, 11)]
    theatre = _section("theatre")
    for step in ("The theatre", "The ice belt is not a coastline",
                 "Icebergs are not static hazards", "Grounded ice is the quiet killer",
                 "A route is a decision, not a line", "And sometimes the answer is no"):
        assert step in theatre, step


def test_removed_sections_are_gone():
    for sid in ("uncertainty", "decision", "users", "problem", "record", "video"):
        assert f'<section class="section section--edge" id="{sid}"' not in HTML, sid
        assert f'id="{sid}"' not in HTML, sid
    for text in ("Quantified uncertainty", "How it works</div>",
                 "<h2>From information to decision.</h2>",
                 "Full held-out comparison", 'id="metricsTable"', 'id="transform"'):
        assert text not in HTML, text


def test_trimmed_copy_stays_out():
    """The hero offers only the console; the small print, the metric rows,
    the case tags and the two callout headings were taken out on request."""
    cta = re.search(r'<div class="hero__cta">(.*?)</div>', HTML, re.S).group(1)
    assert cta.count("<a ") == 1 and 'href="console.html"' in cta
    for text in ('class="attrib"', "hero__cta-note", "Modelled fuel from vessel curves",
                 "metric-k", "Fact: what happened", "Counterfactual: carefully labelled",
                 "What POLARIS is, and is not", "Being fair about this"):
        assert text not in HTML, text


def test_the_held_out_setup_is_stated_where_the_metrics_are():
    validation = _section("validation")
    assert ("full 332 × 316 grid, 1 Jul to 31 Dec 2023" in validation
            and "bergs that moved more than 5 km in the forecast horizon" in validation)
    assert "July to December 2023, which neither saw in training" in validation
    assert 'id="extentChart"' in validation


def test_fuel_follows_the_two_forecasts_and_keeps_its_evidence():
    fuel = _section("fuel")
    for piece in ('id="fuelChart"', 'id="fuelModerate"', 'id="fuelSafe"',
                  'id="fuelConv"', "Where it does not save fuel"):
        assert piece in fuel, piece
    assert STORY.index("fuel") == STORY.index("trajectory") + 1


def test_the_navigator_keeps_the_decision():
    nav = _section("navigator")
    assert "The navigator decides" in nav
    assert "Nothing changes course without" in nav
    assert 'id="videoFrame"' in nav
    for theme in ("light", "dark"):
        assert (FRONTEND / "assets" / "img" / f"console-alert-{theme}.jpg").exists()


def test_datasets_come_last_and_nowhere_earlier():
    data = _section("data")
    for dataset in ("NSIDC-0051", "ORAS5", "ERA5", "BYU/NIC", "MEOP-CTD"):
        assert dataset in data, dataset
    before = HTML[:HTML.index('id="data"')]
    assert 'class="sources"' not in before and 'class="brief__data"' not in before


def test_nav_links_land_on_sections():
    nav = re.search(r'<div class="nav__links">(.*?)</div>', HTML, re.S).group(1)
    for target in re.findall(r'href="#([a-z]+)"', nav):
        assert target in STORY, target


def test_the_script_looks_up_only_elements_that_exist():
    js = (FRONTEND / "assets" / "js" / "main.js").read_text(encoding="utf-8")
    wanted = (set(re.findall(r"getElementById\('([^']+)'\)", js))
              | set(re.findall(r"set(?:Text|HTML)\('([^']+)'", js)))
    ids = set(re.findall(r'\bid="([^"]+)"', HTML))
    assert wanted <= ids, sorted(wanted - ids)


def test_the_hard_to_copy_section_is_gone():
    assert 'id="moat"' not in HTML
    assert "Making them agree is the hard part" not in HTML


def test_the_feature_set_does_not_claim_detection():
    """POLARIS reads tracked positions; it does not detect bergs itself."""
    table = _section("landscape")
    row = re.search(r'<td class="cap">Iceberg positions</td>(.*?)</tr>', table, re.S)
    assert row, "the iceberg positions row"
    assert '<td class="us"><span class="mk mk--part">' in row.group(1)
    assert "Iceberg detection" not in table


def test_every_element_id_is_unique():
    ids = re.findall(r'\bid="([^"]+)"', HTML)
    assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})


def test_the_snapshot_routes_use_the_current_fleet():
    from polaris.routing.vessels import DEMO_VESSELS

    fleet = {v["ship_id"]: v["name"] for v in DEMO_VESSELS}
    for key, voyage in SNAPSHOT["routes"].items():
        names = {sid: v["name"] for sid, v in voyage["vessels"].items()}
        assert names == fleet, key


def test_the_snapshot_names_the_gazetteer_stations():
    from polaris.data.gazetteer import STATIONS

    assert [s["name"] for s in SNAPSHOT["stations"]] == [p.name for p in STATIONS]


def test_the_refusal_step_is_true_of_its_data():
    """The step says a 1A hull cannot reach Prydz Bay in September pack."""
    winter = SNAPSHOT["routes"]["prydz_winter"]
    assert winter["date"].startswith("2023-09")
    one_a = [v for v in winter["vessels"].values() if v["ice_class"] == "1A"]
    assert one_a and not any(v["routable"] for v in one_a)


def test_the_fuel_figures_are_the_studys_own():
    fuel = SNAPSHOT["fuel_study"]
    with (ROOT / "exports" / "fuel_study_by_severity.csv").open(encoding="utf-8") as fh:
        rows = {r["severity"]: r for r in csv.DictReader(fh)}
    for band in fuel["by_severity"]:
        src = rows[band["severity"]]
        assert band["saved_pct_median"] == float(src["saved_pct_median"])
        assert band["n_legs"] == float(src["n_legs"])
    with (ROOT / "exports" / "fuel_study_legs.csv").open(encoding="utf-8") as fh:
        legs = list(csv.DictReader(fh))
    assert fuel["n_cases"] == len(legs)
    assert fuel["polaris_over_class_limit"] == 0


def test_the_snapshot_url_is_versioned():
    """A long-cached, unversioned snapshot served old fleet names to a browser
    that had opened the site before; the URL carries the asset stamp now."""
    lib = (FRONTEND / "assets" / "js" / "lib.js").read_text(encoding="utf-8")
    stamp = re.search(r"data/presentation\.json\?v=([0-9a-f]{8})", lib)
    assert stamp
    assert f"?v={stamp.group(1)}" in HTML
