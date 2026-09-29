"""The judge-facing curation: places, fleet, removed pages, alert dismissal.

Each test pins one decision so it cannot quietly regress: about twenty places
with Maitri among them, a four-hull fleet that steps down the ice-class
ladder, no trace of the standalone Shokalskiy page, and an alert Dismiss that
hides an alert without ever deciding anything.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
CONSOLE_JS = (FRONTEND / "assets" / "js" / "console.js").read_text(encoding="utf-8")

PORTS = {"Cape Town", "Hobart", "Lyttelton", "Ushuaia", "Punta Arenas", "Port Louis"}
REQUIRED_STATIONS = {"Maitri", "Bharati", "Neumayer III", "Rothera", "McMurdo",
                     "Casey", "Davis", "Mawson", "Dumont d'Urville", "Zhongshan"}
REMOVED = {"Marion Island", "Macquarie Island", "Port-aux-Francais, Kerguelen",
           "Progress", "Novolazarevskaya", "Bellingshausen", "SANAE IV", "Troll",
           "Halley VI", "Syowa", "Palmer", "Scott Base", "King Sejong", "Vernadsky",
           "Comandante Ferraz", "Arctowski"}


# ------------------------------------------------------------------ places ---
def test_the_gazetteer_is_curated_to_about_twenty_places(client):
    places = client.get("/api/v1/places").json()["places"]
    names = {p["name"] for p in places}
    assert 18 <= len(places) <= 22
    assert {p["kind"] for p in places} == {"port", "station"}   # no sub-Antarctic
    assert PORTS == {p["name"] for p in places if p["kind"] == "port"}
    assert REQUIRED_STATIONS <= names


def test_removed_places_appear_nowhere(client):
    everything = client.get("/api/v1/places").json()["places"]
    routable = client.get("/api/v1/places?routable_only=true").json()["places"]
    for listing in (everything, routable):
        assert not REMOVED & {p["name"] for p in listing}


def test_every_curated_place_can_be_planned_to(client):
    """A place in the selector that the router cannot be given is a dead end."""
    everything = client.get("/api/v1/places").json()["places"]
    routable = client.get("/api/v1/places?routable_only=true").json()["places"]
    assert len(everything) == len(routable)


def test_maitri_is_visible_as_indias_station(client):
    routable = client.get("/api/v1/places?routable_only=true").json()["places"]
    maitri = [p for p in routable if p["name"] == "Maitri"]
    assert len(maitri) == 1 and maitri[0]["country"] == "India"
    assert maitri[0]["approach"]["entry_kind"] == "inland_resupply"


def test_the_console_never_calls_an_inland_approach_a_berth():
    """The console's place note has its own wording for inland stations."""
    assert "inland_resupply" in CONSOLE_JS
    assert "no ship sails to the station" in CONSOLE_JS


# ------------------------------------------------------------------- fleet ---
def test_the_fleet_steps_down_the_ice_class_ladder(client):
    ships = client.get("/api/v1/ships?demo_only=true").json()
    classes = sorted((s["max_sic"], s["ice_class"]) for s in ships)
    assert [c for _, c in classes] == ["1A", "1A_SUPER", "PC5", "PC3"]
    names = {s["name"] for s in ships}
    assert not any("Shokalskiy" in n or "replay" in n.lower() for n in names)


def test_retired_demo_vessels_are_removed_from_an_old_database():
    from polaris.routing.vessels import DEMO_VESSELS

    ids = {v["ship_id"] for v in DEMO_VESSELS}
    assert "POLARIS-REPLAY-SHOKALSKIY" not in ids
    assert ids == {"POLARIS-DEMO-1", "POLARIS-DEMO-2", "POLARIS-DEMO-3", "POLARIS-DEMO-4"}


# ------------------------------------------------- removed case-study page ---
def test_the_standalone_case_study_page_is_gone():
    for rel in ("shokalskiy.html", "assets/js/shokalskiy.js", "assets/css/shokalskiy.css"):
        assert not (FRONTEND / rel).exists(), rel


@pytest.mark.parametrize("path", sorted(
    list(FRONTEND.glob("*.html")) + list((FRONTEND / "assets" / "js").glob("*.js"))
    + list((FRONTEND / "assets" / "css").glob("*.css"))), ids=lambda p: p.name)
def test_nothing_links_to_the_removed_page(path):
    assert "shokalskiy.html" not in path.read_text(encoding="utf-8").lower()


def test_the_console_has_no_case_study_navigation():
    html = (FRONTEND / "console.html").read_text(encoding="utf-8")
    assert ">Case study<" not in html


def test_the_replay_api_is_no_longer_served(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert not any(p.startswith("/api/v1/replay") for p in paths)


def test_the_landing_page_keeps_the_incident_as_a_case_study_section():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert 'id="case"' in html
    assert "On 24 December 2013, the" in html and "Commonwealth Bay" in html
    # A factual account, not a claim of prevention.
    assert "not a claim that any tool would have prevented it" in html


def test_the_console_legend_drops_the_two_long_notes():
    assert "Size follows the berg" not in CONSOLE_JS
    assert "Flagged bergs carry their name" not in CONSOLE_JS


# ---------------------------------------------------------- alert dismissal ---
def _function(name: str) -> str:
    """The source of one top-level function in console.js."""
    m = re.search(rf"^function {name}\(.*?^}}", CONSOLE_JS, re.S | re.M)
    assert m, f"{name} not found"
    return m.group(0)


def test_every_live_alert_has_an_accessible_dismiss_control():
    assert 'aria-label="Dismiss alert"' in CONSOLE_JS
    for renderer in ("renderGate", "renderVoyageGate"):
        body = _function(renderer)
        assert "DISMISS_BTN" in body and "wireDismiss()" in body
        assert "gateDismissed(key)" in body


def test_dismissing_never_changes_the_route_or_decides():
    body = _function("wireDismiss")
    for forbidden in ("voyageDecide", "divert", "acceptWarning", "adoptVoyageRoute",
                      "S.selected =", "S.options ="):
        assert forbidden not in body, forbidden
    assert "S.dismissedAlerts.add(S._gateKey)" in body


def test_a_held_passage_brings_a_dismissed_alert_back_on_play():
    """The clock stays held; the product never decides for the navigator."""
    body = _function("startPlay")
    assert "undismissCurrentGate();" in body
    assert body.index("undismissCurrentGate();") < body.index("renderGate();")


def test_dismissals_do_not_outlive_the_route():
    body = _function("invalidate")
    assert "S.dismissedAlerts = new Set()" in body
