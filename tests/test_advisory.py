"""Advisory generation: determinism, evidence, and the besetment detector."""

from __future__ import annotations

import numpy as np
import pytest

from polaris.db.models import IceClass, Severity
from polaris.grid import get_grid
from polaris.routing.alternatives import plan_routes
from polaris.routing.vessels import VesselProfile
from polaris.services.advisory import (
    BESET_CONCENTRATION, ESCAPE_SIC, advisories_for_route, compare_advisory,
    entrapment_warning,
)
from polaris.services.llm import _ungrounded_numbers, rule_based_briefing


def field(value: float) -> np.ndarray:
    ny, nx = get_grid().shape
    return np.full((ny, nx), value, dtype=np.float32)


def vessel(ice_class=IceClass.PC5) -> VesselProfile:
    return VesselProfile(ship_id="T", name="Test", ice_class=ice_class,
                         service_speed_kn=12.0, base_fuel_tph=1.1, draft_m=7.0)


# ------------------------------------------------------------- entrapment ---
LAT, LON = -66.87, 144.33      # the Shokalskiy besetment position


def test_open_water_raises_no_warning():
    assert entrapment_warning(field(0.0), field(0.0), LAT, LON) is None
    assert entrapment_warning(field(0.05), field(0.10), LAT, LON) is None


def test_confining_pack_with_no_corridor_warns():
    """The primary trigger: high concentration and nowhere to go.

    This is a STATE test, not a change test. The earlier change-only detector
    missed the real 2013 event entirely because a large-area mean barely moves
    while a ship's own neighbourhood closes.
    """
    warning = entrapment_warning(field(0.70), field(0.70), LAT, LON)
    assert warning is not None
    assert warning.code == "ENTRAPMENT_RISK"
    assert warning.evidence["trigger"] == "confining"
    assert warning.evidence["open_fraction"] == pytest.approx(0.0)


def test_steady_moderate_ice_with_an_escape_route_does_not_warn():
    """Concentration alone is not enough; there must be no way out."""
    ny, nx = get_grid().shape
    grid = get_grid()
    row, col = (int(v) for v in grid.lonlat_to_rowcol(LON, LAT))
    # Confining mean, but half the neighbourhood is open water.
    f = np.full((ny, nx), 0.9, dtype=np.float32)
    f[row - 2:row + 3, col:col + 3] = 0.0
    assert entrapment_warning(f.copy(), f, LAT, LON) is None


def test_rapid_closure_warns_even_below_the_state_threshold():
    """Secondary trigger: a sharp rise still matters."""
    warning = entrapment_warning(field(0.20), field(0.42), LAT, LON)
    assert warning is not None
    assert warning.evidence["change"] == pytest.approx(0.22, abs=0.01)


def test_severity_escalates_when_the_vessel_cell_is_choked():
    mild = entrapment_warning(field(0.50), field(0.50), LAT, LON)
    severe = entrapment_warning(field(0.50), field(0.95), LAT, LON)
    assert mild is not None and severe is not None
    assert severe.severity == Severity.CRITICAL


def test_evidence_is_complete_and_traceable():
    warning = entrapment_warning(field(0.40), field(0.80), LAT, LON)
    assert warning is not None
    for key in ("sic_at_position", "local_mean_now", "local_mean_forecast",
                "change", "open_fraction", "radius_km", "trigger"):
        assert key in warning.evidence
    assert warning.evidence["escape_threshold"] == ESCAPE_SIC


def test_entrapment_is_deterministic():
    a = entrapment_warning(field(0.40), field(0.80), LAT, LON)
    b = entrapment_warning(field(0.40), field(0.80), LAT, LON)
    assert a is not None and b is not None
    assert a.advisory_id == b.advisory_id
    assert a.message == b.message


# ----------------------------------------------------------- route advisories ---
def _one_route(sic_value: float, ice_class=IceClass.PC5):
    ny, nx = get_grid().shape
    sic = np.full((ny, nx), sic_value, dtype=np.float32)
    land = np.zeros((ny, nx), dtype=bool)
    valid = np.ones((ny, nx), dtype=bool)
    return plan_routes(sic, land, valid, vessel(ice_class),
                       (76.0, -60.0), (76.0, -64.0), profiles=["BALANCED"])[0]


def test_light_ice_produces_an_info_advisory():
    from datetime import date

    option = _one_route(0.05)
    items = advisories_for_route(option, vessel(), date(2023, 12, 20), 1, "observed")
    codes = {i.code for i in items}
    assert "ICE_LIGHT" in codes
    assert all(i.severity == Severity.INFO for i in items if i.code == "ICE_LIGHT")


def test_heavy_ice_produces_a_warning_with_numbers():
    from datetime import date

    option = _one_route(0.78)
    items = advisories_for_route(option, vessel(), date(2023, 9, 15), 1, "observed")
    heavy = [i for i in items if i.code == "ICE_HEAVY"]
    assert heavy, "no heavy-ice advisory raised at 78% concentration"
    assert heavy[0].severity in (Severity.WARNING, Severity.CRITICAL)
    assert heavy[0].evidence["max_sic"] == pytest.approx(0.78, abs=0.01)


def test_synthetic_data_always_produces_a_warning():
    """A user must never mistake generated data for an observation."""
    from datetime import date

    option = _one_route(0.05)
    items = advisories_for_route(option, vessel(), date(2023, 12, 20), 1, "synthetic")
    synthetic = [i for i in items if i.code == "DATA_SYNTHETIC"]
    assert synthetic and synthetic[0].severity == Severity.WARNING


def test_advisories_are_sorted_worst_first():
    from datetime import date

    option = _one_route(0.80)
    items = advisories_for_route(option, vessel(), date(2023, 9, 15), 6, "synthetic")
    order = {Severity.CRITICAL: 0, Severity.WARNING: 1,
             Severity.CAUTION: 2, Severity.INFO: 3}
    ranks = [order[i.severity] for i in items]
    assert ranks == sorted(ranks)


def test_advisory_ids_are_stable_across_runs():
    from datetime import date

    option = _one_route(0.30)
    first = advisories_for_route(option, vessel(), date(2023, 12, 20), 1, "observed")
    second = advisories_for_route(option, vessel(), date(2023, 12, 20), 1, "observed")
    assert [i.advisory_id for i in first] == [i.advisory_id for i in second]


def test_tradeoff_direction_words_are_correct():
    """Regression guard: the safer route steams MORE, and the text must say so.

    An earlier version computed the deltas from the fastest route's point of
    view and then took absolute values, so a safety route that was 277 km
    longer was described as "277 km less steaming".
    """
    from datetime import date

    from polaris.services.advisory import _signed

    assert _signed(277.2, "km") == "277 km more"
    assert _signed(-277.2, "km") == "277 km less"
    assert _signed(0.0, "km") == "no change in km"


def test_near_tie_is_reported_as_no_meaningful_gain():
    """A 0.5-point risk difference is not a trade-off worth recommending."""
    import copy

    option = _one_route(0.30)
    other = copy.deepcopy(option)
    other.profile = "SPEED_FIRST"
    other.score.risk_score = option.score.risk_score + 0.4
    other.score.duration_hours = option.score.duration_hours - 5.0
    item = compare_advisory([option, other])
    assert item is not None
    assert item.code == "ROUTE_TRADEOFF"
    assert "no meaningful safety gain" in item.message


def test_compare_advisory_reports_no_tradeoff_when_routes_converge():
    option = _one_route(0.05)
    item = compare_advisory([option, option])
    assert item is not None
    assert item.code == "ROUTE_DOMINANT"


# -------------------------------------------------------------------- llm ---
def test_rule_briefing_concatenates_messages():
    advisories = [{"message": "First."}, {"message": "Second."}]
    assert rule_based_briefing(advisories) == "First. Second."


def test_ungrounded_number_detection_catches_hallucinations():
    """The guard that stops the LLM inventing a figure."""
    advisories = [{"message": "Peak concentration of 76%.",
                   "evidence": {"max_sic": 0.76, "heavy_ice_km": 694.0}}]
    # 694 and 76 are grounded; 512 is not.
    assert _ungrounded_numbers("Ice reaches 76% over 694 km.", advisories) == []
    assert "512" in _ungrounded_numbers("Ice reaches 76% over 512 km.", advisories)


def test_thousands_separators_do_not_create_phantom_numbers():
    """Regression guard.

    A model writing "1,320 km" used to tokenise as 1 and 320, and the guard
    rejected an otherwise-correct briefing over a "320" nobody wrote. This
    false positive fired on the first live Groq response. Narrow no-break
    space (U+202F) is included because the gpt-oss models emit it.
    """
    advisories = [{"message": "1320 km, 80 hours, 273.8 t.",
                   "evidence": {"distance_km": 1320.1, "fuel_tonnes": 273.8}}]
    for text in ("Passage is 1,320 km.", "Passage is 1 320 km.",
                 "Passage is 1 320 km.", "Passage is 1320 km."):
        assert _ungrounded_numbers(text, advisories) == [], text
    # A genuinely invented figure is still caught.
    assert "999" in _ungrounded_numbers("Passage is 999 km.", advisories)


def test_small_numbers_are_not_flagged():
    """Ordinary prose contains small integers; flagging them is useless."""
    advisories = [{"message": "Peak concentration of 76%.", "evidence": {}}]
    assert _ungrounded_numbers("Within 3 hours of the ice edge.", advisories) == []


# ------------------------------------------- besetment along a planned route
def test_besetment_is_checked_along_a_route_not_only_at_a_point():
    """The Shokalskiy test, applied to a corridor.

    `entrapment_warning` could always answer "would a ship sitting here get
    beset?", and the replay and the point endpoint both asked it. Nothing
    asked it about a planned route, so a corridor could be drawn straight
    through a closing pocket while the console reported only high
    concentration - the very number that failed to detect the 2013 event.
    """
    import numpy as np

    from polaris.db.models import IceClass
    from polaris.grid import get_grid
    from polaris.routing import astar
    from polaris.routing.alternatives import RouteOption
    from polaris.routing.ice_cost import build_cost_grid
    from polaris.routing.scoring import score_route, waypoints_geojson
    from polaris.routing.vessels import VesselProfile
    from polaris.services.advisory import besetment_along_route

    grid = get_grid()
    ny, nx = grid.shape
    land = np.zeros((ny, nx), dtype=bool)
    valid = np.ones((ny, nx), dtype=bool)
    # PC3: rated to 0.95, so the band below is transitable and the route is
    # not merely refused. The question is whether it is WARNED about.
    vessel = VesselProfile(ship_id="T", name="T", ice_class=IceClass.PC3,
                           length_m=100.0, draft_m=7.0, service_speed_kn=12.0,
                           base_fuel_tph=1.1)
    start, goal = (150, 100), (150, 170)

    def route_through(sic):
        cost = build_cost_grid(sic, land, valid, vessel, "BALANCED")
        cells = astar.find_path(cost, start, goal).cells
        return RouteOption(
            profile="BALANCED", cells=cells,
            waypoints=waypoints_geojson(cells),
            score=score_route(cells, cost, vessel, has_icebergs=False),
            cost_grid=cost)

    # Open water: nothing to warn about.
    calm_field = np.zeros((ny, nx), dtype=np.float32)
    assert besetment_along_route(route_through(calm_field), calm_field,
                                 vessel) is None

    # A confining band across the whole domain, so the corridor cannot detour
    # around it: dense pack with no navigable water either side of the track.
    closing = np.zeros((ny, nx), dtype=np.float32)
    closing[138:164, :] = 0.75
    warned = route_through(closing)
    item = besetment_along_route(warned, closing, vessel)

    assert item is not None, "a corridor crossing a closed band must warn"
    assert item.code == "ROUTE_BESETMENT_RISK"
    assert item.severity in {Severity.WARNING, Severity.CRITICAL}
    assert "withdraw" in item.message
    assert item.lat is not None and item.lon is not None
    assert "open_fraction" in item.evidence
