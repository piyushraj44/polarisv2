"""The calibrated chance of ice above the hull's limit.

The fit's machinery is tested on hand-built tallies with answers worked out
by hand; the fitted artifact is tested for what it claims about itself; and
the two reference passages are tested through the API.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from polaris.ml.seaice import exceedance as ex
from polaris.routing import ice_risk as ir


# ------------------------------------------------------------- the fit --
def test_isotonic_pools_violators_and_fills_empty_bins_monotonically():
    rate = np.array([0.1, 0.3, 0.2, 0.0, 0.6])
    weight = np.array([10.0, 10.0, 10.0, 0.0, 5.0])
    out = ex.isotonic(rate, weight)
    assert out.tolist() == pytest.approx([0.1, 0.25, 0.25, 0.25, 0.6])
    assert np.all(np.diff(out) >= 0)


def test_the_bins_and_classes_are_what_the_runtime_uses():
    assert ex.f_bin([0.0, 0.019, 0.02, 0.63, 1.0]).tolist() == [0, 0, 1, 31, 49]
    assert ex.class_of("forecast", 11, shape=(3,)).tolist() == [0, 0, 0]
    assert ex.class_of("month", 11, shape=(2,)).tolist() == [10, 10]
    got = ex.class_of("month_spread", 2, np.array([0.001, 0.01, 0.1]), (0.005, 0.02))
    assert got.tolist() == [3, 4, 5]


def test_the_brier_scores_are_the_hand_computed_ones():
    t = ex.Tally(1, 1)
    li = ex.LIMITS.index(0.65)
    # 10 cells in the 0.60-0.62 bin, 4 of them above 0.65; nothing else.
    fb = np.full(10, 30)
    above = [np.zeros(10, bool) for _ in ex.LIMITS]
    above[li][:4] = True
    t.add(0, np.zeros(10, dtype=np.int64), fb, above)
    table = ex.fit_table(t)
    assert table[li, 0, 0, 30] == pytest.approx(0.4)
    s = ex.score_table(table, t)
    # 4 x (1 - 0.4)^2 + 6 x 0.4^2 = 2.4 at this limit; every other limit is 0.
    assert s["brier_sum"] == pytest.approx(2.4)
    ref = ex.Reference(1)
    ref.add(0, fb, np.full(10, 0.61, np.float32), np.full((3, 10), 0.61, np.float32), above)
    b_det, b_vote, n = ex._reference_brier(ref, li, 0)
    assert (b_det, b_vote, n) == (4.0, 4.0, 10)      # yes/no says "below" ten times


# ------------------------------------------------------- the artifact --
@pytest.fixture(scope="module")
def calib():
    from polaris.ml import registry
    resolved = registry.resolve("seaice_convlstm")
    if resolved is None:
        pytest.skip("No sea-ice model on disk.")
    c = ir.load(resolved[1].version)
    if c is None:
        pytest.skip("No exceedance table for this model.")
    return c


def test_the_table_says_how_it_was_fitted_and_scored(calib):
    assert calib["chosen"] in ex.CANDIDATES
    assert calib["fit"]["includes_training_years"] is True
    assert calib["test"]["period"] == ["2023-07-01", "2023-12-31"]
    assert calib["fit"]["period"][1] <= "2023-06-30"            # nothing from the test half
    crit = calib["test"]["criteria"]
    assert crit["calibrated"] == (crit["skill_vs_yes_no_positive_everywhere"]
                                  and crit["worst_reliability_gap"] <= ex.MAX_RELIABILITY_GAP)
    # The first fit, on validation alone, failed the melt season: kept, not hidden.
    first = calib["first_fit"]
    assert first["test_criteria"]["calibrated"] is False
    assert first["test_worst_gap_by_month"]["2023-12"]["0.65"] > ex.MAX_RELIABILITY_GAP
    # The check that forecasts on training days do not flatter the table.
    assert calib["fit"]["in_sample_check"]["scored_on"] == ["2023-01", "2023-06"]


def test_the_chance_rises_with_the_forecast_and_needs_a_forecast_lead(calib):
    ps = [float(ir.chance(calib, 0.65, 4, np.float32(f), date(2023, 11, 15)))
          for f in (0.30, 0.50, 0.62, 0.70, 0.90)]
    assert ps == sorted(ps) and 0.0 <= ps[0] < ps[-1] <= 1.0
    assert ir.chance(calib, 0.65, 0, 0.62, date(2023, 11, 15)) is None
    assert ir.chance(calib, 0.66, 4, 0.62, date(2023, 11, 15)) is None


def test_a_route_reports_its_worst_leg_and_expected_km(calib):
    readings = [
        {"at_hours": 5.0, "lead_day": 0, "lat": -60.0, "lon": 140.0, "distance_km": 50.0, "sic": 0.1},
        {"at_hours": 80.0, "lead_day": 3, "lat": -65.0, "lon": 141.0, "distance_km": 30.0, "sic": 0.62},
        {"at_hours": 200.0, "lead_day": None, "lat": -66.0, "lon": 141.0, "distance_km": 20.0, "sic": None},
    ]
    r = ir.route_risk(readings, 0.65, calib, date(2023, 11, 15))
    p = float(ir.chance(calib, 0.65, 3, np.float32(0.62), date(2023, 11, 15)))
    assert r["worst"]["p"] == pytest.approx(round(p, 3)) and r["worst"]["how"] == "forecast"
    assert r["expected_km_above"] == pytest.approx(round(30.0 * p, 1))
    assert r["unassessed_km"] == 20.0 and r["assessed_km"] == 80.0
    none = ir.route_risk(readings, 0.65, None, date(2023, 11, 15))
    assert none["available"] is False


def test_the_advisory_thresholds():
    from polaris.db.models import IceClass
    from polaris.services.advisory import ice_risk_advisory
    from tests._voyage_fixtures import vessel

    v = vessel(IceClass.IA_SUPER)
    base = {"available": True, "calibrated": True, "expected_km_above": 57.3,
            "worst": {"p": 0.518, "at_hours": 98.8, "lead_day": 4, "lat": -64.93,
                      "lon": 141.62, "sic": 0.624, "how": "forecast"}}
    item = ice_risk_advisory("BALANCED", base, v)
    assert item.code == "ICE_ABOVE_LIMIT_LIKELY" and item.severity.value == "warning"
    assert "52% of the time" in item.message and "62%" in item.message
    assert "57 km" in item.message and "—" not in item.message
    mid = {**base, "worst": {**base["worst"], "p": 0.3}}
    assert ice_risk_advisory("BALANCED", mid, v).code == "ICE_ABOVE_LIMIT_POSSIBLE"
    low = {**base, "worst": {**base["worst"], "p": 0.1}}
    assert ice_risk_advisory("BALANCED", low, v) is None


# ----------------------------------------------------- through the API --
def test_hobart_to_dumont_durville_is_legal_and_likely_above_the_limit(client):
    places = {p["place_id"]: p for p in client.get("/api/v1/places").json()["places"]}
    at = lambda pid: {"lon": places[pid]["approach"]["lon"], "lat": places[pid]["approach"]["lat"]}
    body = client.post("/api/v1/routes/optimize", json={
        "origin": at("PORT-HBA"), "destination": at("STN-DDU"),
        "ship_id": "POLARIS-DEMO-4", "departure_date": "2023-11-15", "lead_day": 1,
        "include_icebergs": False}).json()
    assert body["options"], body
    for o in body["options"]:
        r = o["ice_risk"]
        assert r["available"] and r["calibrated"]
        assert r["worst"]["sic"] <= 0.65 + 1e-6            # the forecast says legal
        assert r["worst"]["p"] >= ir.ADVISE_WARNING        # the calibration says likely not
        assert r["expected_km_above"] > 0
    codes = {a["code"] for a in body["advisories"]}
    assert "ICE_ABOVE_LIMIT_LIKELY" in codes
