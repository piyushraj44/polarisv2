"""The berg circles the product draws are the calibrated ones.

The drift model's conformal correction was fitted and verified on held-out
tracks (moving bergs' 90% circles covered 85.4% raw, 88.2% corrected), but
the served radii did not use it. They do now, widen-only: a moving berg's r90
is multiplied by its verified factor where that is above 1, and a grounded
berg's circle, which already covered 99.1%, is never drawn smaller than the
filter's own.
"""

from __future__ import annotations

from datetime import date

import pytest

from polaris.routing import conflicts as cf


class _Calib:
    """A stand-in with the ConformalCalibration interface."""

    def factor(self, level, p_free=None, lead_day=1):
        assert level == 0.9
        mobile = p_free is None or p_free >= 0.5
        return {1: 1.5, 2: 1.2}.get(lead_day, 1.1) if mobile else 0.4


def rows():
    return [{"lead_day": 1, "r50_km": 5.0, "r90_km": 10.0},
            {"lead_day": 2, "r50_km": 8.0, "r90_km": 20.0},
            {"lead_day": 0, "r50_km": 1.0, "r90_km": 2.0}]


def test_a_moving_berg_is_widened_by_its_verified_factor():
    out = cf.radii_with_conformal(rows(), p_free=0.9, calib=_Calib())
    assert [r["r90_km"] for r in out] == pytest.approx([15.0, 24.0, 2.0])   # the fix stays
    assert [r["r90_raw_km"] for r in out] == [10.0, 20.0, 2.0]
    assert [r["r50_km"] for r in out] == [5.0, 8.0, 1.0]          # r50 is the filter's


def test_a_grounded_berg_is_never_drawn_smaller_than_the_filter_does():
    out = cf.radii_with_conformal(rows(), p_free=0.01, calib=_Calib())
    assert [r["r90_km"] for r in out] == [10.0, 20.0, 2.0]
    assert all(r["r90_factor"] == 1.0 for r in out)


def test_an_unknown_regime_is_treated_as_moving_and_no_calibration_changes_nothing():
    assert cf.radii_with_conformal(rows(), None, _Calib())[0]["r90_km"] == pytest.approx(15.0)
    plain = cf.radii_with_conformal(rows(), 0.9, None)
    assert [r["r90_km"] for r in plain] == [10.0, 20.0, 2.0]


def test_the_live_factors_only_widen_moving_bergs():
    """Every mobile 90% factor is at least 1, so widen-only is the full
    verified correction for moving bergs and the 88.2% figure applies."""
    from polaris.ml import registry
    from polaris.ml.drift.bayes import ConformalCalibration

    resolved = registry.resolve("drift_hybrid")
    if resolved is None:
        pytest.skip("No drift model on disk.")
    calib = ConformalCalibration.load(resolved[0])
    if calib is None:
        pytest.skip("This drift version has no conformal calibration.")
    mobile = [calib.factor(0.9, 0.9, lead_day=k) for k in range(1, 8)]
    assert all(f >= 1.0 for f in mobile), mobile
    grounded = [calib.factor(0.9, 0.0, lead_day=k) for k in range(1, 8)]
    assert all(f < 1.0 for f in grounded), grounded


def test_a_cache_written_under_another_radius_rule_is_not_reused():
    class Store:
        dates = [date(2021, 1, 1), date(2023, 12, 31)]

    class Service:
        store = Store()
        _drift_meta = None

        def _load_drift(self):
            return None

    sig = cf._memo_signature(Service())
    assert sig["radii"] == cf.RADII_RULE


def test_b09b_is_judged_grounded_on_the_demo_day(store_available):
    """B09B's circle on 15 Dec 2023 is the filter's own: the demo's 108 km
    safety zone is 51 km of berg, its 27 km r90 and the 30 km standoff."""
    if not store_available:
        pytest.skip("No processed store.")
    from polaris.services.inference import get_inference_service

    service = get_inference_service()
    p_free = cf.regime_p_free(service, "B09B", date(2023, 12, 15))
    if p_free is None:
        pytest.skip("B09B's fixes are not in this database.")
    assert p_free < 0.5
    _, post = cf.berg_forecast_since(service, "B09B", date(2023, 12, 15), 7, True)
    assert post and all(r["r90_km"] == r["r90_raw_km"] for r in post)


def test_a_widened_circle_never_shrinks_from_one_day_to_the_next():
    rows = [{"lead_day": 0, "r90_km": 5.0}, {"lead_day": 1, "r90_km": 30.0},
            {"lead_day": 2, "r90_km": 25.0}, {"lead_day": 3, "r90_km": 33.0}]
    got = cf.monotone_r90(rows)
    assert [r["r90_km"] for r in got] == [5.0, 30.0, 30.0, 33.0]
    assert rows[2]["r90_km"] == 25.0                      # the input is not changed


def test_the_fix_itself_is_not_widened():
    out = cf.radii_with_conformal([{"lead_day": 0, "r50_km": 1.0, "r90_km": 2.0}], 0.9, _Calib())
    assert out[0]["r90_km"] == 2.0
