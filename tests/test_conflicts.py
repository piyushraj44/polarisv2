"""Space-time conflict detection between a passage and drifting icebergs.

The thing worth testing here is not the arithmetic, it is the TIME dimension:
a berg sitting on the track is harmless if the vessel passes before it gets
there, and a berg that looks far away now is a conflict if it arrives with
you. A purely spatial check gets both of those wrong.
"""

from __future__ import annotations

from datetime import date

import pytest

from polaris.routing.conflicts import (
    REPORT_KM, SCREEN_KM, _bearing, _berg_at, _radii_at, _severity,
    _timeline, find_conflicts,
)


def _segments(points, hours_each=6.0):
    """Build route segments from [(lon, lat), ...] with a fixed leg duration."""
    segs = []
    for a, b in zip(points, points[1:]):
        segs.append({
            "from_lon": a[0], "from_lat": a[1],
            "to_lon": b[0], "to_lat": b[1],
            "hours": hours_each, "distance_km": 100.0,
        })
    return segs


def _dated(rows, start):
    """Give stub rows the calendar dates the real service returns.

    The conflict engine re-expresses each lead as days after departure from
    the row's DATE, as it must for a real forecast whose anchor fix predates
    departure. A stub without dates would be silently dropped and every test
    below would run against an empty track.
    """
    from datetime import timedelta
    return [{**r, "date": (start + timedelta(days=int(r["lead_day"]))).isoformat()}
            for r in rows]


class _FakeService:
    """A service stub with a berg that drifts due east at a known rate.

    Signatures match the real `InferenceService`: the conflict engine asks
    for forecasts anchored on the departure day, without look-ahead
    assimilation.
    """

    def __init__(self, track=None, posterior=None):
        self._track = track
        self._posterior = posterior
        self.calls: list[dict] = []

    def predict_iceberg_track(self, berg_id, start_date=None, horizon_days=7):
        self.calls.append({"kind": "track", "start_date": start_date})
        if self._track is None:
            raise RuntimeError("no track")
        return {"predictions": _dated(self._track, start_date)}

    def iceberg_posterior(self, berg_id, start_date=None, horizon_days=7,
                          assimilate=True):
        self.calls.append({"kind": "posterior", "start_date": start_date,
                           "assimilate": assimilate})
        if self._posterior is None:
            raise RuntimeError("no posterior")
        return {"posterior": _dated(self._posterior, start_date)}


# ------------------------------------------------------------------ timeline
def test_timeline_accumulates_hours_across_segments():
    segs = _segments([(0.0, -60.0), (1.0, -60.0), (2.0, -60.0)], hours_each=5.0)
    lats, lons, hours = _timeline(segs)
    assert len(lats) == 3
    assert list(hours) == [0.0, 5.0, 10.0]


def test_timeline_uses_per_segment_durations_not_a_constant_speed():
    # A leg through heavy ice takes far longer; the clock must reflect that,
    # otherwise the vessel is placed in the wrong spot at the wrong time.
    segs = _segments([(0.0, -60.0), (1.0, -60.0), (2.0, -60.0)])
    segs[0]["hours"] = 2.0
    segs[1]["hours"] = 30.0
    _, _, hours = _timeline(segs)
    assert list(hours) == [0.0, 2.0, 32.0]


# ---------------------------------------------------------------- berg track
def test_berg_position_is_interpolated_onto_the_passage_clock():
    track = [{"lead_day": 1, "lat": -60.0, "lon": 1.0},
             {"lead_day": 2, "lat": -60.0, "lon": 2.0}]
    import numpy as np
    lat, lon = _berg_at(track, -60.0, 0.0, np.array([0.0, 12.0, 24.0, 48.0]))
    assert lon[0] == pytest.approx(0.0)
    assert lon[1] == pytest.approx(0.5)     # half a day in
    assert lon[2] == pytest.approx(1.0)     # one day
    assert lon[3] == pytest.approx(2.0)     # two days


def test_berg_is_held_at_the_last_forecast_beyond_the_horizon():
    """We have no opinion past the horizon, so the berg must not extrapolate."""
    import numpy as np
    track = [{"lead_day": 1, "lat": -60.0, "lon": 1.0}]
    _, lon = _berg_at(track, -60.0, 0.0, np.array([240.0]))
    assert lon[0] == pytest.approx(1.0)


# --------------------------------------------------------------------- radii
def test_radii_interpolate_between_lead_days():
    post = [{"lead_day": 1, "r50_km": 10.0, "r90_km": 20.0},
            {"lead_day": 3, "r50_km": 30.0, "r90_km": 60.0}]
    r50, r90 = _radii_at(post, 48.0)          # lead day 2
    assert r50 == pytest.approx(20.0)
    assert r90 == pytest.approx(40.0)


def test_missing_posterior_yields_no_radii_rather_than_a_guess():
    assert _radii_at(None, 24.0) == (None, None)
    assert _radii_at([], 24.0) == (None, None)


# ------------------------------------------------------------------ severity
def test_severity_escalates_as_the_track_cuts_inside_the_rings():
    """The ladder, with the operator standoff pinned to zero.

    The buffer is configurable and defaults to a real standoff, so a test of
    the ladder ITSELF has to pin it; otherwise this asserts the current
    default rather than the ordering, and changing the default breaks a test
    that was never about the default.
    """
    sev = lambda cpa: _severity(cpa, 10.0, 20.0, 0.0, buffer_km=0.0)[0]
    assert sev(5.0) == "critical"     # inside r50
    assert sev(15.0) == "warning"     # inside r90
    assert sev(25.0) == "caution"     # just outside
    assert sev(100.0) == "info"


def test_the_standoff_widens_the_warning_ring_but_not_the_danger_ring():
    """What a navigator asked for: warn earlier, without crying danger."""
    # 25 km clears r90 outright, so with no standoff it is only a caution.
    assert _severity(25.0, 10.0, 20.0, 0.0, buffer_km=0.0)[0] == "caution"
    # With a 30 km standoff the same approach is a warning.
    assert _severity(25.0, 10.0, 20.0, 0.0, buffer_km=30.0)[0] == "warning"
    # Danger stays where the measured 50% radius puts it, at any standoff.
    assert _severity(5.0, 10.0, 20.0, 0.0, buffer_km=0.0)[0] == "critical"
    assert _severity(5.0, 10.0, 20.0, 0.0, buffer_km=300.0)[0] == "critical"


def test_severity_without_radii_is_never_escalated():
    """No posterior means no calibrated claim, so it must not be alarming."""
    assert _severity(1.0, None, None)[0] == "info"


# ------------------------------------------------------------------- bearing
def test_bearing_is_degrees_true():
    assert _bearing(-60.0, 0.0, -59.0, 0.0) == pytest.approx(0.0, abs=1.0)
    assert _bearing(-60.0, 0.0, -60.0, 1.0) == pytest.approx(90.0, abs=1.0)


# -------------------------------------------------------- the time dimension
def test_a_berg_that_arrives_after_the_vessel_has_passed_is_not_a_conflict():
    """The whole point of checking in time rather than in space.

    The berg ends up exactly on the track, but only on day 6, by which time
    the vessel left that longitude on day 1.
    """
    segs = _segments([(0.0, -60.0), (2.0, -60.0), (4.0, -60.0)], hours_each=12.0)
    track = [{"lead_day": d, "lat": -60.0, "lon": -20.0 + d * 3.5}
             for d in range(1, 8)]
    svc = _FakeService(track=track)
    bergs = [{"iceberg_id": "T1", "lat": -60.0, "lon": -20.0,
              "length_km": 10.0, "width_km": 5.0}]

    found = find_conflicts(segs, date(2023, 9, 15), bergs, svc,
                           with_posterior=False)
    # Either no conflict, or one whose closest approach is not near zero.
    if found:
        assert found[0]["cpa_km"] > 50.0


def test_a_berg_converging_with_the_vessel_is_reported_with_its_tcpa():
    segs = _segments([(0.0, -60.0), (1.0, -60.0), (2.0, -60.0)], hours_each=24.0)
    # Berg starts east and drifts west, meeting the track around day 2.
    track = [{"lead_day": d, "lat": -60.0, "lon": 4.0 - d * 1.0}
             for d in range(1, 8)]
    svc = _FakeService(track=track)
    bergs = [{"iceberg_id": "T2", "lat": -60.0, "lon": 4.0,
              "length_km": 30.0, "width_km": 10.0}]

    found = find_conflicts(segs, date(2023, 9, 15), bergs, svc,
                           with_posterior=False)
    assert found, "a converging berg must be reported"
    c = found[0]
    assert c["iceberg_id"] == "T2"
    assert 0.0 <= c["tcpa_hours"] <= 48.0
    assert c["cpa_km"] < REPORT_KM


def test_distant_bergs_are_screened_out_before_any_rollout():
    """Screening is what keeps this affordable; it must actually screen."""
    segs = _segments([(0.0, -60.0), (1.0, -60.0)])

    class _Boom(_FakeService):
        def predict_iceberg_track(self, berg_id, start_date=None, horizon_days=7):
            raise AssertionError("a screened-out berg must not be rolled out")

    far = [{"iceberg_id": "FAR", "lat": -75.0, "lon": 150.0,
            "length_km": 10.0, "width_km": 5.0}]
    assert find_conflicts(segs, date(2023, 9, 15), far, _Boom(),
                          with_posterior=False) == []


def test_a_berg_with_no_forecast_is_held_and_labelled_not_dropped():
    segs = _segments([(0.0, -60.0), (1.0, -60.0)])
    svc = _FakeService(track=None)
    bergs = [{"iceberg_id": "NOFC", "lat": -60.05, "lon": 0.5,
              "length_km": 10.0, "width_km": 5.0}]
    found = find_conflicts(segs, date(2023, 9, 15), bergs, svc,
                           with_posterior=False)
    assert found, "a berg without a drift forecast is still a hazard"
    assert "last observed position" in found[0]["note"]


def test_empty_inputs_are_handled_without_raising():
    assert find_conflicts([], date(2023, 9, 15), [], _FakeService()) == []
    segs = _segments([(0.0, -60.0), (1.0, -60.0)])
    assert find_conflicts(segs, date(2023, 9, 15), [], _FakeService()) == []


def test_conflicts_are_ordered_worst_first():
    segs = _segments([(0.0, -60.0), (3.0, -60.0)], hours_each=24.0)
    post = [{"lead_day": d, "r50_km": 20.0, "r90_km": 40.0} for d in range(1, 8)]
    svc = _FakeService(track=[{"lead_day": d, "lat": -60.0, "lon": 1.5}
                              for d in range(1, 8)],
                       posterior=post)
    bergs = [
        {"iceberg_id": "NEAR", "lat": -60.0, "lon": 1.5,
         "length_km": 20.0, "width_km": 10.0},
        {"iceberg_id": "MID", "lat": -61.2, "lon": 1.5,
         "length_km": 20.0, "width_km": 10.0},
    ]
    found = find_conflicts(segs, date(2023, 9, 15), bergs, svc)
    order = {"critical": 0, "warning": 1, "caution": 2, "info": 3}
    ranks = [order[c["severity"]] for c in found]
    assert ranks == sorted(ranks)


def test_screen_and_report_thresholds_are_sane():
    assert REPORT_KM < SCREEN_KM


# ----------------------------------------------- forecasts dated from departure
def test_berg_forecasts_are_anchored_on_the_departure_day_without_hindsight():
    """Asked without a date, the drift model starts from the berg's LAST fix
    in the archive - for a historical voyage, possibly months after departure.
    The conflict engine must anchor on departure, and must not assimilate
    fixes observed after it."""
    track = [{"lead_day": d, "lat": -60.0, "lon": 0.1 * d} for d in range(1, 8)]
    post = [{"lead_day": d, "r50_km": 5.0 * d, "r90_km": 10.0 * d} for d in range(1, 8)]
    svc = _FakeService(track=track, posterior=post)
    segs = _segments([(-2.0, -60.0), (0.0, -60.0), (2.0, -60.0)])
    departure = date(2023, 9, 15)
    find_conflicts(segs, departure,
                   [{"iceberg_id": "B", "lat": -60.0, "lon": 0.0,
                     "length_km": 10.0, "width_km": 5.0}], svc)

    assert svc.calls, "the berg was never forecast"
    for call in svc.calls:
        assert call["start_date"] == departure, call
    assert all(c["assimilate"] is False for c in svc.calls if c["kind"] == "posterior")


def test_leads_are_rebased_to_days_after_departure():
    """A forecast anchored on a fix five days before departure has its day-6
    lead fall on departure + 1. It must be reported as lead 1."""
    from datetime import timedelta

    from polaris.routing.conflicts import berg_forecast_since

    departure = date(2023, 9, 15)
    anchor = departure - timedelta(days=5)

    class _Anchored:
        def predict_iceberg_track(self, berg_id, start_date=None, horizon_days=7):
            return {"predictions": [
                {"lead_day": k, "date": (anchor + timedelta(days=k)).isoformat(),
                 "lat": -60.0, "lon": float(k)} for k in range(1, horizon_days + 1)]}

        def iceberg_posterior(self, berg_id, start_date=None, horizon_days=7,
                              assimilate=True):
            return {"posterior": []}

    track, _ = berg_forecast_since(_Anchored(), "B", departure, horizon_days=7)
    assert [t["lead_day"] for t in track] == list(range(1, 8))
    # Lead 1 after departure is the anchor's lead 6.
    assert track[0]["lon"] == 6.0


def test_concurrent_callers_share_one_forecast_computation():
    # A request and the voyage warm-up worker often want the same berg at the
    # same moment; the particle filter must run once, not once per caller.
    import threading
    import time

    from polaris.routing.conflicts import berg_forecast_since

    class _Slow:
        def __init__(self):
            self.calls = 0

        def predict_iceberg_track(self, berg_id, start_date, horizon_days):
            self.calls += 1
            time.sleep(0.2)
            return {"anchor": {"date": start_date.isoformat()},
                    "predictions": [{"date": "2023-12-16", "lat": -60, "lon": 0}]}

        def iceberg_posterior(self, berg_id, start_date, horizon_days, assimilate):
            return {"posterior": [{"date": "2023-12-16", "r50_km": 1, "r90_km": 2}]}

    svc = _Slow()
    out = []
    threads = [threading.Thread(target=lambda: out.append(
        berg_forecast_since(svc, "B", date(2023, 12, 15)))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert svc.calls == 1
    assert len(out) == 6 and all(o == out[0] for o in out)
    assert out[0][0][0]["lead_day"] == 1
