"""The speed-ups give the answers the slower code gave.

Each one is a way of not computing something twice, or of not computing what
cannot change the answer. These tests pin that: the pruned stress test
against the full one it replaced, a particle cloud read back from disk
against the one computed, the berg circles taken from the stress test's
cloud against the service's own posterior, a check and the snapshot after it
sharing one reading, and identical corridors checked once.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest

from polaris.config import settings
from polaris.grid import haversine_km
from polaris.ml.drift.bayes import Posterior
from polaris.routing import stress as st


# ------------------------------------------------------------ the prune
def _reference(posts, gap_days, factors, half_length_km, lats, lons, hours):
    """`stress.cloud_fraction` as it was before the prune, verbatim."""
    buffer = max(half_length_km, 0.0) + float(settings.iceberg_safety_buffer_km)
    clouds = [st.widen(p.lat, p.lon, p.weight, f) for p, f in zip(posts, factors)]
    weight = posts[0].weight
    last = len(clouds) - 1
    tau = np.clip(gap_days + hours / 24.0, 0.0, float(last))
    lo = np.floor(tau).astype(int)
    hi = np.minimum(lo + 1, last)
    frac = (tau - lo)[:, None]
    lat_lo = np.stack([clouds[k][0] for k in lo])
    lat_hi = np.stack([clouds[k][0] for k in hi])
    lon_lo = np.stack([clouds[k][1] for k in lo])
    lon_hi = np.stack([clouds[k][1] for k in hi])
    dlon = ((lon_hi - lon_lo + 180.0) % 360.0) - 180.0
    plat = lat_lo + frac * (lat_hi - lat_lo)
    plon = lon_lo + frac * dlon
    d = haversine_km(lons[:, None], lats[:, None], plon, plat)
    cpa = d.min(axis=0)
    meet = cpa < buffer
    share = float(np.sum(weight[meet]) / np.sum(weight))
    where = int(np.median(d.argmin(axis=0)[meet])) if meet.any() else -1
    return share, float(np.median(cpa)), where


def _drifting_cloud(lat, lon, days=10, n=500, seed=1, spread_km=12.0, drift=(18.0, -9.0)):
    """A cloud that spreads and drifts, east and north km per day."""
    rng = np.random.default_rng(seed)
    km_lat = 110.574
    km_lon = 111.320 * math.cos(math.radians(lat))
    e0 = rng.normal(0, spread_km, n)
    n0 = rng.normal(0, spread_km, n)
    walk_e = np.cumsum(rng.normal(drift[0], 6, (days, n)), axis=0)
    walk_n = np.cumsum(rng.normal(drift[1], 6, (days, n)), axis=0)
    out = []
    for k in range(days):
        e = e0 + (walk_e[k - 1] if k else 0)
        nn = n0 + (walk_n[k - 1] if k else 0)
        lo = lon + e / km_lon
        out.append(Posterior(lat=lat + nn / km_lat, lon=((lo + 180) % 360) - 180,
                             weight=np.full(n, 1.0 / n), when=date(2023, 12, 1),
                             lead_day=k, n_effective=float(n)))
    return out


def _leg(lat0, lon0, lat1, lon1, hours, n=6):
    """A route of `n` equal segments from one point to another."""
    lats = np.linspace(lat0, lat1, n + 1)
    lons = np.linspace(lon0, lon1, n + 1)
    segs = []
    for i in range(n):
        km = float(haversine_km(lons[i], lats[i], lons[i + 1], lats[i + 1]))
        segs.append({"from_lat": lats[i], "from_lon": ((lons[i] + 180) % 360) - 180,
                     "to_lat": lats[i + 1], "to_lon": ((lons[i + 1] + 180) % 360) - 180,
                     "distance_km": km, "hours": hours / n})
    return segs


CASES = [
    # (cloud lat, lon), (route from, to), route hours, t0, gap, half-length
    ((-60.0, 150.0), (-63.0, 148.0, -57.0, 152.0), 60.0, 0.0, 0, 5.0),     # through it
    ((-60.0, 150.0), (-60.5, 120.0, -59.0, 175.0), 120.0, 10.0, 2, 20.0),  # a long pass
    ((-60.0, 150.0), (-66.0, 100.0, -64.0, 110.0), 50.0, 0.0, 0, 3.0),     # far away
    ((-64.0, 179.6), (-66.0, 175.0, -62.0, -176.0), 70.0, 5.0, 1, 10.0),   # antimeridian
    ((-58.0, -45.0), (-68.0, -68.0, -40.0, 43.0), 320.0, 0.0, 4, 14.0),    # Rothera to Port Louis
    ((-58.0, -45.0), (-68.0, -68.0, -40.0, 43.0), 320.0, 55.0, 4, 14.0),   # sailed from mid-route
]


@pytest.mark.parametrize("case", CASES)
def test_the_pruned_stress_test_is_the_full_one(case):
    (clat, clon), (a, b, c, d), hours, t0, gap, half = case
    posts = _drifting_cloud(clat, clon)
    factors = [1.0 + 0.04 * k for k in range(len(posts))]
    lats, lons, hrs = st.sample_route(_leg(a, b, c, d, hours), t0)
    assert st.cloud_fraction(posts, gap, factors, half, lats, lons, hrs) \
        == _reference(posts, gap, factors, half, lats, lons, hrs)


def test_the_prune_meets_the_cloud_it_is_tested_on():
    """The through-the-cloud case must actually have particles meeting the
    ship, or the comparison above says nothing about the part that matters."""
    (clat, clon), (a, b, c, d), hours, t0, gap, half = CASES[0]
    posts = _drifting_cloud(clat, clon)
    lats, lons, hrs = st.sample_route(_leg(a, b, c, d, hours), t0)
    share, _, where = st.cloud_fraction(posts, gap, [1.0] * len(posts), half, lats, lons, hrs)
    assert share > 0.2 and where >= 0


def test_the_prune_keeps_every_closest_point():
    posts = _drifting_cloud(-58.0, -45.0)
    lats, lons, hrs = st.sample_route(_leg(-68.0, -68.0, -40.0, 43.0, 320.0), 0.0)
    clouds = [(p.lat, p.lon) for p in posts]
    cl_lat = np.stack([c[0] for c in clouds])
    cl_lon = np.stack([c[1] for c in clouds])
    tau = np.clip(4 + hrs / 24.0, 0.0, float(len(posts) - 1))
    lo = np.floor(tau).astype(int)
    hi = np.minimum(lo + 1, len(posts) - 1)
    frac = (tau - lo)[:, None]
    rows = st._points_that_can_matter(cl_lat, cl_lon, lo, hi, frac, lats, lons)
    full = st._distances(cl_lat, cl_lon, lo, hi, frac, lats, lons)
    assert set(full.argmin(axis=0)) <= set(rows)
    assert len(rows) < len(lats) / 3          # and it does prune


# ----------------------------------------------------- clouds kept on disk
def test_a_cloud_read_back_from_disk_is_the_cloud_computed(tmp_path):
    posts = _drifting_cloud(-61.0, -50.0, days=5, n=50)
    posts[2] = Posterior(lat=posts[2].lat, lon=posts[2].lon, weight=posts[2].weight,
                         when=date(2023, 12, 3), lead_day=2, n_effective=31.25,
                         resampled=True, observed=True)
    path = tmp_path / "c.npz"
    st._save_cloud(path, posts)
    back = st._load_cloud(path)
    assert len(back) == len(posts)
    for a, b in zip(posts, back):
        assert np.array_equal(a.lat, b.lat) and np.array_equal(a.lon, b.lon)
        assert np.array_equal(a.weight, b.weight)
        assert (a.when, a.lead_day, a.n_effective, a.resampled, a.observed) \
            == (b.when, b.lead_day, b.n_effective, b.resampled, b.observed)
        assert a.as_dict() == b.as_dict()


def test_concurrent_callers_share_one_cloud(monkeypatch):
    import threading
    import time

    calls = []

    def slow(service, memo, key, berg_id, departure, horizon_days):
        calls.append(key)
        time.sleep(0.2)
        value = (["posts"], 0)
        memo[key] = value
        return value

    monkeypatch.setattr(st, "_compute_cloud", slow)

    class Svc:
        pass

    svc = Svc()
    out = []
    threads = [threading.Thread(target=lambda: out.append(
        st.berg_cloud(svc, "b1", date(2023, 12, 13)))) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and len(out) == 5 and all(o == (["posts"], 0) for o in out)


# ------------------------------------------- berg circles from the cloud
def test_the_circles_come_from_the_stress_cloud_when_the_anchor_agrees(monkeypatch):
    from polaris.routing import conflicts as cf

    posts = _drifting_cloud(-61.0, -50.0, days=4, n=40)

    class Svc:
        def iceberg_posterior(self, *a, **k):
            raise AssertionError("the filter ran a second time")

    monkeypatch.setattr(st, "berg_cloud", lambda *a, **k: (posts, 2))
    rows = cf._posterior_rows(Svc(), "B", date(2023, 12, 13), 7, 2)
    assert rows == [p.as_dict() for p in posts]


def test_the_service_answers_when_the_anchor_does_not_agree(monkeypatch):
    from polaris.routing import conflicts as cf

    posts = _drifting_cloud(-61.0, -50.0, days=4, n=40)
    asked = []

    class Svc:
        def iceberg_posterior(self, berg_id, start_date, horizon_days, assimilate):
            asked.append((berg_id, start_date, horizon_days, assimilate))
            return {"posterior": [{"lead_day": 0}]}

    monkeypatch.setattr(st, "berg_cloud", lambda *a, **k: (posts, 3))
    rows = cf._posterior_rows(Svc(), "B", date(2023, 12, 13), 7, 2)
    assert rows == [{"lead_day": 0}]
    assert asked == [("B", date(2023, 12, 13), 9, False)]


def test_the_regime_is_looked_up_once_per_berg_and_day(monkeypatch):
    from polaris.routing import conflicts as cf

    seen = []
    monkeypatch.setattr(cf, "_grounding_for", lambda service: object())
    monkeypatch.setattr(cf, "_regime_p_free",
                        lambda hmm, berg_id, day: seen.append((berg_id, day)) or 0.8)

    class Svc:
        pass

    svc = Svc()
    for _ in range(3):
        assert cf.regime_p_free(svc, "b1", date(2023, 12, 13)) == 0.8
    assert cf.regime_p_free(svc, "b1", date(2023, 12, 14)) == 0.8
    assert seen == [("b1", date(2023, 12, 13)), ("b1", date(2023, 12, 14))]


def test_a_failed_regime_lookup_is_not_remembered(monkeypatch):
    from polaris.routing import conflicts as cf

    tries = []
    monkeypatch.setattr(cf, "_grounding_for", lambda service: object())
    monkeypatch.setattr(cf, "_regime_p_free",
                        lambda hmm, berg_id, day: tries.append(1) or cf._FAILED)

    class Svc:
        pass

    svc = Svc()
    assert cf.regime_p_free(svc, "b1", date(2023, 12, 13)) is None
    assert cf.regime_p_free(svc, "b1", date(2023, 12, 13)) is None
    assert len(tries) == 2


# ------------------------------------------- one reading per check and hour
def test_a_check_and_the_snapshot_after_it_share_their_readings(monkeypatch):
    from polaris.voyage import monitor as mon
    from polaris.voyage.engine import Voyage
    from tests._voyage_fixtures import SyntheticForecast, endpoints, planned_segments, vessel

    counts = {"stress": 0, "ice_risk": 0, "polar_code": 0}

    def counting(name, fn):
        def wrapped(*a, **k):
            counts[name] += 1
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(mon, "_stress_ahead", counting("stress", mon._stress_ahead))
    monkeypatch.setattr(mon, "_ice_risk_ahead", counting("ice_risk", mon._ice_risk_ahead))
    monkeypatch.setattr(mon, "_polar_code_ahead", counting("polar_code", mon._polar_code_ahead))
    v0 = vessel()
    o, d = endpoints()
    v = Voyage(vessel=v0, objective="BALANCED", forecast=SyntheticForecast(),
               segments=planned_segments(v0), origin=o, destination=d, voyage_id="T")
    after_check = dict(counts)
    assert after_check["stress"] >= 1                  # the pre-departure check read it
    first = v.snapshot()
    second = v.snapshot()
    assert counts["stress"] == after_check["stress"]   # the snapshot reused the check's
    assert counts["polar_code"] == after_check["polar_code"] + 1
    assert counts["ice_risk"] == after_check["ice_risk"] + 1
    assert first["active_route"]["stress"] == second["active_route"]["stress"]
    # Sailing on is a new hour: the route ahead is read again.
    v.advance(6.0)
    assert counts["stress"] > after_check["stress"]


def test_a_new_hour_reads_the_route_again():
    from polaris.voyage import monitor as mon

    memo = {}
    calls = []
    for _ in range(3):
        mon._shared(memo, "x", lambda: calls.append(1) or len(calls))
    assert calls == [1]
    assert mon._shared({}, "x", lambda: "fresh") == "fresh"
    assert mon._shared(None, "x", lambda: "no memo") == "no memo"


# ---------------------------------------------- identical corridors once
def test_identical_corridors_are_checked_once():
    from types import SimpleNamespace

    from polaris.api.routers.routes import _per_corridor
    from polaris.routing.scoring import Segment

    def seg(lat):
        return Segment(from_lat=lat, from_lon=0.0, to_lat=lat - 0.1, to_lon=0.0,
                       distance_km=11.1, sic=0.2, speed_kn=12.0, hours=0.5,
                       fuel_tonnes=0.1, iceberg_distance_km=400.0)

    same = [seg(-60.0), seg(-60.1)]
    other = [seg(-61.0)]
    opts = [SimpleNamespace(profile=p, score=SimpleNamespace(segments=s))
            for p, s in (("SAFETY_FIRST", same), ("BALANCED", list(same)), ("SPEED_FIRST", other))]
    calls = []
    out = _per_corridor(opts, lambda o: calls.append(o.profile) or {"of": o.profile})
    assert calls == ["SAFETY_FIRST", "SPEED_FIRST"]
    assert out["BALANCED"] is out["SAFETY_FIRST"]
    assert out["SPEED_FIRST"] == {"of": "SPEED_FIRST"}
