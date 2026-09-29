"""The route stress test: the share of a berg's cloud that meets the ship.

Synthetic clouds of known shape, so each expected share comes from the normal
distribution rather than from the code under test. A cloud is isotropic with
sigma = r90 / 2.146 (the 90% radius of a 2-D normal is sigma * sqrt(2 ln 10)).
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest

from polaris.grid import haversine_km
from polaris.ml.drift.bayes import Posterior
from polaris.routing import stress as st

LAT0, LON0 = -60.0, 150.0
KM_LAT = 110.574
KM_LON = 111.320 * math.cos(math.radians(LAT0))
R90 = 20.0
SIGMA = R90 / math.sqrt(2.0 * math.log(10.0))


def cloud(n=4000, seed=7, lat=LAT0, lon=LON0, days=8, drift_km_per_day=0.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, SIGMA, n)
    nn = rng.normal(0.0, SIGMA, n)
    posts = []
    for k in range(days):
        east = e + drift_km_per_day * k
        posts.append(Posterior(lat=lat + nn / KM_LAT, lon=lon + east / KM_LON,
                               weight=np.full(n, 1.0 / n), when=date(2023, 12, 1),
                               lead_day=k, n_effective=float(n)))
    return posts


def meridian_route(offset_km, hours=48.0, lat_span=3.0):
    """A route due north-south, `offset_km` east of the cloud centre."""
    lon = LON0 + offset_km / KM_LON
    return [{"from_lat": LAT0 - lat_span, "from_lon": lon, "to_lat": LAT0 + lat_span,
             "to_lon": lon, "distance_km": 2 * lat_span * KM_LAT, "hours": hours}]


def share(segments, posts, half=0.0, factors=None):
    lats, lons, hours = st.sample_route(segments)
    f = factors or [1.0] * len(posts)
    return st.cloud_fraction(posts, 0, f, half, lats, lons, hours)[0]


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_a_route_through_the_centre_meets_almost_the_whole_cloud():
    # Buffer 30 km (standoff) against sigma 9.3 km: P(|x| < 30) = 0.9987.
    got = share(meridian_route(0.0), cloud())
    assert got == pytest.approx(2 * phi(30 / SIGMA) - 1, abs=0.01)
    assert got >= 0.99


def test_a_route_clear_of_the_circle_and_the_buffer_meets_almost_none():
    # 60 km off: a particle must be displaced more than 30 km toward it.
    got = share(meridian_route(60.0), cloud())
    assert got == pytest.approx(1 - phi(30 / SIGMA), abs=0.005)
    assert got < 0.01


def test_a_route_at_the_buffer_meets_half_the_cloud():
    got = share(meridian_route(30.0), cloud())
    assert got == pytest.approx(phi(60 / SIGMA) - 0.5, abs=0.02)


def test_the_berg_own_size_is_added_to_the_buffer_not_its_r90():
    # Half-length 20 km at 45 km off: the buffer is 50 km, so the band is
    # (-5, 95) km about the line, P = phi(5/sigma) - ...; r90 is NOT added.
    got = share(meridian_route(45.0), cloud(), half=20.0)
    assert got == pytest.approx(1 - phi((45 - 50) / SIGMA) - (1 - phi((45 + 50) / SIGMA)),
                                abs=0.02)


def test_space_and_time_a_berg_crossing_after_the_ship_has_passed_is_no_conflict():
    # The cloud sits 200 km west of the line and drifts east 100 km/day: it
    # reaches the line on day 2. The ship sails the line in its first 12 h.
    posts = [Posterior(lat=p.lat, lon=p.lon - 200.0 / KM_LON, weight=p.weight,
                       when=p.when, lead_day=p.lead_day, n_effective=p.n_effective)
             for p in cloud(drift_km_per_day=100.0)]
    early = share(meridian_route(0.0, hours=12.0), posts)
    assert early < 0.01
    # A purely spatial test would call this a conflict: the cloud does cross.
    lats, lons, _ = st.sample_route(meridian_route(0.0, hours=12.0))
    spatial = haversine_km(lons[:, None], lats[:, None], posts[2].lon, posts[2].lat).min(axis=0)
    assert np.mean(spatial < 30.0) > 0.9


def test_the_conformal_factor_spreads_the_cloud_about_its_mean():
    posts = cloud(n=4000)
    lat, lon = st.widen(posts[0].lat, posts[0].lon, posts[0].weight, 1.5)
    d0 = haversine_km(LON0, LAT0, posts[0].lon, posts[0].lat)
    d1 = haversine_km(LON0, LAT0, lon, lat)
    assert np.quantile(d1, 0.9) == pytest.approx(1.5 * np.quantile(d0, 0.9), rel=0.03)
    # Wider cloud, more of it within reach of a route 45 km off.
    assert (share(meridian_route(45.0), posts, factors=[1.5] * 8)
            > share(meridian_route(45.0), posts))


def test_grounded_bergs_are_listed_and_not_sampled(monkeypatch):
    from polaris.routing import conflicts as cf

    monkeypatch.setattr(cf, "regime_p_free", lambda service, bid, day: 0.01)
    monkeypatch.setattr(cf, "_conformal_for", lambda service: None)
    called = []
    monkeypatch.setattr(st, "berg_cloud", lambda *a, **k: called.append(a) or None)
    out = st.route_stress(meridian_route(0.0), date(2023, 12, 1),
                          [{"iceberg_id": "G1", "lat": LAT0, "lon": LON0, "length_km": 50.0}],
                          service=object())
    assert out["fragility"] == 0.0 and out["worst"] is None
    assert out["bergs"][0]["grounded"] and not out["bergs"][0]["sampled"]
    assert not called
