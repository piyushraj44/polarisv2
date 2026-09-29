"""Sequential Bayesian iceberg position estimation.

The properties worth testing here are the ones that distinguish a filter from
an ensemble: the posterior must widen while the berg is unobserved, contract
when a fix is assimilated, and report credible regions whose coverage matches
their nominal level. A wide-but-wrong posterior and a tight-but-overconfident
one are both failures, and only calibration catches the second.

Everything runs against a synthetic store so no trained artefacts or 1 GB of
processed rasters are required.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from polaris.grid import get_grid, haversine_km
from polaris.ml.drift.bayes import (
    DEFAULT_OBS_SIGMA_KM, DriftNoise, IcebergParticleFilter, Posterior,
    calibration_curve, fit_noise, forecast_posterior, occupancy_field,
)
from polaris.ml.drift.features import FEATURE_COLUMNS
from polaris.ml.drift.physics import BergGeometry


# ----------------------------------------------------------------- fakes ---
class FakeStore:
    """Uniform, motionless environment. Keeps the physics term predictable."""

    def __init__(self, n_days: int = 40, u10: float = 0.0, v10: float = 0.0):
        self.n = n_days
        self.u10, self.v10 = u10, v10
        self.start = date(2022, 1, 1)

    def index_of(self, when: date) -> int | None:
        d = (when - self.start).days
        return d if 0 <= d < self.n else None

    def nearest_index(self, when: date) -> int:
        return int(np.clip((when - self.start).days, 0, self.n - 1))

    def point(self, name: str, index: int, row: int, col: int) -> float:
        return {"u10": self.u10, "v10": self.v10,
                "msl": 98_500.0, "t2m": 265.0}.get(name, 0.0)

    def window(self, name, index, row, col, halo=2):
        size = 2 * halo + 1
        return np.zeros((size, size), dtype=np.float32), halo, halo


class ZeroBundle:
    """A residual model that predicts nothing, isolating the noise model."""

    @staticmethod
    def predict_residual(x):
        n = np.asarray(x).shape[0]
        return np.zeros(n), np.zeros(n)


def _geom() -> BergGeometry:
    return BergGeometry.from_size(20.0, 12.0)


def _noise(**kw) -> DriftNoise:
    base = {"sigma_u_ms": 0.05, "sigma_v_ms": 0.05, "rho": 0.0,
            "ar1": 0.0, "draft_cv": 0.0}
    base.update(kw)
    return DriftNoise(**base)


# ------------------------------------------------------------ noise fit ---
def test_fit_noise_recovers_a_known_error_spread():
    rng = np.random.default_rng(7)
    n = 4000
    df = pd.DataFrame({c: rng.normal(size=n) for c in FEATURE_COLUMNS})
    df["u_residual"] = rng.normal(0.0, 0.08, n)
    df["v_residual"] = rng.normal(0.0, 0.03, n)
    df["iceberg_id"] = "A1"
    df["date"] = [date(2022, 1, 1) + timedelta(days=i) for i in range(n)]

    noise = fit_noise(df, ZeroBundle())
    assert noise.fitted and noise.n_samples == n
    assert noise.sigma_u_ms == pytest.approx(0.08, rel=0.08)
    assert noise.sigma_v_ms == pytest.approx(0.03, rel=0.08)


def test_fit_noise_recovers_autocorrelation():
    """A persistent error must be detected, not averaged away as white noise."""
    rng = np.random.default_rng(11)
    n = 4000
    a = 0.7
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = a * e[i - 1] + np.sqrt(1 - a * a) * rng.normal(0, 0.1)

    df = pd.DataFrame({c: np.zeros(n) for c in FEATURE_COLUMNS})
    df["u_residual"] = e
    df["v_residual"] = e
    df["iceberg_id"] = "A1"
    df["date"] = [date(2022, 1, 1) + timedelta(days=i) for i in range(n)]

    noise = fit_noise(df, ZeroBundle())
    assert noise.ar1 == pytest.approx(a, abs=0.08)


def test_autocorrelation_ignores_non_consecutive_days():
    """A gap in a track must not be paired as if it were a one-day step."""
    n = 60
    rng = np.random.default_rng(3)
    df = pd.DataFrame({c: np.zeros(n) for c in FEATURE_COLUMNS})
    df["u_residual"] = rng.normal(0, 0.1, n)
    df["v_residual"] = rng.normal(0, 0.1, n)
    df["iceberg_id"] = "A1"
    # Every sample 5 days apart: there are no consecutive pairs at all.
    df["date"] = [date(2022, 1, 1) + timedelta(days=5 * i) for i in range(n)]

    assert fit_noise(df, ZeroBundle()).ar1 == 0.0


def test_noise_covariance_is_positive_definite_with_extreme_rho():
    np.linalg.cholesky(_noise(rho=0.999999).chol() @ _noise(rho=0.999999).chol().T)


# --------------------------------------------------------- spread growth ---
def test_posterior_widens_with_lead_time_when_unobserved():
    posts = forecast_posterior(
        FakeStore(), ZeroBundle(), -65.0, 0.0, date(2022, 1, 2), _geom(),
        _noise(), horizon_days=7, n_particles=400, seed=1)

    radii = [p.spread_km(0.9) for p in posts[1:]]
    # Growth is monotone in expectation; a finite sample may wobble a little,
    # so allow a small backward step but require real overall growth.
    for a, b in zip(radii[:-1], radii[1:]):
        assert b > a * 0.97, f"spread collapsed mid-forecast: {radii}"
    assert radii[-1] > radii[0] * 1.5, radii


def test_autocorrelated_error_spreads_faster_than_white_noise():
    """Persistent errors must produce a wider cone. This is why ar1 is fitted."""
    common = dict(store=FakeStore(), bundle=ZeroBundle(), start_lat=-65.0,
                  start_lon=0.0, start_date=date(2022, 1, 2), geometry=_geom(),
                  horizon_days=7, n_particles=400, seed=5)
    white = forecast_posterior(noise=_noise(ar1=0.0), **common)
    corr = forecast_posterior(noise=_noise(ar1=0.8), **common)

    assert corr[-1].spread_km(0.9) > white[-1].spread_km(0.9) * 1.5


def test_draft_prior_widens_the_posterior():
    """Carrying draft uncertainty must show up as extra spread, not vanish."""
    common = dict(store=FakeStore(u10=12.0, v10=4.0), bundle=ZeroBundle(),
                  start_lat=-65.0, start_lon=0.0, start_date=date(2022, 1, 2),
                  geometry=_geom(), horizon_days=7, n_particles=400, seed=9)
    tight = forecast_posterior(noise=_noise(draft_cv=0.0), **common)
    loose = forecast_posterior(noise=_noise(draft_cv=0.6), **common)

    assert loose[-1].spread_km(0.9) > tight[-1].spread_km(0.9)


# ------------------------------------------------------ Bayesian update ---
def test_observation_contracts_the_posterior():
    """The defining behaviour: a fix must shrink the cloud. An ensemble cannot."""
    store, bundle = FakeStore(), ZeroBundle()
    pf = IcebergParticleFilter(_geom(), _noise(), n_particles=600, seed=2)
    pf.initialise(-65.0, 0.0, date(2022, 1, 2))

    for lead in range(1, 6):
        post = pf.propagate(store, bundle, date(2022, 1, 1) + timedelta(days=lead),
                            lead_day=lead)
    before = post.spread_km(0.9)

    mlat, mlon = post.mean_lat_lon
    after = pf.update(mlat, mlon, date(2022, 1, 7), lead_day=5,
                      obs_sigma_km=4.0).spread_km(0.9)

    assert after < before * 0.75, f"{after:.1f} km should be well under {before:.1f} km"


def test_update_pulls_the_mean_toward_the_observation():
    store, bundle = FakeStore(), ZeroBundle()
    pf = IcebergParticleFilter(_geom(), _noise(sigma_u_ms=0.2, sigma_v_ms=0.2),
                               n_particles=800, seed=4)
    pf.initialise(-65.0, 0.0, date(2022, 1, 2))
    for lead in range(1, 5):
        post = pf.propagate(store, bundle,
                            date(2022, 1, 1) + timedelta(days=lead), lead_day=lead)

    mlat0, mlon0 = post.mean_lat_lon
    # Offset the fix to one side of the cloud.
    obs_lat, obs_lon = mlat0 + 0.25, mlon0
    after = pf.update(obs_lat, obs_lon, date(2022, 1, 6), lead_day=4,
                      obs_sigma_km=10.0)
    mlat1, _ = after.mean_lat_lon

    assert mlat1 > mlat0, "posterior mean must move toward the observation"
    assert mlat1 < obs_lat, "and must not overshoot it"


def test_resampling_triggers_and_restores_uniform_weights():
    pf = IcebergParticleFilter(_geom(), _noise(), n_particles=300, seed=6)
    pf.initialise(-65.0, 0.0, date(2022, 1, 2), obs_sigma_km=30.0)
    pf.propagate(FakeStore(), ZeroBundle(), date(2022, 1, 2), lead_day=1)

    post = pf.update(-65.0, 0.0, date(2022, 1, 3), lead_day=1, obs_sigma_km=2.0)
    assert post.resampled
    assert np.allclose(pf.weight, 1.0 / pf.n)
    assert post.n_effective == pytest.approx(pf.n, rel=1e-6)


def test_filter_survives_an_observation_that_falsifies_every_particle():
    """A fix 2000 km away must reseed, not emit NaNs."""
    pf = IcebergParticleFilter(_geom(), _noise(), n_particles=200, seed=8)
    pf.initialise(-65.0, 0.0, date(2022, 1, 2))
    post = pf.update(-50.0, 90.0, date(2022, 1, 3), lead_day=1, obs_sigma_km=1.0)

    assert np.isfinite(post.lat).all() and np.isfinite(post.lon).all()
    assert np.isfinite(post.spread_km(0.9))
    mlat, mlon = post.mean_lat_lon
    assert haversine_km(mlon, mlat, 90.0, -50.0) < 60.0


# ------------------------------------------------------------- geometry ---
def test_mean_position_is_correct_across_the_antimeridian():
    """Arithmetic longitude averaging would give 0 E here instead of 180 E."""
    post = Posterior(
        lat=np.array([-65.0, -65.0]), lon=np.array([179.5, -179.5]),
        weight=np.array([0.5, 0.5]), when=date(2022, 1, 1), lead_day=0,
        n_effective=2.0)
    _, mlon = post.mean_lat_lon
    assert min(abs(mlon - 180.0), abs(mlon + 180.0)) < 0.2


def test_spread_levels_are_ordered():
    posts = forecast_posterior(
        FakeStore(), ZeroBundle(), -65.0, 0.0, date(2022, 1, 2), _geom(),
        _noise(), horizon_days=5, n_particles=400, seed=12)
    p = posts[-1]
    assert p.spread_km(0.5) < p.spread_km(0.9) <= p.spread_km(0.99)


# ------------------------------------------------------ occupancy field ---
def test_occupancy_field_is_a_probability_and_is_localised():
    posts = forecast_posterior(
        FakeStore(), ZeroBundle(), -65.0, 0.0, date(2022, 1, 2), _geom(),
        _noise(), horizon_days=3, n_particles=300, seed=13)

    field = occupancy_field(posts[-1], berg_extent_km=40.0)
    assert field.shape == get_grid().shape
    assert field.min() >= 0.0 and field.max() <= 1.0
    assert field.max() > 0.05, "the berg must be somewhere"
    # A 20 km footprint over a small cloud cannot cover the hemisphere.
    assert (field > 0).sum() < 0.02 * field.size


def test_occupancy_peaks_near_the_posterior_mean():
    posts = forecast_posterior(
        FakeStore(), ZeroBundle(), -65.0, 0.0, date(2022, 1, 2), _geom(),
        _noise(), horizon_days=2, n_particles=400, seed=14)
    post = posts[-1]
    field = occupancy_field(post, berg_extent_km=30.0)

    grid = get_grid()
    r, c = np.unravel_index(int(np.argmax(field)), field.shape)
    peak_lat, peak_lon = grid.rowcol_to_lonlat(r, c)[1], grid.rowcol_to_lonlat(r, c)[0]
    mlat, mlon = post.mean_lat_lon
    assert haversine_km(mlon, mlat, peak_lon, peak_lat) < 60.0


def test_larger_berg_occupies_more_cells():
    posts = forecast_posterior(
        FakeStore(), ZeroBundle(), -65.0, 0.0, date(2022, 1, 2), _geom(),
        _noise(), horizon_days=2, n_particles=250, seed=15)
    small = occupancy_field(posts[-1], berg_extent_km=10.0)
    large = occupancy_field(posts[-1], berg_extent_km=120.0)
    assert (large > 0).sum() > (small > 0).sum()


def test_safety_margin_expands_the_footprint():
    posts = forecast_posterior(
        FakeStore(), ZeroBundle(), -65.0, 0.0, date(2022, 1, 2), _geom(),
        _noise(), horizon_days=2, n_particles=250, seed=16)
    bare = occupancy_field(posts[-1], berg_extent_km=20.0, safety_margin_km=0.0)
    padded = occupancy_field(posts[-1], berg_extent_km=20.0, safety_margin_km=50.0)
    assert (padded > 0).sum() > (bare > 0).sum()


def test_empty_posterior_list_gives_an_empty_field():
    assert occupancy_field([], berg_extent_km=40.0).max() == 0.0


# ----------------------------------------------------------- calibration ---
def test_calibration_curve_detects_a_well_calibrated_filter():
    """Truth drawn from the same process the filter models must be covered
    at roughly the nominal rate."""
    rng = np.random.default_rng(21)
    store, bundle, noise = FakeStore(), ZeroBundle(), _noise(sigma_u_ms=0.06,
                                                            sigma_v_ms=0.06)
    posts, truths = [], []
    for k in range(60):
        runs = forecast_posterior(store, bundle, -65.0, 0.0, date(2022, 1, 2),
                                  _geom(), noise, horizon_days=5,
                                  n_particles=300, seed=100 + k)
        posts.append(runs[-1])
        # A truth sampled from the filter's own predictive cloud.
        j = rng.integers(len(runs[-1].lat))
        truths.append((float(runs[-1].lat[j]), float(runs[-1].lon[j])))

    curve = calibration_curve(posts, truths, levels=(0.5, 0.9))
    by = {row["nominal"]: row for row in curve}
    assert by[0.5]["empirical"] == pytest.approx(0.5, abs=0.18)
    assert by[0.9]["empirical"] == pytest.approx(0.9, abs=0.15)
    assert by[0.9]["mean_radius_km"] > by[0.5]["mean_radius_km"]


def test_calibration_curve_flags_overconfidence():
    """Truth far outside the cloud must show coverage well below nominal."""
    posts, truths = [], []
    for k in range(30):
        runs = forecast_posterior(FakeStore(), ZeroBundle(), -65.0, 0.0,
                                  date(2022, 1, 2), _geom(), _noise(),
                                  horizon_days=3, n_particles=200, seed=200 + k)
        posts.append(runs[-1])
        mlat, mlon = runs[-1].mean_lat_lon
        truths.append((mlat + 5.0, mlon))     # ~550 km away

    curve = calibration_curve(posts, truths, levels=(0.9,))
    assert curve[0]["empirical"] == 0.0


# ------------------------------------------------------- reproducibility ---
def test_same_seed_gives_the_same_posterior():
    kw = dict(store=FakeStore(), bundle=ZeroBundle(), start_lat=-65.0,
              start_lon=0.0, start_date=date(2022, 1, 2), geometry=_geom(),
              noise=_noise(), horizon_days=4, n_particles=200)
    a = forecast_posterior(seed=42, **kw)[-1]
    b = forecast_posterior(seed=42, **kw)[-1]
    assert np.array_equal(a.lat, b.lat) and np.array_equal(a.lon, b.lon)

    c = forecast_posterior(seed=43, **kw)[-1]
    assert not np.array_equal(a.lat, c.lat)


def test_zero_horizon_returns_only_the_observation_prior():
    """The routing hazard path calls this when a berg was fixed today."""
    posts = forecast_posterior(
        FakeStore(), ZeroBundle(), -65.0, 0.0, date(2022, 1, 2), _geom(),
        _noise(), horizon_days=0, n_particles=200, seed=17)
    assert len(posts) == 1
    assert posts[0].lead_day == 0
    # Spread is the observation error alone, not a propagated forecast.
    assert 0.0 < posts[0].spread_km(0.9) < 3.0 * DEFAULT_OBS_SIGMA_KM
    assert occupancy_field(posts[0], berg_extent_km=30.0).max() > 0.0


# ------------------------------------------------------------ conformal ---
def _mk_post(scale_deg, n=400, lead=3, seed=0):
    rng = np.random.default_rng(seed)
    return Posterior(lat=-65.0 + rng.normal(0, scale_deg, n),
                     lon=rng.normal(0, scale_deg, n),
                     weight=np.full(n, 1.0 / n), when=date(2022, 1, 1),
                     lead_day=lead, n_effective=n)


def test_conformal_corrects_a_deliberately_mis_scaled_posterior():
    """The core guarantee: fitted factors restore nominal coverage."""
    from polaris.grid import haversine_km
    from polaris.ml.drift.bayes import fit_conformal

    rng = np.random.default_rng(1)
    posts, truths = [], []
    for i in range(400):
        posts.append(_mk_post(0.20, lead=3, seed=i))          # 2x too wide
        truths.append((-65.0 + rng.normal(0, 0.10), rng.normal(0, 0.10)))

    calib = fit_conformal(posts, truths, [1.0] * len(posts))

    def coverage(radius_fn, level):
        hits = 0
        for p, (tlat, tlon) in zip(posts, truths):
            mlat, mlon = p.mean_lat_lon
            hits += int(haversine_km(mlon, mlat, tlon, tlat) <= radius_fn(p, level))
        return hits / len(posts)

    for level in (0.5, 0.9):
        raw = coverage(lambda p, l: p.spread_km(l), level)
        cal = coverage(lambda p, l: calib.radius_km(p, l, 1.0), level)
        assert abs(cal - level) < abs(raw - level), f"level {level} not improved"
        assert abs(cal - level) < 0.06


def test_conformal_factors_are_per_lead():
    """Pooling over leads was wrong: the score is not lead-invariant."""
    from polaris.ml.drift.bayes import fit_conformal

    rng = np.random.default_rng(2)
    posts, truths = [], []
    for i in range(600):
        lead = 1 + (i % 2) * 6                 # leads 1 and 7
        # Lead 7 posteriors are far too wide; lead 1 ones are about right.
        scale = 0.10 if lead == 1 else 0.60
        posts.append(_mk_post(scale, lead=lead, seed=i))
        truths.append((-65.0 + rng.normal(0, 0.10), rng.normal(0, 0.10)))

    calib = fit_conformal(posts, truths, [1.0] * len(posts))
    f1 = calib.factor(0.9, 1.0, lead_day=1)
    f7 = calib.factor(0.9, 1.0, lead_day=7)
    assert f7 < f1 * 0.6, f"lead-dependence not captured: {f1:.2f} vs {f7:.2f}"


def test_conformal_is_conditioned_on_the_grounding_regime():
    """Grounded windows must not dilute the factor mobile bergs get."""
    from polaris.ml.drift.bayes import fit_conformal

    rng = np.random.default_rng(3)
    posts, truths, pfree = [], [], []
    for i in range(500):
        mobile = i % 2 == 0
        posts.append(_mk_post(0.20, lead=3, seed=i))
        # Grounded truths sit almost exactly at the mean, mobile ones scatter.
        sd = 0.18 if mobile else 0.01
        truths.append((-65.0 + rng.normal(0, sd), rng.normal(0, sd)))
        pfree.append(0.9 if mobile else 0.1)

    calib = fit_conformal(posts, truths, pfree)
    assert calib.counts["mobile"] > 0 and calib.counts["grounded"] > 0
    assert (calib.factor(0.9, 0.1, lead_day=3)
            < calib.factor(0.9, 0.9, lead_day=3)), \
        "grounded posteriors should shrink more than mobile ones"


def test_conformal_defaults_to_mobile_when_the_regime_is_unknown():
    from polaris.ml.drift.bayes import ConformalCalibration

    assert ConformalCalibration.regime_of(None) == "mobile"
    assert ConformalCalibration.regime_of(0.9) == "mobile"
    assert ConformalCalibration.regime_of(0.1) == "grounded"


def test_conformal_quantile_uses_the_finite_sample_correction():
    """ceil((n+1)p)/n, not the plain empirical quantile."""
    from polaris.ml.drift.bayes import _conformal_quantile

    s = np.arange(1.0, 11.0)          # 1..10
    q = _conformal_quantile(s, 0.9)
    assert q >= np.quantile(s, 0.9)
    assert _conformal_quantile(np.array([]), 0.9) == 1.0


def test_conformal_round_trip(tmp_path):
    from polaris.ml.drift.bayes import ConformalCalibration, fit_conformal

    rng = np.random.default_rng(4)
    posts = [_mk_post(0.2, lead=2, seed=i) for i in range(120)]
    truths = [(-65.0 + rng.normal(0, 0.1), rng.normal(0, 0.1)) for _ in posts]
    calib = fit_conformal(posts, truths, [1.0] * len(posts))
    calib.save(tmp_path)

    back = ConformalCalibration.load(tmp_path)
    assert back is not None and back.fitted
    assert back.factor(0.9, 1.0, 2) == pytest.approx(
        calib.factor(0.9, 1.0, 2), abs=1e-9)
    assert ConformalCalibration.load(tmp_path / "nope") is None


def test_uncalibrated_posterior_is_unchanged_by_an_empty_calibration():
    from polaris.ml.drift.bayes import ConformalCalibration

    empty = ConformalCalibration(factors={}, counts={}, fitted=False)
    p = _mk_post(0.2, lead=3)
    assert empty.radius_km(p, 0.9, 1.0) == pytest.approx(p.spread_km(0.9))
