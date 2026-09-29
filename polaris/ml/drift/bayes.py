"""Sequential Bayesian estimation of where an iceberg actually is.

The problem this solves
-----------------------
Routing currently excludes a fixed disc around every forecast berg position:

    settings.iceberg_penalty_radius_km = 60.0

That constant is blind to everything that should determine it. Measured
trajectory error on the held-out split runs 4.4 km at lead day 1 and 15.0 km
by day 7, so one radius is simultaneously far too conservative on day 1, where
it burns fuel steering around certainty, and hard to defend on day 7. It is
also blind to berg size, to how long ago the berg was last observed, and to
whether the berg is drifting freely or pinned.

A position forecast is not a point. It is a distribution, and the right object
to hand a route planner is that distribution.

Method
------
A particle filter, which is recursive Bayes applied to a state we cannot
observe continuously:

    prior           p(x_0)              last fix plus its observation error
    propagation     p(x_t | x_{t-1})    the existing hybrid drift model, run
                                        once per particle, each perturbed by a
                                        sampled forcing error
    update          p(x_t | z_t)  ∝  p(z_t | x_t) p(x_t)
                                        when a new fix arrives, reweight every
                                        particle by how well it explains it,
                                        then resample

The consequence is the property a fixed radius cannot have: uncertainty
**grows** between observations and **collapses** when the berg is re-sighted.
An ensemble without the update step cannot do this, which is the reason this
is a filter and not just a spread of runs.

Nothing here trains a new model. The propagator is the already-trained
`DriftModelBundle`; this module only samples around it. It therefore cannot
change the deterministic skill numbers already reported.

Where the noise comes from
--------------------------
The perturbation scale is **fitted, not chosen**. `fit_noise` takes a held-out
split, runs the trained model on it, and measures the distribution of the
errors it actually makes:

  * `sigma_u_ms`, `sigma_v_ms`, `rho`   spread and correlation of one-step
        velocity error. This absorbs every source the model gets wrong at
        once, including ocean-current error, which is the dominant term given
        that a tabular berg inherits 98.4% of the water velocity.
  * `ar1`   lag-1 autocorrelation of that error along a track. This one
        matters more than it looks. Drift errors are strongly persistent: a
        berg pushed off course stays off course. White noise would make the
        posterior far too tight and the resulting exclusion zone unsafe.

The single quantity that cannot be fitted is `draft_cv`. Draft is *inferred*
from plan length by `BergGeometry.from_size`, and we hold no draft
observations to score that inference against. It is therefore declared as an
explicit prior rather than passed off as a measurement, and it is the one
number here a reviewer should push on.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from polaris.grid import displace_lonlat, get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.ml.drift.features import FEATURE_COLUMNS
from polaris.ml.drift.physics import BergGeometry
from polaris.ml.drift.rollout import SECONDS_PER_DAY, _feature_row

log = get_logger(__name__)

DEFAULT_PARTICLES = 500

# Prior on the inferred-draft error, as a coefficient of variation. NOT fitted:
# `BergGeometry.from_size` infers draft from plan length and we have no draft
# truth to verify it against. Declared here so it can be argued with.
DEFAULT_DRAFT_CV = 0.25

# Observation error for a scatterometer/NIC berg fix. The BYU/NIC centroid of a
# large tabular berg is good to roughly a pixel of the source imagery.
DEFAULT_OBS_SIGMA_KM = 8.0

# Resample once the effective sample size falls below this fraction of N.
ESS_RESAMPLE_FRACTION = 0.5

# Validation gate. If even the closest particle sits further than this many
# observation sigmas from the fix, the prior and the observation disagree
# beyond what reweighting can repair: every particle is in the far tail, and
# normalising anyway would collapse the cloud onto whichever particle happened
# to be least wrong while reporting high confidence in it. Standard practice in
# tracking is to gate the update and reinitialise instead.
OBS_GATE_SIGMAS = 6.0


@dataclass(frozen=True)
class DriftNoise:
    """Forcing-error model for the propagation step. All velocities in m/s."""

    sigma_u_ms: float
    sigma_v_ms: float
    rho: float = 0.0
    ar1: float = 0.0
    draft_cv: float = DEFAULT_DRAFT_CV
    n_samples: int = 0
    fitted: bool = False

    def chol(self) -> np.ndarray:
        """Cholesky factor of the 2x2 innovation covariance."""
        su, sv = max(self.sigma_u_ms, 1e-9), max(self.sigma_v_ms, 1e-9)
        r = float(np.clip(self.rho, -0.999, 0.999))
        cov = np.array([[su * su, r * su * sv], [r * su * sv, sv * sv]])
        return np.linalg.cholesky(cov)

    def as_dict(self) -> dict:
        return {
            "sigma_u_ms": round(self.sigma_u_ms, 6),
            "sigma_v_ms": round(self.sigma_v_ms, 6),
            "rho": round(self.rho, 4),
            "ar1": round(self.ar1, 4),
            "draft_cv": self.draft_cv,
            "n_samples": self.n_samples,
            "fitted": self.fitted,
            "draft_cv_is_a_prior": True,
        }


def fit_noise(df, bundle, draft_cv: float = DEFAULT_DRAFT_CV) -> DriftNoise:
    """Estimate the propagation noise from a held-out split.

    `df` must carry FEATURE_COLUMNS plus the observed residual targets, i.e.
    the frame `build_drift_dataset` produces, restricted to data the model was
    not trained on. Passing the training split would understate the error and
    produce an overconfident posterior.
    """
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    pred_u, pred_v = bundle.predict_residual(X)
    err_u = df["u_residual"].to_numpy(dtype=float) - np.asarray(pred_u, dtype=float)
    err_v = df["v_residual"].to_numpy(dtype=float) - np.asarray(pred_v, dtype=float)

    sigma_u = float(np.std(err_u, ddof=1))
    sigma_v = float(np.std(err_v, ddof=1))
    rho = float(np.corrcoef(err_u, err_v)[0, 1]) if len(err_u) > 2 else 0.0
    if not np.isfinite(rho):
        rho = 0.0

    ar1 = _lag1_autocorrelation(df, err_u, err_v)

    noise = DriftNoise(sigma_u_ms=sigma_u, sigma_v_ms=sigma_v, rho=rho, ar1=ar1,
                       draft_cv=draft_cv, n_samples=int(len(err_u)), fitted=True)
    log.info("Drift noise fitted on %d held-out rows: sigma_u=%.4f sigma_v=%.4f "
             "rho=%.3f ar1=%.3f m/s", len(err_u), sigma_u, sigma_v, rho, ar1)
    return noise


def _lag1_autocorrelation(df, err_u: np.ndarray, err_v: np.ndarray) -> float:
    """Pooled lag-1 autocorrelation of the error along each berg's track.

    Only genuinely consecutive days are paired, so a gap in a track cannot
    masquerade as a one-day step and dilute the estimate.
    """
    if "iceberg_id" not in df.columns or "date" not in df.columns:
        return 0.0

    a: list[float] = []
    b: list[float] = []
    order = np.argsort(df["date"].to_numpy(), kind="stable")
    ids = df["iceberg_id"].to_numpy()[order]
    days = df["date"].to_numpy()[order]
    eu, ev = err_u[order], err_v[order]

    for berg in np.unique(ids):
        m = ids == berg
        d, u, v = days[m], eu[m], ev[m]
        for i in range(len(d) - 1):
            if (d[i + 1] - d[i]) != timedelta(days=1):
                continue
            a.extend((u[i], v[i]))
            b.extend((u[i + 1], v[i + 1]))

    if len(a) < 10:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return float(np.clip(r, 0.0, 0.99)) if np.isfinite(r) else 0.0


NOISE_FILENAME = "drift_noise.json"


def save_noise(noise: DriftNoise, directory) -> None:
    """Persist the fitted noise next to the model it was fitted for."""
    import json
    from pathlib import Path

    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / NOISE_FILENAME).write_text(
        json.dumps(noise.as_dict(), indent=2), encoding="utf-8")


def load_noise(directory) -> DriftNoise | None:
    """Load the fitted noise, or None when the model predates this layer."""
    import json
    from pathlib import Path

    path = Path(directory) / NOISE_FILENAME
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    return DriftNoise(
        sigma_u_ms=float(d["sigma_u_ms"]), sigma_v_ms=float(d["sigma_v_ms"]),
        rho=float(d.get("rho", 0.0)), ar1=float(d.get("ar1", 0.0)),
        draft_cv=float(d.get("draft_cv", DEFAULT_DRAFT_CV)),
        n_samples=int(d.get("n_samples", 0)), fitted=bool(d.get("fitted", True)),
    )


# ------------------------------------------------------------- posterior ---
@dataclass
class Posterior:
    """A weighted particle cloud: the belief about where the berg is."""

    lat: np.ndarray
    lon: np.ndarray
    weight: np.ndarray
    when: date
    lead_day: int
    n_effective: float
    resampled: bool = False
    observed: bool = False

    @property
    def mean_lat_lon(self) -> tuple[float, float]:
        """Weighted mean position, taken on the sphere.

        Averaging longitude arithmetically would be wrong for any cloud that
        straddles the antimeridian, so the mean is taken over unit vectors.
        """
        la, lo = np.radians(self.lat), np.radians(self.lon)
        cl = np.cos(la)
        x = np.sum(self.weight * cl * np.cos(lo))
        y = np.sum(self.weight * cl * np.sin(lo))
        z = np.sum(self.weight * np.sin(la))
        return (float(np.degrees(np.arctan2(z, np.hypot(x, y)))),
                float(np.degrees(np.arctan2(y, x))))

    def spread_km(self, level: float = 0.9) -> float:
        """Radius of the smallest circle about the mean holding `level` weight.

        This is the number that replaces the hardcoded exclusion radius.
        """
        mlat, mlon = self.mean_lat_lon
        d = haversine_km(mlon, mlat, self.lon, self.lat)
        order = np.argsort(d)
        cum = np.cumsum(self.weight[order])
        idx = int(np.searchsorted(cum, np.clip(level, 0.0, 1.0)))
        return float(d[order][min(idx, len(d) - 1)])

    def contains(self, true_lat: float, true_lon: float, level: float = 0.9) -> bool:
        """Does the `level` credible region cover this position? For calibration."""
        mlat, mlon = self.mean_lat_lon
        return bool(haversine_km(mlon, mlat, true_lon, true_lat)
                    <= self.spread_km(level))

    def as_dict(self) -> dict:
        mlat, mlon = self.mean_lat_lon
        return {
            "lead_day": self.lead_day,
            "date": self.when.isoformat(),
            "mean_lat": round(mlat, 4), "mean_lon": round(mlon, 4),
            "r50_km": round(self.spread_km(0.5), 2),
            "r90_km": round(self.spread_km(0.9), 2),
            "n_effective": round(self.n_effective, 1),
            "assimilated_observation": self.observed,
        }


# --------------------------------------------------------------- filter ---
class IcebergParticleFilter:
    """Recursive Bayesian position estimate for one iceberg."""

    def __init__(
        self,
        geometry: BergGeometry,
        noise: DriftNoise,
        n_particles: int = DEFAULT_PARTICLES,
        seed: int = 20260101,
    ) -> None:
        self.base_geometry = geometry
        self.noise = noise
        self.n = int(n_particles)
        self.rng = np.random.default_rng(seed)

        self.lat = np.zeros(self.n)
        self.lon = np.zeros(self.n)
        self.weight = np.full(self.n, 1.0 / self.n)
        self.hist_u: list[list[float]] = [[] for _ in range(self.n)]
        self.hist_v: list[list[float]] = [[] for _ in range(self.n)]

        # Per-particle drag parameter. Draft is inferred rather than measured,
        # so it is treated as an unknown to be carried through the filter
        # rather than a constant. Sampled once: it is a property of the berg,
        # not a per-step disturbance.
        self.geometries: list[BergGeometry] = []
        self._error = np.zeros((self.n, 2))   # AR(1) state of the forcing error
        self._chol = noise.chol()

    # -- initialisation -----------------------------------------------------
    def initialise(self, lat: float, lon: float, when: date,
                   obs_sigma_km: float = DEFAULT_OBS_SIGMA_KM,
                   hist_u: list[float] | None = None,
                   hist_v: list[float] | None = None) -> Posterior:
        """Seed the cloud from a fix and its observation error."""
        g = self.base_geometry
        cv = max(self.noise.draft_cv, 0.0)
        if cv > 0:
            # Log-normal keeps draft strictly positive and skews the way a
            # thickness-from-length relation actually errs.
            drafts = g.draft_m * np.exp(self.rng.normal(0.0, cv, self.n))
            drafts = np.clip(drafts, 40.0, 500.0)
        else:
            drafts = np.full(self.n, g.draft_m)
        self.geometries = [
            BergGeometry.from_size(g.length_km, g.width_km, draft_m=float(d))
            for d in drafts
        ]

        # Isotropic Gaussian scatter about the fix, in kilometres.
        bearing = self.rng.uniform(0.0, 2.0 * np.pi, self.n)
        radius = np.abs(self.rng.normal(0.0, obs_sigma_km, self.n))
        dnorth = radius * np.cos(bearing)
        deast = radius * np.sin(bearing)
        self.lat = lat + dnorth / 110.574
        self.lon = lon + deast / (111.320 * max(np.cos(np.radians(lat)), 1e-6))
        self.lon = ((self.lon + 180.0) % 360.0) - 180.0

        self.weight = np.full(self.n, 1.0 / self.n)
        self._error = np.zeros((self.n, 2))
        self.hist_u = [list(hist_u or []) for _ in range(self.n)]
        self.hist_v = [list(hist_v or []) for _ in range(self.n)]

        return self._posterior(when, lead_day=0, resampled=False, observed=True)

    # -- propagation --------------------------------------------------------
    def propagate(self, store, bundle, when: date, lead_day: int) -> Posterior:
        """Advance every particle one day through the hybrid drift model."""
        t = store.index_of(when)
        if t is None:
            t = store.nearest_index(when)

        rows = np.empty((self.n, len(FEATURE_COLUMNS)), dtype=np.float64)
        phys = np.empty((self.n, 2), dtype=np.float64)
        for i in range(self.n):
            x, u_p, v_p = _feature_row(
                store, t, float(self.lat[i]), float(self.lon[i]), when,
                self.geometries[i], self.hist_u[i], self.hist_v[i])
            rows[i] = x[0]
            phys[i] = (u_p, v_p)

        if bundle is None:
            res = np.zeros((self.n, 2))
        else:
            ru, rv = bundle.predict_residual(rows)
            res = np.column_stack([np.asarray(ru, float), np.asarray(rv, float)])

        # AR(1) forcing error: e_t = a e_{t-1} + sqrt(1-a^2) L z, whose
        # stationary marginal is exactly the fitted covariance.
        a = float(np.clip(self.noise.ar1, 0.0, 0.99))
        z = self.rng.standard_normal((self.n, 2))
        innov = z @ self._chol.T
        self._error = a * self._error + np.sqrt(1.0 - a * a) * innov

        vel = phys + res + self._error
        for i in range(self.n):
            lon_i, lat_i = displace_lonlat(float(self.lon[i]), float(self.lat[i]),
                                           float(vel[i, 0]), float(vel[i, 1]),
                                           SECONDS_PER_DAY)
            self.lon[i], self.lat[i] = lon_i, lat_i
            self.hist_u[i].append(float(vel[i, 0]))
            self.hist_v[i].append(float(vel[i, 1]))

        return self._posterior(when + timedelta(days=1), lead_day,
                               resampled=False, observed=False)

    # -- Bayesian update ----------------------------------------------------
    def update(self, obs_lat: float, obs_lon: float, when: date, lead_day: int,
               obs_sigma_km: float = DEFAULT_OBS_SIGMA_KM) -> Posterior:
        """Reweight by the observation likelihood, then resample if degenerate.

        This is the step an ensemble does not have. Weighting by
        p(z | x) and resampling is what makes the cloud contract onto a new
        fix instead of drifting open-loop forever.
        """
        d = haversine_km(obs_lon, obs_lat, self.lon, self.lat)
        s = max(float(obs_sigma_km), 1e-6)

        # Gate before reweighting. Shifting log-weights by their maximum, which
        # the underflow fix below requires, guarantees a finite normalising
        # constant even when every particle is absurdly far from the fix, so a
        # sum-based check can never catch this case. Test the distances.
        if float(np.min(d)) > OBS_GATE_SIGMAS * s:
            log.warning(
                "Observation at %s is %.0f km from the nearest particle "
                "(gate %.0f km): prior and fix are inconsistent, reseeding.",
                when, float(np.min(d)), OBS_GATE_SIGMAS * s)
            post = self.initialise(obs_lat, obs_lon, when, obs_sigma_km)
            post.lead_day = lead_day
            return post

        # Work in log space: at 7-day spread the far tail underflows float64.
        loglik = -0.5 * (d / s) ** 2
        logw = np.log(np.maximum(self.weight, 1e-300)) + loglik
        logw -= logw.max()
        w = np.exp(logw)
        total = w.sum()
        if not np.isfinite(total) or total <= 0:      # numerical belt and braces
            post = self.initialise(obs_lat, obs_lon, when, obs_sigma_km)
            post.lead_day = lead_day
            return post
        self.weight = w / total

        resampled = False
        ess = 1.0 / float(np.sum(self.weight ** 2))
        if ess < ESS_RESAMPLE_FRACTION * self.n:
            self._resample()
            resampled = True

        return self._posterior(when, lead_day, resampled=resampled, observed=True)

    def _resample(self) -> None:
        """Systematic resampling: lower variance than multinomial, O(n)."""
        pos = (self.rng.random() + np.arange(self.n)) / self.n
        cum = np.cumsum(self.weight)
        cum[-1] = 1.0
        idx = np.searchsorted(cum, pos)
        idx = np.clip(idx, 0, self.n - 1)

        self.lat = self.lat[idx]
        self.lon = self.lon[idx]
        self._error = self._error[idx]
        self.geometries = [self.geometries[i] for i in idx]
        self.hist_u = [list(self.hist_u[i]) for i in idx]
        self.hist_v = [list(self.hist_v[i]) for i in idx]
        self.weight = np.full(self.n, 1.0 / self.n)

    def _posterior(self, when: date, lead_day: int,
                   resampled: bool, observed: bool) -> Posterior:
        return Posterior(
            lat=self.lat.copy(), lon=self.lon.copy(), weight=self.weight.copy(),
            when=when, lead_day=lead_day,
            n_effective=1.0 / float(np.sum(self.weight ** 2)),
            resampled=resampled, observed=observed,
        )


# ------------------------------------------------------------- forecast ---
def forecast_posterior(
    store,
    bundle,
    start_lat: float,
    start_lon: float,
    start_date: date,
    geometry: BergGeometry,
    noise: DriftNoise,
    horizon_days: int = 7,
    n_particles: int = DEFAULT_PARTICLES,
    observations: dict[date, tuple[float, float]] | None = None,
    obs_sigma_km: float = DEFAULT_OBS_SIGMA_KM,
    seed: int = 20260101,
    hist_u: list[float] | None = None,
    hist_v: list[float] | None = None,
) -> list[Posterior]:
    """Run the filter forward, assimilating any fixes that arrive en route.

    With `observations` empty this is a pure forecast and the cloud only
    spreads. Supply mid-horizon fixes and the posterior contracts on each,
    which is the operational case: bergs are re-sighted every few days.
    """
    pf = IcebergParticleFilter(geometry, noise, n_particles=n_particles, seed=seed)
    out = [pf.initialise(start_lat, start_lon, start_date, obs_sigma_km,
                         hist_u=hist_u, hist_v=hist_v)]

    for lead in range(1, horizon_days + 1):
        when = start_date + timedelta(days=lead - 1)
        post = pf.propagate(store, bundle, when, lead_day=lead)
        stamp = start_date + timedelta(days=lead)
        if observations and stamp in observations:
            olat, olon = observations[stamp]
            post = pf.update(olat, olon, stamp, lead_day=lead,
                             obs_sigma_km=obs_sigma_km)
        out.append(post)
    return out


# ------------------------------------------------------- occupancy field ---
def occupancy_field(
    posteriors: list[Posterior] | Posterior,
    berg_extent_km: float,
    safety_margin_km: float = 0.0,
    max_km: float = 400.0,
) -> np.ndarray:
    """P(the berg overlaps this cell) on the master grid, in [0, 1].

    A particle at distance d from a cell puts the berg over that cell when d
    is inside half the berg's plan extent plus any safety margin. Summing the
    particle weights that satisfy that gives the posterior probability
    directly, with no Gaussian assumption about the cloud's shape.

    Distances are true great-circle, matching `iceberg_distance_field`, and
    each particle only touches a bounded neighbourhood.
    """
    if isinstance(posteriors, Posterior):
        posteriors = [posteriors]

    grid = get_grid()
    lat, lon = grid.lat_lon
    out = np.zeros(grid.shape, dtype=np.float32)
    reach_km = min(0.5 * berg_extent_km + safety_margin_km, max_km)
    if reach_km <= 0 or not posteriors:
        return out

    reach_cells = int(np.ceil(reach_km * 1000.0 / grid.cell_size_m)) + 2

    for post in posteriors:
        for plat, plon, w in zip(post.lat, post.lon, post.weight):
            if w <= 0.0:
                continue
            r, c = grid.lonlat_to_rowcol(float(plon), float(plat))
            r, c = int(r), int(c)
            r0, r1 = max(r - reach_cells, 0), min(r + reach_cells + 1, grid.ny)
            c0, c1 = max(c - reach_cells, 0), min(c + reach_cells + 1, grid.nx)
            if r0 >= r1 or c0 >= c1:
                continue
            d = haversine_km(float(plon), float(plat), lon[r0:r1, c0:c1],
                             lat[r0:r1, c0:c1])
            out[r0:r1, c0:c1] += (w * (d <= reach_km)).astype(np.float32)

    # Several leads stacked is a union over time, not a sum of probabilities.
    return np.clip(out / max(len(posteriors), 1) if len(posteriors) > 1 else out,
                   0.0, 1.0)


def union_field(fields: list[np.ndarray]) -> np.ndarray:
    """Combine per-berg occupancy fields into one hazard probability.

    Bergs are treated as independent, so the chance a cell is clear is the
    product of it being clear of each one:  P = 1 - prod(1 - p_i). Summing the
    probabilities instead would let three distant bergs manufacture a
    certainty that none of them supports, and could exceed 1.
    """
    if not fields:
        return np.zeros(get_grid().shape, dtype=np.float32)
    clear = np.ones(fields[0].shape, dtype=np.float64)
    for f in fields:
        clear *= (1.0 - np.clip(f, 0.0, 1.0))
    return np.clip(1.0 - clear, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------- conformal ---
CONFORMAL_FILENAME = "posterior_conformal.json"

# Credible levels the calibration is fitted for.
CONFORMAL_LEVELS: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

# Regime split. A grounded berg barely moves, so a spreading posterior
# contains it almost regardless of whether the filter is calibrated; pooling
# the two lets 364 easy windows mask the behaviour on the 343 that matter.
MOBILE_P_FREE = 0.5


@dataclass(frozen=True)
class ConformalCalibration:
    """Distribution-free correction factors for the credible radii.

    The particle filter gets the *shape* of the posterior about right and the
    *scale* wrong, and wrong in both directions at once: measured on held-out
    mobile bergs the 50% region covered 69% of truths while the 95% region
    covered only 90%. Guessing at a better innovation distribution did not fix
    that; an attempt with Student-t innovations made the 95% end worse,
    because at fixed variance a t is narrower in the body than a Gaussian.

    So instead of modelling the shape harder, correct the radius empirically.
    For each credible level, take the nonconformity score

        s = great-circle error / the posterior's own radius at that level

    on held-out data and set the calibrated radius to the score's own
    quantile times that radius. Dividing by the posterior's scale is what
    makes one factor work across lead days: the raw error grows with lead,
    the ratio largely does not.

    This is Mondrian (class-conditional) conformal prediction, with the class
    being the inferred grounding regime, so mobile bergs get a guarantee that
    grounded ones cannot dilute.
    """

    # {regime: {"<lead>|<level>": factor}}
    factors: dict[str, dict[str, float]]
    counts: dict[str, int]
    levels: tuple[float, ...] = CONFORMAL_LEVELS
    fitted: bool = False

    @staticmethod
    def _key(lead: int, level: float) -> str:
        return f"{int(lead)}|{float(level):.2f}"

    def factor(self, level: float, p_free: float | None = None,
               lead_day: int = 1) -> float:
        """Correction factor for this regime, lead day and credible level.

        Factors are per lead because the score is not lead-invariant: the
        posterior spread grows faster with lead than the error does, so one
        pooled number over-inflates short leads and under-inflates long ones.
        """
        regime = self.regime_of(p_free)
        table = self.factors.get(regime) or self.factors.get("mobile") or {}
        if not table:
            return 1.0

        key = self._key(lead_day, level)
        if key in table:
            return float(table[key])

        # Fall back to the nearest fitted lead at this level, then to any
        # entry, rather than silently returning an uncalibrated 1.0.
        same_level = {int(k.split("|")[0]): v for k, v in table.items()
                      if k.endswith(f"|{float(level):.2f}")}
        if same_level:
            nearest = min(same_level, key=lambda L: abs(L - int(lead_day)))
            return float(same_level[nearest])
        return float(next(iter(table.values())))

    @staticmethod
    def regime_of(p_free: float | None) -> str:
        if p_free is None:
            return "mobile"          # the conservative default
        return "mobile" if float(p_free) >= MOBILE_P_FREE else "grounded"

    def radius_km(self, posterior: "Posterior", level: float = 0.9,
                  p_free: float | None = None) -> float:
        lead = max(int(getattr(posterior, "lead_day", 1) or 1), 1)
        return float(posterior.spread_km(level)
                     * self.factor(level, p_free, lead_day=lead))

    def as_dict(self) -> dict:
        return {
            "method": "mondrian-conformal",
            "conditioned_on": "inferred grounding regime (p_free >= 0.5)",
            "levels": list(self.levels),
            "factors": self.factors,
            "counts": self.counts,
            "fitted": self.fitted,
        }

    def save(self, directory) -> None:
        import json
        from pathlib import Path

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / CONFORMAL_FILENAME).write_text(json.dumps(self.as_dict(), indent=2),
                                            encoding="utf-8")

    @classmethod
    def load(cls, directory) -> "ConformalCalibration | None":
        import json
        from pathlib import Path

        path = Path(directory) / CONFORMAL_FILENAME
        if not path.exists():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(factors=d.get("factors", {}), counts=d.get("counts", {}),
                   levels=tuple(d.get("levels", CONFORMAL_LEVELS)),
                   fitted=bool(d.get("fitted", True)))


def _conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample conformal quantile.

    Uses the ceil((n+1)p)/n order statistic rather than the plain empirical
    quantile, which is what gives the standard marginal coverage guarantee at
    finite n instead of only asymptotically.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * float(level)))
    if k >= n:
        return float(s[-1])
    return float(s[max(k - 1, 0)])


def fit_conformal(posteriors: list["Posterior"],
                  truths: list[tuple[float, float]],
                  p_frees: list[float] | None = None,
                  levels: tuple[float, ...] = CONFORMAL_LEVELS
                  ) -> ConformalCalibration:
    """Fit correction factors on held-out posteriors and their true positions.

    `p_frees` carries each window's inferred grounding probability so the
    calibration can be conditioned on regime. Without it everything is
    treated as mobile, which is the conservative choice.
    """
    p_frees = p_frees or [1.0] * len(posteriors)
    buckets: dict[str, list[tuple["Posterior", tuple[float, float]]]] = {
        "mobile": [], "grounded": []}
    for post, truth, pf in zip(posteriors, truths, p_frees):
        buckets[ConformalCalibration.regime_of(pf)].append((post, truth))

    factors: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    for regime, items in buckets.items():
        counts[regime] = len(items)
        if not items:
            continue
        by_lead: dict[int, list] = {}
        for post, truth in items:
            by_lead.setdefault(max(int(post.lead_day or 1), 1), []).append(
                (post, truth))

        table: dict[str, float] = {}
        for lead, group in sorted(by_lead.items()):
            for level in levels:
                scores = []
                for post, (tlat, tlon) in group:
                    mlat, mlon = post.mean_lat_lon
                    err = float(haversine_km(mlon, mlat, tlon, tlat))
                    scores.append(err / max(post.spread_km(level), 1e-6))
                table[ConformalCalibration._key(lead, level)] = _conformal_quantile(
                    np.asarray(scores), level)
        factors[regime] = table

    calib = ConformalCalibration(factors=factors, counts=counts,
                                 levels=tuple(levels), fitted=True)
    for regime, table in factors.items():
        at90 = {int(k.split("|")[0]): round(v, 2)
                for k, v in table.items() if k.endswith("|0.90")}
        log.info("Conformal factors at the 90%% level (%s, n=%d), by lead: %s",
                 regime, counts[regime], dict(sorted(at90.items())))
    return calib


# ----------------------------------------------------------- calibration ---
def calibration_curve(
    posteriors: list[Posterior],
    truths: list[tuple[float, float]],
    levels: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
) -> list[dict]:
    """Empirical coverage of each credible level. The honesty check.

    A well-calibrated filter puts the truth inside its 90% region 90% of the
    time. Over-confidence shows as empirical coverage below the nominal level,
    which for an exclusion zone is the dangerous direction.
    """
    rows = []
    for level in levels:
        hits = [p.contains(t[0], t[1], level) for p, t in zip(posteriors, truths)]
        n = len(hits)
        rows.append({
            "nominal": level,
            "empirical": float(np.mean(hits)) if n else float("nan"),
            "n": n,
            "mean_radius_km": float(np.mean([p.spread_km(level)
                                             for p in posteriors])) if n else float("nan"),
        })
    return rows
