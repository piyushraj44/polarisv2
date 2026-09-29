"""Probability that besetment *conditions* occur, with calibrated uncertainty.

What this does and does not claim
---------------------------------
This reports **P(besetment conditions)**, not P(a ship is beset). The
distinction is the whole design, so it is stated everywhere the number
appears.

We hold exactly one labelled besetment event, the Akademik Shokalskiy in
December 2013. You cannot fit a besetment classifier on n = 1, and any model
emitting "73% chance this vessel is beset" would be inventing that number. So
the quantity here is one we can actually define and partly verify: the
probability that the ice state around a vessel satisfies the entrapment
criterion, given the forecast uncertainty we have measured.

That probability is over **forecast uncertainty**, which we can validate at
scale against thousands of observed days. It is not a frequency over ship
outcomes, which we cannot.

The physical criterion
----------------------
Besetment is not being crushed by ice you sailed into. It is being enclosed
by pack that compacts around you while you lie stopped, until no navigable
corridor is left. Three things have to be true together:

  * **confinement**   the surrounding pack is concentrated,
  * **no exit**       little navigable water within reach,
  * **closure**       the ice is actively converging on the position.

The first two already exist in `polaris.services.advisory`. The third did not:
the old detector inferred closure from the *change* in concentration, which is
a consequence of convergence rather than convergence itself. With ORAS5 sea-ice
drift we can compute the real thing, the divergence of the ice velocity field,

    div(u_ice) < 0  =>  ice is piling up

which is the mechanism that closed Commonwealth Bay behind the Shokalskiy.

Why Bayesian, and why a Beta posterior
--------------------------------------
Evaluate the criterion once on the ensemble mean and you get a yes or a no,
which throws away everything the forecast knows about its own uncertainty.
Evaluate it on each ensemble member and count, and with three members the
answer can only be 0, 1/3, 2/3 or 1. Reporting "0%" from three agreeing
members is absurd overconfidence.

A Beta prior updated by the member votes fixes both:

    p ~ Beta(a0, b0),   k of n members trip,   p | k ~ Beta(a0 + k, b0 + n - k)

The posterior mean is never exactly 0 or 1, and the credible interval is
honestly wide at n = 3.

The prior is not chosen. `fit_condition_prior` measures how often the
criterion fires across the observed record and matches a weak Beta to that
base rate, so the model starts from the real climatological frequency of
besetment conditions rather than from an opinion.

The under-dispersion problem, measured
--------------------------------------
The three seeds differ only by initialisation, so they sample initialisation
noise and not forecast error. Measured on the held-out split, the ensemble
spread is about **nine times smaller** than the actual RMSE:

    lead 1   RMSE 0.032   spread 0.0036   ratio 8.9
    lead 4   RMSE 0.064   spread 0.0064   ratio 9.9
    lead 7   RMSE 0.080   spread 0.0089   ratio 9.1

Counting votes from a raw 3-seed ensemble would therefore be badly
overconfident whatever the prior. Member deviations are inflated by the
measured spread-to-skill ratio before the criterion is applied, which is
standard ensemble post-processing and is why this module needs the per-seed
fields rather than the mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger

log = get_logger(__name__)

# Criterion thresholds, imported from the deterministic detector rather than
# restated, so the two can never drift apart again. An earlier version of this
# module hard-coded stricter values by mistake (0.70 / 0.15 / 0.60 against the
# real 0.45 / 0.35 / 0.30) and as a result missed the Shokalskiy event
# completely in replay. Importing removes the possibility.
from polaris.services.advisory import (  # noqa: E402
    BESET_CONCENTRATION, BESET_OPEN_FRACTION, ESCAPE_SIC,
)

NEIGHBOURHOOD_CELLS = 2

# Second trigger, also from the detector: a rapid rise in local concentration
# counts even when the absolute level is not yet confining. At 25 km passive
# microwave resolution the Shokalskiy entrapment is a small-area *state* and a
# fast *change*, not a large-area high mean, which is why one trigger is not
# enough.
CLOSING_RATE = 0.10
CLOSING_FLOOR = 0.30

# Ice convergence, 1/day, at which closure counts as a contributing factor.
# Positive means converging: at +0.02/day the local ice area would shrink by
# roughly 2% per day at that strain rate.
#
# Set from the data rather than picked. Over ORAS5 ice-covered cells
# (concentration > 0.15) the December convergence distribution runs
# median -0.003, p75 +0.007, p90 +0.023, p95 +0.038, p99 +0.090, so +0.02
# is about the 90th percentile: unusual tightening, not routine jostling.
# Note it is NOT fitted against besetment outcomes, because we hold one
# labelled event and cannot fit anything against that.
CONVERGENCE_THRESHOLD_PER_DAY = 0.02

SECONDS_PER_DAY = 86400.0

# Prior strength, in pseudo-observations. Two competing requirements:
#
#   * it must be strong enough that three agreeing members cannot drive the
#     posterior to exactly 0 or 1, which is the degeneracy that makes raw
#     vote-counting useless at n = 3,
#   * it must be weak enough that the members still decide the answer.
#
# Two pseudo-observations against three real ones does both, and the mild
# discount is defensible on its own terms: the seeds share an architecture
# and training set and differ only by initialisation, so three members are
# worth somewhat less than three independent draws even after the spread
# inflation below. At this strength a 5% base rate gives 0/3 -> 0.02,
# 1/3 -> 0.22, 3/3 -> 0.62.
PRIOR_STRENGTH = 2.0


# ------------------------------------------------------- ice convergence ---
def ice_convergence_per_day(u_east: np.ndarray, v_north: np.ndarray
                            ) -> np.ndarray:
    """Convergence of the ice drift field on the master grid, in 1/day.

    Positive means converging, i.e. ice piling up, so this returns
    -div(u_ice) and a navigator can read "bigger is worse".

    The rotation matters. `u_east` / `v_north` are geographic components, but
    the finite differences run along the projection axes, and on a south polar
    stereographic grid those axes only align with east/north along one
    meridian. Resolving the vector onto the grid frame first is what keeps
    this from being nonsense away from the prime meridian:

        e_hat = ( cos(lon), -sin(lon) )
        n_hat = ( sin(lon),  cos(lon) )

    Spacing uses true great-circle distance between neighbouring cell centres
    rather than the nominal 25 km, which absorbs the projection's scale
    distortion instead of ignoring it.
    """
    grid = get_grid()
    lat, lon = grid.lat_lon
    lr = np.radians(lon)

    # Geographic components -> projection-frame components.
    vx = u_east * np.cos(lr) + v_north * np.sin(lr)
    vy = -u_east * np.sin(lr) + v_north * np.cos(lr)

    ny, nx = grid.shape
    dvx_dx = np.full((ny, nx), np.nan)
    dvy_dy = np.full((ny, nx), np.nan)

    # True spacing between the cells used by each central difference.
    dx_km = haversine_km(lon[:, :-2], lat[:, :-2], lon[:, 2:], lat[:, 2:])
    dy_km = haversine_km(lon[:-2, :], lat[:-2, :], lon[2:, :], lat[2:, :])

    with np.errstate(invalid="ignore", divide="ignore"):
        dvx_dx[:, 1:-1] = (vx[:, 2:] - vx[:, :-2]) / (dx_km * 1000.0)
        # Row index increases southward, so y decreases as the row index
        # grows and the difference picks up a sign.
        dvy_dy[1:-1, :] = -(vy[2:, :] - vy[:-2, :]) / (dy_km * 1000.0)

    divergence = dvx_dx + dvy_dy                      # 1/s
    return (-divergence * SECONDS_PER_DAY).astype(np.float32)


# Below this ice concentration the drift field is not a meaningful thing to
# differentiate, so convergence is reported as unknown rather than as zero.
CONVERGENCE_MIN_CONCENTRATION = 0.15


# Free-drift response of pack ice to wind. Nansen's rule: ice moves at roughly
# 2% of the 10 m wind speed, deflected to the LEFT of the wind in the Southern
# Hemisphere (Coriolis; the opposite sense to the Arctic). Both numbers are
# long-standing published values for free-drifting pack, not fitted here.
#
# This exists because the ORAS5 convergence term is a monthly climatology and
# is therefore identical every December. The mechanism that actually traps a
# ship is a synoptic wind event lasting days. Replaying the Akademik
# Shokalskiy makes the gap obvious: wind at the vessel went from about 3 m/s
# on 16-20 December to 9.8 on the 23rd and 11.4 on the 24th, the day it was
# beset, and the climatology cannot see any of that.
ICE_WIND_FACTOR = 0.02
ICE_WIND_TURNING_DEG = 25.0


def wind_driven_ice_convergence(u10: np.ndarray, v10: np.ndarray) -> np.ndarray:
    """Convergence of the wind-driven free-drift ice field, in 1/day.

    Positive means the wind is piling ice up. This is the synoptic term the
    monthly climatology cannot carry.

    The turning angle is applied as a left rotation, which is the Southern
    Hemisphere sense. Getting the handedness backwards would put the
    convergence maximum on the wrong side of a low and invert the answer
    along a coast, so the sign is asserted in the tests.
    """
    th = np.radians(ICE_WIND_TURNING_DEG)
    # Rotate the wind vector counter-clockwise (to its left) and scale.
    u_ice = ICE_WIND_FACTOR * (u10 * np.cos(th) - v10 * np.sin(th))
    v_ice = ICE_WIND_FACTOR * (u10 * np.sin(th) + v10 * np.cos(th))
    return ice_convergence_per_day(u_ice, v_ice)


def combined_convergence(u10: np.ndarray | None, v10: np.ndarray | None,
                         month: int) -> tuple[np.ndarray | None, str]:
    """Best available ice convergence, and a tag saying where it came from.

    Prefers the wind-driven synoptic term when a wind field is supplied,
    because that is the mechanism on besetment timescales, and falls back to
    the ORAS5 monthly climatology otherwise. The two are not summed: the
    ORAS5 monthly drift already contains the month's mean wind forcing, so
    adding a wind-derived term on top would double-count it.
    """
    if u10 is not None and v10 is not None:
        return (wind_driven_ice_convergence(np.nan_to_num(u10),
                                            np.nan_to_num(v10)),
                "era5-wind-driven")
    clim = convergence_for_month(month)
    return clim, ("oras5-monthly-climatology" if clim is not None else "unavailable")


# ---------------------------------------------- wind-driven compaction ---
# Air density and the air-ice drag coefficient, both standard published
# values, and Hibler's (1979) concentration-hardening constant.
RHO_AIR = 1.28
CD_AIR_ICE = 1.3e-3
HIBLER_C = 20.0


def compaction_potential(u10: np.ndarray, v10: np.ndarray,
                         sic: np.ndarray) -> np.ndarray:
    """Wind stress weighted by ice strength. Pa, effectively.

    Why this and not the divergence of the wind-driven drift. Divergence is
    the right operator for free drift, and it is the wrong one here: a strong
    uniform wind has zero divergence, and replaying the Shokalskiy the
    divergence came out *negative* on the day of peak wind. Compact pack does
    not drift freely. It resists, and the wind stress is absorbed as internal
    compaction against the coast, against grounded bergs, and against the
    pack's own strength.

    Hibler's rheology makes ice strength rise steeply with concentration as
    exp(-C(1-A)), so:

        compaction = rho_a * Cd * |U|^2 * exp(-C (1 - A))

    Honest note on what carries the signal. Inside the pack, concentration
    varies little day to day, so the temporal signal here is essentially wind
    stress. The strength factor earns its place at the other end: in open
    water it falls to around 1e-9 and suppresses the indicator entirely,
    which is what stops this being a bare "windy day" detector at sea.
    """
    speed2 = np.asarray(u10, dtype=float) ** 2 + np.asarray(v10, dtype=float) ** 2
    a = np.clip(np.nan_to_num(np.asarray(sic, dtype=float)), 0.0, 1.0)
    return (RHO_AIR * CD_AIR_ICE * speed2
            * np.exp(-HIBLER_C * (1.0 - a))).astype(np.float32)


def fit_compaction_threshold(store, sample_days: int = 60,
                             percentile: float = 90.0,
                             seed: int = 20260101) -> float:
    """Climatological percentile of compaction over ice-covered cells.

    Derived from the record, not from the Shokalskiy event. Fitting a
    threshold against a single labelled event is not validation, it is
    curve-fitting to n = 1.
    """
    rng = np.random.default_rng(seed)
    if len(store) == 0:
        return 1e-4
    days = rng.choice(len(store), size=min(sample_days, len(store)), replace=False)
    vals = []
    for t in days:
        a = store.sic(int(t))
        u = store.forcing("u10", int(t))
        v = store.forcing("v10", int(t))
        cp = compaction_potential(u, v, a)
        m = np.isfinite(cp) & (a >= 0.15)
        if m.any():
            vals.append(cp[m])
    if not vals:
        return 1e-4
    thr = float(np.percentile(np.concatenate(vals), percentile))
    log.info("Compaction threshold (p%.0f over ice-covered cells): %.3e",
             percentile, thr)
    return thr


def convergence_for_month(month: int) -> np.ndarray | None:
    """Cached ORAS5 ice convergence for a calendar month, or None.

    Cells with little or no ice come back NaN, not 0.0. Zeroing them would
    report "no convergence measured here" as "measured, and it is zero",
    which is a different and misleading statement: open water has no ice
    drift field to converge.
    """
    from polaris.data.sources import oras5

    ice = oras5.get_seaice()
    if ice is None:
        return None
    u, v = ice.drift(month)
    conv = ice_convergence_per_day(np.nan_to_num(u), np.nan_to_num(v))

    conc = ice.conc[int(np.clip(month, 1, 12)) - 1]
    no_ice = ~(np.isfinite(conc) & (conc >= CONVERGENCE_MIN_CONCENTRATION))
    conv = conv.astype(np.float32).copy()
    conv[no_ice] = np.nan
    return conv


# ------------------------------------------------------------- criterion ---
@dataclass(frozen=True)
class CriterionParts:
    """The individual conditions, kept separate so a warning can be explained."""

    sic_at_vessel: float
    local_mean: float
    open_fraction: float
    escape_sic: float
    convergence_per_day: float | None
    confined: bool
    no_exit: bool
    closing: bool
    local_mean_now: float | None = None
    change: float | None = None
    closing_fast: bool = False
    compaction: float | None = None
    compacting: bool = False

    @property
    def tripped(self) -> bool:
        """Besetment conditions, matching the deterministic detector exactly.

        Two triggers, OR-ed:

          * **confining**, the pack is concentrated AND there is no corridor,
          * **closing fast**, concentration is rising sharply from an already
            non-trivial level.

        The second matters more than it looks. At 25 km passive-microwave
        resolution the Shokalskiy entrapment never produced a high large-area
        mean; it was a small-area state and a fast change. A test built only
        on the absolute level misses it, which is exactly what happened when
        this module briefly had its own stricter thresholds.

        Ice convergence is an aggravating factor rather than a third gate: a
        vessel already enclosed with no corridor is in trouble whether or not
        the pack is still tightening.
        """
        return ((self.confined and self.no_exit)
                or self.closing_fast
                or (self.confined and self.compacting))

    def as_dict(self) -> dict:
        return {
            "sic_at_vessel": round(self.sic_at_vessel, 3),
            "local_mean": round(self.local_mean, 3),
            "open_fraction": round(self.open_fraction, 3),
            "escape_sic_used": round(self.escape_sic, 3),
            "convergence_per_day": (round(self.convergence_per_day, 4)
                                    if self.convergence_per_day is not None else None),
            "local_mean_now": (round(self.local_mean_now, 3)
                               if self.local_mean_now is not None else None),
            "change": round(self.change, 3) if self.change is not None else None,
            "confined": self.confined,
            "no_exit": self.no_exit,
            "closing_fast": self.closing_fast,
            "closing": self.closing,
            "compaction": (round(self.compaction, 6)
                           if self.compaction is not None else None),
            "compacting": self.compacting,
            "tripped": self.tripped,
        }


def evaluate_criterion(sic: np.ndarray, lat: float, lon: float,
                       convergence: np.ndarray | None = None,
                       radius_cells: int = NEIGHBOURHOOD_CELLS,
                       escape_sic: float = ESCAPE_SIC,
                       sic_now: np.ndarray | None = None,
                       compaction: np.ndarray | None = None,
                       compaction_threshold: float | None = None
                       ) -> CriterionParts:
    """Apply the entrapment test at one position on one concentration field.

    `escape_sic` is the concentration a vessel can still push through, so it
    sets what counts as a way out. It is vessel-specific in reality: a PC5
    icebreaker treats 0.8 cover as navigable where a light-ice hull does not,
    and the same ice field is therefore a trap for one and not the other.
    Callers pass `VesselProfile.max_sic`; the default is the class-agnostic
    value the deterministic detector has always used.
    """
    grid = get_grid()
    r, c = (int(v) for v in grid.lonlat_to_rowcol(lon, lat))
    r0, r1 = max(r - radius_cells, 0), min(r + radius_cells + 1, grid.ny)
    c0, c1 = max(c - radius_cells, 0), min(c + radius_cells + 1, grid.nx)

    box = np.nan_to_num(sic[r0:r1, c0:c1], nan=1.0)
    at_vessel = float(np.nan_to_num(sic[min(r, grid.ny - 1),
                                        min(c, grid.nx - 1)], nan=1.0))
    local_mean = float(box.mean()) if box.size else 1.0
    open_fraction = float((box < escape_sic).mean()) if box.size else 0.0

    conv = None
    if convergence is not None:
        patch = convergence[r0:r1, c0:c1]
        finite = patch[np.isfinite(patch)]
        conv = float(finite.mean()) if finite.size else None

    mean_now = change = None
    closing_fast = False
    if sic_now is not None:
        box_now = np.nan_to_num(sic_now[r0:r1, c0:c1], nan=1.0)
        if box_now.size:
            mean_now = float(box_now.mean())
            change = local_mean - mean_now
            closing_fast = (change >= CLOSING_RATE
                            and local_mean >= CLOSING_FLOOR)

    comp = None
    compacting = False
    if compaction is not None:
        patch = compaction[r0:r1, c0:c1]
        fin = patch[np.isfinite(patch)]
        if fin.size:
            comp = float(fin.mean())
            if compaction_threshold is not None:
                compacting = comp >= compaction_threshold

    return CriterionParts(
        sic_at_vessel=at_vessel,
        local_mean=local_mean,
        open_fraction=open_fraction,
        escape_sic=float(escape_sic),
        convergence_per_day=conv,
        confined=local_mean >= BESET_CONCENTRATION,
        no_exit=open_fraction <= BESET_OPEN_FRACTION,
        closing=(conv is not None and conv >= CONVERGENCE_THRESHOLD_PER_DAY),
        local_mean_now=mean_now, change=change, closing_fast=closing_fast,
        compaction=comp, compacting=compacting,
    )


# -------------------------------------------------------------- posterior ---
@dataclass(frozen=True)
class BesetmentPosterior:
    """Beta posterior over P(besetment conditions)."""

    alpha: float
    beta: float
    n_members: int
    n_tripped: int
    prior_alpha: float
    prior_beta: float
    parts: CriterionParts | None = None
    spread_inflation: float = 1.0
    compaction_threshold: float | None = None

    @property
    def mean(self) -> float:
        return float(self.alpha / (self.alpha + self.beta))

    def interval(self, level: float = 0.90) -> tuple[float, float]:
        """Equal-tailed credible interval."""
        from scipy import stats

        lo = (1.0 - level) / 2.0
        d = stats.beta(self.alpha, self.beta)
        return float(d.ppf(lo)), float(d.ppf(1.0 - lo))

    def as_dict(self) -> dict:
        lo, hi = self.interval(0.90)
        return {
            "quantity": "P(besetment conditions)",
            "not_a_claim_about": "the probability that a vessel is beset",
            "probability": round(self.mean, 4),
            "credible_interval_90": [round(lo, 4), round(hi, 4)],
            "members_tripped": f"{self.n_tripped}/{self.n_members}",
            "prior": {"alpha": round(self.prior_alpha, 3),
                      "beta": round(self.prior_beta, 3),
                      "source": "climatological base rate of the criterion"},
            "ensemble_spread_inflation": round(self.spread_inflation, 2),
            "criterion": self.parts.as_dict() if self.parts else None,
            "compaction": self._compaction_block(),
        }

    def _compaction_block(self) -> dict | None:
        """The synoptic half of the answer, reported separately and on purpose.

        P(conditions) says whether this is a place where besetment can happen.
        It is persistent and stays high across the whole pack, which is
        correct and also means it carries no timing information.

        Compaction says whether the ice is being pressed *now*. That is where
        the timing lives: wind stress weighted by ice strength rose to 9x its
        quiet-period value the day before the Shokalskiy was beset, while the
        condition probability stayed flat.

        Folding this into the probability does not work. The criterion is
        binary per ensemble member and already trips on most pack days, so a
        further OR term cannot raise a saturated count. The two quantities
        answer different questions and are reported as two numbers.
        """
        if self.parts is None or self.parts.compaction is None:
            return None
        thr = self.compaction_threshold
        return {
            "value": round(self.parts.compaction, 6),
            "climatological_p90": round(thr, 6) if thr else None,
            "ratio_to_p90": (round(self.parts.compaction / thr, 2)
                             if thr else None),
            "exceeds_climatology": bool(self.parts.compacting),
            "means": ("wind stress weighted by ice strength; the synoptic "
                      "driver of besetment, which the condition probability "
                      "cannot express"),
        }


def escape_sic_for_vessel(max_sic: float) -> float:
    """Concentration this hull can still make way through.

    The detector's class-agnostic 0.30 is calibrated for a light ice-
    strengthened vessel, which is roughly `max_sic` 0.55, so the class scaling
    is anchored there. A hull rated to 0.95 gets about 0.52. Using `max_sic`
    directly would be wrong: that is the absolute limit beyond which the hull
    cannot transit at all, not the level at which it still has steerage.
    """
    reference = 0.55
    return float(np.clip(ESCAPE_SIC * (float(max_sic) / reference),
                         0.15, 0.80))


def beta_prior_from_rate(rate: float, strength: float = PRIOR_STRENGTH
                         ) -> tuple[float, float]:
    """Beta(a, b) with mean `rate` and total pseudo-count `strength`."""
    r = float(np.clip(rate, 1e-4, 1.0 - 1e-4))
    return max(r * strength, 1e-3), max((1.0 - r) * strength, 1e-3)


def fit_condition_prior(store, sample_days: int = 120, sample_points: int = 400,
                        seed: int = 20260101,
                        escape_sic: float = ESCAPE_SIC) -> float:
    """Climatological frequency of the besetment criterion over the record.

    Sampled over observed concentration fields at random navigable positions.
    This is the base rate the Beta prior is centred on, so the prior reflects
    how often these conditions actually occur rather than an opinion about it.
    """
    rng = np.random.default_rng(seed)
    grid = get_grid()
    lat, lon = grid.lat_lon
    ocean = (~store.land_mask) & store.valid_mask
    rows, cols = np.nonzero(ocean)
    if len(rows) == 0 or len(store) == 0:
        return 0.05

    n_days = min(sample_days, len(store))
    day_idx = rng.choice(len(store), size=n_days, replace=False)
    pick = rng.choice(len(rows), size=min(sample_points, len(rows)), replace=False)

    trips = 0
    total = 0
    for t in day_idx:
        sic = store.sic(int(t))
        for j in pick[:: max(1, len(pick) // 40)]:
            parts = evaluate_criterion(sic, float(lat[rows[j], cols[j]]),
                                       float(lon[rows[j], cols[j]]),
                                       escape_sic=escape_sic)
            trips += int(parts.tripped)
            total += 1
    rate = trips / max(total, 1)
    log.info("Besetment criterion base rate: %.3f (%d/%d sampled cells)",
             rate, trips, total)
    return float(rate)


# ------------------------------------------------------------- main entry ---
def besetment_posterior(
    members: np.ndarray,
    lat: float,
    lon: float,
    base_rate: float,
    convergence: np.ndarray | None = None,
    spread_inflation: float = 1.0,
    ensemble_mean: np.ndarray | None = None,
    escape_sic: float = ESCAPE_SIC,
    sic_now: np.ndarray | None = None,
    compaction: np.ndarray | None = None,
    compaction_threshold: float | None = None,
) -> BesetmentPosterior:
    """P(besetment conditions) at one position from an ensemble of SIC fields.

    `members` is (n_members, ny, nx) for a single lead day. Deviations from the
    mean are inflated by `spread_inflation` first, because a 3-seed ensemble
    that differs only by initialisation is about nine times too confident
    against measured forecast error.
    """
    members = np.atleast_3d(np.asarray(members, dtype=np.float32))
    if members.ndim != 3:
        raise ValueError(f"members must be (n, ny, nx), got {members.shape}")

    mean = ensemble_mean if ensemble_mean is not None else members.mean(axis=0)
    if spread_inflation != 1.0:
        members = np.clip(mean + spread_inflation * (members - mean), 0.0, 1.0)

    votes = [evaluate_criterion(m, lat, lon, convergence, escape_sic=escape_sic,
                                sic_now=sic_now, compaction=compaction,
                                compaction_threshold=compaction_threshold)
             for m in members]
    k = sum(v.tripped for v in votes)
    n = len(votes)

    a0, b0 = beta_prior_from_rate(base_rate)
    mean_parts = evaluate_criterion(mean, lat, lon, convergence,
                                    escape_sic=escape_sic, sic_now=sic_now,
                                    compaction=compaction,
                                    compaction_threshold=compaction_threshold)

    return BesetmentPosterior(
        alpha=a0 + k, beta=b0 + (n - k), n_members=n, n_tripped=int(k),
        prior_alpha=a0, prior_beta=b0, parts=mean_parts,
        spread_inflation=float(spread_inflation),
        compaction_threshold=compaction_threshold,
    )


def spread_inflation_for_lead(lead_day: int,
                              table: dict[int, float] | None = None) -> float:
    """Measured RMSE-to-spread ratio for a lead day.

    Defaults are the values measured on the held-out split; pass `table` to
    override with a freshly evaluated set.
    """
    default = {1: 8.9, 2: 9.5, 3: 9.8, 4: 9.9, 5: 10.1, 6: 9.7, 7: 9.1}
    table = table or default
    if not table:
        return 1.0
    return float(table.get(int(lead_day), table[max(table)]))
