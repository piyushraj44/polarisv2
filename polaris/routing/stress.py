"""Probabilistic route stress test: the chance a drifting berg meets the ship.

The conflict engine reports each berg's closest approach against its 90%
circle. This asks the question the circle only bounds: across the berg's
particle cloud, what fraction of the positions it may take would bring it
within its own half-length plus the standoff of the SHIP - at the same time,
not merely of the line on the chart?

Method
------
For each drifting berg near the corridor, the drift model's particle filter
(`polaris.ml.drift.bayes.forecast_posterior`, called unchanged, with the
same inputs and seed the served posterior uses) gives 500 particles per day
from the berg's last fix. Particles keep their identity from day to day
(the filter only resamples on an observation, and none is fed here), so each
particle is a track and is interpolated to the hour the ship passes each
point of the route, sampled every `STEP_KM`. A particle conflicts when its
closest approach to the ship, in space and time, is under the berg's
half-length plus the standoff. The berg's fragility is the conflicting
share of the cloud; the route's is the largest over its bergs.

Two corrections, both from what was measured:

  * The buffer is half-length + standoff, NOT + r90. The particles are the
    position uncertainty; adding the 90% radius as well would count it twice.
  * The filter's own cloud is too narrow for moving bergs (its 90% circle
    held 85.4% of held-out outcomes), so each day's cloud is spread about its
    mean by the conformal factor the circles use - widen-only, as there.

Grounded bergs contribute nothing: they are not drifting, and the keep-out
ring already holds them. They are listed, not sampled.

The result is a probability over the drift forecast's uncertainty, not a
probability of collision: it has no model of the ship's own position error or
of how a navigator would respond, and it says so.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from datetime import date

import numpy as np

from polaris.config import settings
from polaris.grid import EARTH_RADIUS_KM, haversine_km
from polaris.logging_conf import get_logger
from polaris.routing import conflicts as cf

log = get_logger(__name__)

FRAGILITY_ALERT = 0.15        # the spec's threshold for a replan
STEP_KM = 5.0                 # route sampling for the space-time approach
SCREEN_KM = cf.SCREEN_KM
MAX_BERGS = 8

_LOCK = threading.Lock()
_CLOUDS_MAX = 256
# Bump when the on-disk layout below changes.
_DISK_FORMAT = "cloud-npz-v1"


def _clouds_for(service) -> OrderedDict:
    memo = getattr(service, "_stress_clouds", None)
    if memo is None:
        memo = OrderedDict()
        try:
            setattr(service, "_stress_clouds", memo)
        except AttributeError:
            return OrderedDict()
    return memo


def _flights_for(service) -> dict:
    flights = getattr(service, "_stress_cloud_flights", None)
    if flights is None:
        flights = {}
        try:
            setattr(service, "_stress_cloud_flights", flights)
        except AttributeError:
            pass
    return flights


def _disk_path(service, key: tuple, inputs: tuple):
    """Where a computed cloud is kept, or None when there is nowhere to keep it.

    The folder is named for what every cloud depends on beyond its own
    inputs: the drift model and the data range (as for the berg-forecast
    memo), the build of the data store (its manifest), and whether the
    ocean-current reanalysis is there. The file is named for the inputs
    themselves: the anchor fix, the berg's size, its drift history and the
    horizon. A cloud is therefore only ever read back for the call that
    produced it.
    """
    import hashlib

    if not settings.cloud_cache_on_disk:
        return None
    folder = _disk_folder(service)
    digest = hashlib.sha1(repr(inputs).encode()).hexdigest()[:16]
    bid, departure, horizon = key
    return (settings.data_dir / "cache" / "clouds" / folder
            / f"{bid}_{departure.isoformat()}_{horizon}_{digest}.npz")


def _disk_folder(service) -> str:
    cached = getattr(service, "_cloud_folder", None)
    if cached:
        return cached
    import hashlib
    import json

    from polaris.data.preprocess import MANIFEST
    from polaris.data.sources import oras5

    try:
        manifest = hashlib.sha1((service.store.dir / MANIFEST).read_bytes()).hexdigest()
    except Exception:                                  # pragma: no cover - no manifest
        manifest = None
    sig = json.dumps([_DISK_FORMAT, cf._memo_signature(service), manifest,
                      bool(oras5.is_available())], sort_keys=True, default=str)
    folder = hashlib.sha1(sig.encode()).hexdigest()[:12]
    try:
        setattr(service, "_cloud_folder", folder)
    except AttributeError:
        pass
    return folder


def _load_cloud(path):
    """The Posterior list saved at `path`, exactly as it was computed."""
    from datetime import date as _date

    from polaris.ml.drift.bayes import Posterior

    with np.load(path, allow_pickle=False) as z:
        return [Posterior(lat=z["lat"][k].copy(), lon=z["lon"][k].copy(),
                          weight=z["weight"][k].copy(),
                          when=_date.fromisoformat(str(z["when"][k])),
                          lead_day=int(z["lead_day"][k]),
                          n_effective=float(z["n_effective"][k]),
                          resampled=bool(z["resampled"][k]),
                          observed=bool(z["observed"][k]))
                for k in range(len(z["lead_day"]))]


def _save_cloud(path, posts) -> None:
    """Keep a computed cloud. A failure here only costs the next caller the
    computation; it is never an error."""
    import os

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
        np.savez(tmp,
                 lat=np.stack([p.lat for p in posts]),
                 lon=np.stack([p.lon for p in posts]),
                 weight=np.stack([p.weight for p in posts]),
                 when=np.array([p.when.isoformat() for p in posts]),
                 lead_day=np.array([p.lead_day for p in posts]),
                 n_effective=np.array([p.n_effective for p in posts], dtype=float),
                 resampled=np.array([p.resampled for p in posts]),
                 observed=np.array([p.observed for p in posts]))
        os.replace(tmp, path)
    except Exception as exc:                          # pragma: no cover - disk
        log.debug("Could not keep the particle cloud at %s: %s", path, exc)
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def berg_cloud(service, berg_id: str, departure: date, horizon_days: int = 7):
    """(daily particle clouds from the anchor fix, days from anchor to departure).

    The same call `InferenceService.iceberg_posterior(start_date=departure,
    assimilate=False)` makes, over the same horizon `conflicts` asks for, so
    the cloud is the one behind the served radii: `conflicts` takes the
    radii from this cloud rather than run the filter a second time. None if
    unavailable.

    The filter costs one to two seconds per berg and day, so a cloud is
    computed once: concurrent callers share one computation, and the result
    is kept in memory and on disk (`_disk_path`), from where it is read back
    unchanged.
    """
    key = (berg_id.upper(), departure, int(horizon_days))
    with _LOCK:
        memo = _clouds_for(service)      # created under the lock, once
        hit = memo.get(key)
        if hit is not None:
            memo.move_to_end(key)
            return hit
        flights = _flights_for(service)
        flight = flights.get(key)
        owner = flight is None
        if owner:
            flight = flights[key] = threading.Event()
    if not owner:
        flight.wait()
        with _LOCK:
            hit = memo.get(key)
        if hit is not None:
            return hit
        # The owner found nothing or failed; try here.
    try:
        return _compute_cloud(service, memo, key, berg_id, departure, horizon_days)
    finally:
        if owner:
            with _LOCK:
                _flights_for(service).pop(key, None)
            flight.set()


def _compute_cloud(service, memo, key, berg_id, departure, horizon_days):
    try:
        from sqlalchemy import select

        from polaris.db.base import session_scope
        from polaris.db.models import Iceberg, IcebergFix
        from polaris.ml.drift.bayes import DEFAULT_PARTICLES, forecast_posterior
        from polaris.ml.drift.physics import BergGeometry
        from polaris.services.inference import _history_from_fixes

        service._load_drift()
        if service._drift_noise is None or service._drift_bundle is None:
            return None
        with session_scope() as db:
            berg = db.scalar(select(Iceberg).where(Iceberg.iceberg_id == berg_id.upper()))
            if berg is None:
                return None
            fixes = db.scalars(
                select(IcebergFix)
                .where(IcebergFix.iceberg_pk == berg.id,
                       IcebergFix.is_prediction.is_(False),
                       IcebergFix.observed_at <= departure)
                .order_by(IcebergFix.observed_at)).all()
            if not fixes:
                return None
            dims = (berg.length_km, berg.width_km, berg.draft_m)
            geometry = BergGeometry.from_size(berg.length_km, berg.width_km,
                                              draft_m=berg.draft_m)
            anchor = fixes[-1]
            a_lat, a_lon, a_day = anchor.lat, anchor.lon, anchor.observed_at
            hist_u, hist_v = _history_from_fixes(fixes)
        gap = max(0, (departure - a_day).days)
        inputs = (a_lat, a_lon, a_day.isoformat(), dims, hist_u, hist_v,
                  horizon_days + gap, DEFAULT_PARTICLES)
        path = _disk_path(service, key, inputs)
        posts = None
        if path is not None and path.exists():
            try:
                posts = _load_cloud(path)
            except Exception as exc:                  # pragma: no cover - disk
                log.debug("Unreadable particle cloud %s: %s", path, exc)
        if posts is None:
            posts = forecast_posterior(
                service.store, service._drift_bundle, a_lat, a_lon, a_day, geometry,
                service._drift_noise, horizon_days=horizon_days + gap,
                n_particles=DEFAULT_PARTICLES, observations=None,
                hist_u=hist_u, hist_v=hist_v)
            if path is not None:
                _save_cloud(path, posts)
    except Exception as exc:
        log.debug("No particle cloud for %s from %s: %s", berg_id, departure, exc)
        return None
    value = (posts, gap)
    with _LOCK:
        memo[key] = value
        memo.move_to_end(key)
        while len(memo) > _CLOUDS_MAX:
            memo.popitem(last=False)
    return value


def widen(lat: np.ndarray, lon: np.ndarray, weight: np.ndarray, factor: float
          ) -> tuple[np.ndarray, np.ndarray]:
    """Spread a cloud about its weighted mean by `factor` (>= 1)."""
    if factor == 1.0:
        return lat, lon
    mlat = float(np.sum(weight * lat))
    dlon = ((lon - lon[0] + 180.0) % 360.0) - 180.0      # unwrap about one particle
    mlon = float(lon[0] + np.sum(weight * dlon))
    return (mlat + factor * (lat - mlat),
            ((mlon + factor * (lon[0] + dlon - mlon)) + 180.0) % 360.0 - 180.0)


def sample_route(segments: list[dict], t0_hours: float = 0.0
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Route points every STEP_KM or less, with the hour the ship is at each."""
    lats, lons, hours = [], [], []
    t = float(t0_hours)
    for i, s in enumerate(segments):
        km = float(s.get("distance_km") or 0.0)
        h = float(s.get("hours") or 0.0)
        n = max(1, int(np.ceil(km / STEP_KM)))
        f = np.arange(0 if i == 0 else 1, n + 1) / n
        a_lon, b_lon = float(s["from_lon"]), float(s["to_lon"])
        d = ((b_lon - a_lon + 180.0) % 360.0) - 180.0
        lats.extend(float(s["from_lat"]) + f * (float(s["to_lat"]) - float(s["from_lat"])))
        lons.extend(((a_lon + f * d + 180.0) % 360.0) - 180.0)
        hours.extend(t + f * h)
        t += h
    return np.asarray(lats), np.asarray(lons), np.asarray(hours)


# Route points probed first for an upper bound on every particle's closest
# approach, and the slack left for rounding when a point is ruled out.
PROBE_EVERY = 16
PRUNE_MARGIN_KM = 1.0


def _distances(cl_lat, cl_lon, lo, hi, frac, lats, lons) -> np.ndarray:
    """Ship-to-particle distances, km, at the given route points.

    Each particle is interpolated between days `lo` and `hi` to the hour the
    ship reaches each point. (points, particles)."""
    lat_lo, lat_hi = cl_lat[lo], cl_lat[hi]
    lon_lo, lon_hi = cl_lon[lo], cl_lon[hi]
    dlon = ((lon_hi - lon_lo + 180.0) % 360.0) - 180.0
    plat = lat_lo + frac * (lat_hi - lat_lo)
    plon = lon_lo + frac * dlon
    return haversine_km(lons[:, None], lats[:, None], plon, plat)


def _points_that_can_matter(cl_lat, cl_lon, lo, hi, frac, lats, lons) -> np.ndarray:
    """Indices of the route points that can hold any particle's closest approach.

    A point is ruled out only when it is provably further from every particle
    than some other point of the route already is, so the closest approach
    of every particle - and where it falls - comes out exactly as from the
    whole route:

      * `upper`: every particle's closest approach over a probe of the route
        (one point in PROBE_EVERY) bounds its true closest approach above.
      * for each day k, every particle lies within `reach[k]` of a centre:
        the cloud's radius about it that day, plus the longest interpolation
        step to day k + 1 (a straight line in latitude and longitude is no
        longer on the sphere than the hypotenuse of its two sides in radians).
      * by the triangle inequality a point is then at least
        d(point, centre) - reach from every particle at the hour the ship is
        there. Points further than `upper` plus a rounding margin are dropped.
    """
    n = lats.size
    if n <= 2 * PROBE_EVERY:
        return np.arange(n)
    probe = np.unique(np.r_[np.arange(0, n, PROBE_EVERY), n - 1])
    upper = float(_distances(cl_lat, cl_lon, lo[probe], hi[probe], frac[probe],
                             lats[probe], lons[probe]).min(axis=0).max())
    if not np.isfinite(upper):
        return np.arange(n)                  # nothing can be ruled out
    days = cl_lat.shape[0]
    c_lat = np.empty(days)
    c_lon = np.empty(days)
    reach = np.empty(days)
    for k in range(days):
        lat_k, lon_k = cl_lat[k], cl_lon[k]
        c_lat[k] = float(np.mean(lat_k))
        c_lon[k] = float(lon_k[0] + np.mean(((lon_k - lon_k[0] + 180.0) % 360.0) - 180.0))
        radius = float(np.max(haversine_km(c_lon[k], c_lat[k], lon_k, lat_k)))
        k2 = min(k + 1, days - 1)
        dlon = ((cl_lon[k2] - lon_k + 180.0) % 360.0) - 180.0
        step = float(np.max(np.sqrt(np.radians(cl_lat[k2] - lat_k) ** 2
                                    + np.radians(dlon) ** 2))) * EARTH_RADIUS_KM
        reach[k] = radius + step
    if not np.all(np.isfinite(reach)):
        return np.arange(n)
    lower = haversine_km(lons, lats, c_lon[lo], c_lat[lo]) - reach[lo]
    return np.flatnonzero(lower <= upper + PRUNE_MARGIN_KM)


def cloud_fraction(posts, gap_days: int, factors: list[float], half_length_km: float,
                   lats: np.ndarray, lons: np.ndarray, hours: np.ndarray
                   ) -> tuple[float, float, int]:
    """(share of the cloud meeting the ship, median closest approach in km,
    index of the route point where the meeting particles' approach centres,
    or -1 when none meet).

    `factors[k]` widens the cloud k days after the anchor. Each particle is
    interpolated between days to the hour the ship reaches each route point.
    Only the points that can hold a particle's closest approach are measured
    (`_points_that_can_matter`); the answer is the whole route's.
    """
    buffer = max(half_length_km, 0.0) + float(settings.iceberg_safety_buffer_km)
    clouds = [widen(p.lat, p.lon, p.weight, f) for p, f in zip(posts, factors)]
    weight = posts[0].weight
    last = len(clouds) - 1
    cl_lat = np.stack([c[0] for c in clouds])
    cl_lon = np.stack([c[1] for c in clouds])
    tau = np.clip(gap_days + hours / 24.0, 0.0, float(last))
    lo = np.floor(tau).astype(int)
    hi = np.minimum(lo + 1, last)
    frac = (tau - lo)[:, None]
    rows = _points_that_can_matter(cl_lat, cl_lon, lo, hi, frac, lats, lons)
    d = _distances(cl_lat, cl_lon, lo[rows], hi[rows], frac[rows], lats[rows], lons[rows])
    cpa = d.min(axis=0)
    meet = cpa < buffer
    share = float(np.sum(weight[meet]) / np.sum(weight))
    where = int(np.median(rows[d.argmin(axis=0)][meet])) if meet.any() else -1
    return share, float(np.median(cpa)), where


def route_stress(segments: list[dict], departure: date, bergs_now: list[dict], service,
                 horizon_days: int = 7, t0_hours: float = 0.0) -> dict:
    """The stress test for one route: fragility, robustness and the bergs behind it."""
    lats, lons, hours = sample_route(segments, t0_hours)
    out = {"method": ("Share of each drifting berg's particle cloud (500 particles, "
                      "widened by the conformal factor) whose closest approach to "
                      "the ship, in space and time, is under the berg's half-length "
                      "plus the standoff. Grounded bergs are held by the keep-out "
                      "ring and not sampled."),
           "buffer_rule": f"half-length + {settings.iceberg_safety_buffer_km:.0f} km standoff",
           "not_a_claim_about": "the probability of collision",
           "fragility": 0.0, "robustness": 1.0, "worst": None, "bergs": []}
    if lats.size == 0 or not bergs_now:
        return out
    near = []
    for b in bergs_now:
        if b.get("lat") is None or b.get("lon") is None:
            continue
        dmin = float(np.min(haversine_km(float(b["lon"]), float(b["lat"]), lons, lats)))
        if dmin <= SCREEN_KM:
            near.append((dmin, b))
    near.sort(key=lambda x: x[0])
    calib = cf._conformal_for(service)
    for _, b in near[:MAX_BERGS]:
        bid = b["iceberg_id"]
        p_free = cf.regime_p_free(service, bid, departure)
        half = max(float(b.get("length_km") or 0.0), 0.0) / 2.0
        row = {"iceberg_id": bid, "p_free": None if p_free is None else round(p_free, 3),
               "half_length_km": round(half, 2), "grounded": bool(p_free is not None and p_free < 0.5)}
        if row["grounded"]:
            out["bergs"].append({**row, "p": 0.0, "sampled": False})
            continue
        cloud = berg_cloud(service, bid, departure, horizon_days)
        if cloud is None:
            out["bergs"].append({**row, "p": None, "sampled": False})
            continue
        posts, gap = cloud
        factors = [1.0 if calib is None else
                   max(1.0, float(calib.factor(0.9, p_free, lead_day=max(k, 1))))
                   for k in range(len(posts))]
        p, median_cpa, where = cloud_fraction(posts, gap, factors, half, lats, lons, hours)
        out["bergs"].append({**row, "p": round(p, 4), "sampled": True,
                             "median_cpa_km": round(median_cpa, 1),
                             "at_hours": None if where < 0 else round(float(hours[where]), 2),
                             "lat": None if where < 0 else round(float(lats[where]), 4),
                             "lon": None if where < 0 else round(float(lons[where]), 4)})
    sampled = [r for r in out["bergs"] if r.get("p") is not None]
    if sampled:
        worst = max(sampled, key=lambda r: r["p"])
        out["fragility"] = worst["p"]
        out["robustness"] = round(1.0 - worst["p"], 4)
        out["worst"] = worst["iceberg_id"] if worst["p"] > 0 else None
    return out
