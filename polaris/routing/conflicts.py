"""Space-time conflicts between a planned passage and drifting icebergs.

A route is a line on a chart. A passage is a hull at a position at a time,
and an iceberg is somewhere else at that same time, with a position that is
only known to within a growing radius. Comparing the two in space alone
answers the wrong question: a berg sitting on your track is harmless if you
pass the spot two days before it arrives.

So this walks the route in TIME. Each waypoint carries the elapsed hours to
reach it from the vessel model, each berg carries a forecast track from the
hybrid drift model, and the two are interpolated onto a common clock. What
comes back is what a bridge team actually works in:

    CPA    closest point of approach, in km
    TCPA   time to that approach, in hours from departure

WHAT THE PROBABILITY MEANS, AND WHAT IT DOES NOT
------------------------------------------------
Each berg has credible radii from the particle filter: r50 and r90 contain
50% and 90% of its position posterior at that lead. Measured on held-out
tracks, the filter's own 90% circle held only 85% of moving bergs, so the r90
used here is widened by the drift model's conformal correction for its lead
(`radii_with_conformal`), which lifts that to 88%. The correction only ever
widens: a grounded berg's circle, which already held 99%, is kept as the
filter drew it, and r50 is the filter's own.

We report where the CPA falls against those radii, which is a statement we
can stand behind: "your track passes inside the 90% ring" means nine tenths
of the berg's probable positions are closer to its forecast point than your
track is. We deliberately do NOT convert that into a probability of
collision. That would need the berg's directional distribution, the hull's
own position error and a damage model, none of which this project has, and
inventing one would undo the point of calibrating the radii in the first
place.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, asdict
from datetime import date, timedelta

import numpy as np

from polaris.config import settings
from polaris.grid import haversine_km
from polaris.logging_conf import get_logger

log = get_logger(__name__)

# Bergs further than this from the corridor at departure cannot plausibly
# reach it inside a week: the fastest tracked Antarctic bergs make well under
# 40 km/day. Filtering here keeps the expensive per-berg rollout to the
# handful that matter instead of the whole catalogue.
SCREEN_KM = 450.0

# A berg is only worth reporting if it comes at least this close. Beyond it,
# the entry is noise on a bridge display.
REPORT_KM = 250.0


@dataclass
class Conflict:
    iceberg_id: str
    length_km: float
    width_km: float
    is_grounded: bool
    cpa_km: float
    tcpa_hours: float
    tcpa_date: str
    ship_lat: float
    ship_lon: float
    berg_lat: float
    berg_lon: float
    bearing_deg: float
    # Where the berg actually was at departure. The forecast track begins at
    # lead day 1, so without this a client has to substitute the day-1
    # position for T+0 and the berg starts the passage in the wrong place.
    anchor_lat: float
    anchor_lon: float
    r50_km: float | None
    r90_km: float | None
    # half-length + r90 + the configured standoff: the zone a route must not
    # enter, and the ring a chart should draw.
    safety_radius_km: float
    inside_r50: bool
    inside_r90: bool
    # Inside the safety zone, which is what the warning is actually about.
    # `inside_r90` remains the raw statistical statement, unchanged.
    inside_safety: bool
    severity: str
    note: str
    # The berg's forecast track and credible radii over the horizon. Carried
    # here so a client can animate the berg drifting and its uncertainty
    # growing without N+1 round trips per berg.
    track: list[dict]
    posterior: list[dict]

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in d.items()}



def _timeline(segments: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Route points with the elapsed hours at which the hull reaches each.

    Uses the per-segment durations the vessel model already produced, so the
    clock respects the fact that a hull crawls through heavy ice and runs in
    open water. A constant-speed assumption would put the vessel in the wrong
    place at the wrong time, which is the whole thing we are trying to avoid.
    """
    lats, lons, hours = [], [], []
    elapsed = 0.0
    for i, seg in enumerate(segments):
        if i == 0:
            lats.append(float(seg["from_lat"]))
            lons.append(float(seg["from_lon"]))
            hours.append(0.0)
        elapsed += float(seg.get("hours") or 0.0)
        lats.append(float(seg["to_lat"]))
        lons.append(float(seg["to_lon"]))
        hours.append(elapsed)
    return np.asarray(lats), np.asarray(lons), np.asarray(hours)


def _berg_at(track: list[dict], anchor_lat: float, anchor_lon: float,
             hours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a berg's forecast track onto the passage clock."""
    lead_h = [0.0] + [float(p["lead_day"]) * 24.0 for p in track]
    lat = [anchor_lat] + [float(p["lat"]) for p in track]
    lon = [anchor_lon] + [float(p["lon"]) for p in track]
    # Beyond the forecast horizon numpy holds the last value, which is the
    # honest behaviour: we have no opinion past the horizon, so the berg is
    # treated as staying where the model last put it and the conflict is
    # flagged with a horizon note by the caller.
    return (np.interp(hours, lead_h, lat), np.interp(hours, lead_h, lon))


def _radii_at(posterior: list[dict] | None, lead_hours: float
              ) -> tuple[float | None, float | None]:
    """Credible radii interpolated to the hour of closest approach."""
    if not posterior:
        return None, None
    lead_h = [float(r["lead_day"]) * 24.0 for r in posterior]
    r50 = [float(r["r50_km"]) for r in posterior]
    r90 = [float(r["r90_km"]) for r in posterior]
    return (float(np.interp(lead_hours, lead_h, r50)),
            float(np.interp(lead_hours, lead_h, r90)))


def _bearing(from_lat: float, from_lon: float,
             to_lat: float, to_lon: float) -> float:
    """Initial great-circle bearing in degrees true."""
    p1, p2 = np.radians(from_lat), np.radians(to_lat)
    dl = np.radians(to_lon - from_lon)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return float((np.degrees(np.arctan2(y, x)) + 360.0) % 360.0)


def _severity(cpa: float, r50: float | None, r90: float | None,
              half_length_km: float = 0.0,
              buffer_km: float | None = None) -> tuple[str, str]:
    """Severity of one approach, measured from the ICE rather than from a pin.

    Three quantities stack here and they mean different things:

      half_length   the berg itself. A 104 km tabular berg reaches 52 km from
                    the position the catalogue gives it, so a CPA of 40 km to
                    its centre is not a near miss, it is a collision.
      r50 / r90     where the berg's CENTRE probably is, calibrated.
      buffer        how much clear water the bridge wants on top. A
                    preference, so it is a setting, and it widens the warning
                    ring only.

    DANGER stays pinned to the measured 50% radius plus the berg's own
    footprint. It is not moved by a preference, because the whole point of
    the level is that it is not negotiable.
    """
    buffer_km = (settings.iceberg_safety_buffer_km
                 if buffer_km is None else buffer_km)
    hull = max(float(half_length_km), 0.0)

    if cpa < hull:
        return ("critical",
                "The track runs through the berg's own footprint. This is not "
                "a near miss.")
    if r50 is not None and cpa < hull + r50:
        return ("critical",
                "Track passes inside the 50% credible radius. More likely "
                "than not the ice is between you and where you think it is.")
    if r90 is not None and cpa < hull + r90 + buffer_km:
        return ("warning",
                f"Track passes within the {buffer_km:.0f} km standoff of this "
                f"berg's 90% credible radius. A diversion, or a re-observation "
                f"before this point, is warranted.")
    if r90 is not None and cpa < (hull + r90 + buffer_km) * 1.5:
        return ("caution",
                "Clears the standoff, but not by much. Worth watching for a "
                "revised fix.")
    return ("info", "Clears the forecast uncertainty comfortably.")


# How far back a berg's last fix may lie behind the departure day and still
# be placed on it. Matches the catalogue screen in `iceberg_positions_on`.
ANCHOR_LOOKBACK_DAYS = 10


# Least recently used entries go first when the memo is full. Emptying it
# wholesale, as it used to, made every caller recompute at once.
_FORECAST_MEMO_MAX = 16384
_FORECAST_LOCK = threading.Lock()


def _memo_for(service) -> dict:
    """The memo lives ON the service object.

    Keyed by `id(service)` in a module-level dict it would be wrong in a
    subtle way: a service that is garbage-collected frees its address, the
    next one can be allocated at the same address, and would be served the
    first one's forecasts. Test stubs are created and freed per test, so that
    is not hypothetical. An attribute cannot outlive its object.
    """
    memo = getattr(service, "_berg_forecast_memo", None)
    if memo is None:
        memo = OrderedDict()
        try:
            setattr(service, "_berg_forecast_memo", memo)
        except AttributeError:            # an object that refuses attributes
            return {}
    return memo


def _memo_signature(service) -> dict:
    """What a saved memo was computed from. A file whose signature differs
    (retrained drift model, different data range, a different radius rule)
    is ignored, not trusted."""
    try:
        service._load_drift()
    except Exception:                                   # pragma: no cover
        pass
    meta = getattr(service, "_drift_meta", None)
    store = service.store
    return {"drift_model": getattr(meta, "version", None),
            "store": [store.dates[0].isoformat(), store.dates[-1].isoformat()],
            "radii": RADII_RULE}


# The rule that turns the filter's radii into the ones served. Part of the
# memo signature, so a cache written under another rule is not reused.
RADII_RULE = "r90-conformal-widen-only-v1"


def _conformal_for(service):
    """The drift model's conformal radius correction, or None if it has none."""
    cached = getattr(service, "_berg_conformal", False)
    if cached is not False:
        return cached
    calib = None
    try:
        from polaris.ml import registry
        from polaris.ml.drift.bayes import ConformalCalibration

        meta = getattr(service, "_drift_meta", None)
        resolved = registry.resolve("drift_hybrid", getattr(meta, "version", None))
        if resolved is not None:
            calib = ConformalCalibration.load(resolved[0])
    except Exception as exc:                            # pragma: no cover
        log.warning("Conformal radii unavailable: %s", exc)
    try:
        setattr(service, "_berg_conformal", calib)
    except AttributeError:
        pass
    return calib


def monotone_r90(rows: list[dict]) -> list[dict]:
    """r90 that never shrinks from one forecast day to the next.

    The conformal factors are fitted per lead day and are largest on day 1,
    so a widened circle could otherwise be drawn smaller on day 2 than on
    day 1, with no new sighting to justify it. A running maximum over the
    forecast days keeps the circle growing; it only ever widens, so the
    verified coverage is a floor. Applied where radii are read, never stored.
    """
    out, top = [], None
    for r in sorted(rows, key=lambda x: float(x.get("lead_day") or 0)):
        v = r.get("r90_km")
        if v is None or float(r.get("lead_day") or 0) < 1:
            out.append(r)
            continue
        top = float(v) if top is None else max(top, float(v))
        out.append(r if top == float(v) else {**r, "r90_km": top})
    return out


def _grounding_for(service):
    """The drift model's grounding gate (HMM), or None."""
    cached = getattr(service, "_berg_grounding", False)
    if cached is not False:
        return cached
    hmm = None
    try:
        from polaris.ml import registry
        from polaris.ml.drift.grounding import GroundingHMM

        meta = getattr(service, "_drift_meta", None)
        resolved = registry.resolve("drift_hybrid", getattr(meta, "version", None))
        if resolved is not None:
            hmm = GroundingHMM.load(resolved[0])
    except Exception as exc:                            # pragma: no cover
        log.warning("Grounding gate unavailable: %s", exc)
    try:
        setattr(service, "_berg_grounding", hmm)
    except AttributeError:
        pass
    return hmm


def regime_p_free(service, berg_id: str, day: date) -> float | None:
    """P(the berg is free to drift) at `day`, as the conformal factors were fitted.

    The grounding gate's forward filter over the berg's own daily speeds from
    its observed fixes up to `day` - the regime `scripts.evaluate_posterior`
    split the held-out windows by. None when there is no gate or no history,
    which the calibration treats as mobile: the circle is then widened.

    Kept per (berg, day) on the service: the fixes up to a day do not change,
    and the stress test and the berg circles ask at every voyage check.
    """
    hmm = _grounding_for(service)
    if hmm is None:
        return None
    memo = getattr(service, "_regime_memo", None)
    if memo is None:
        memo = {}
        try:
            setattr(service, "_regime_memo", memo)
        except AttributeError:
            pass
    key = (berg_id.upper(), day)
    if key in memo:
        return memo[key]
    value = _regime_p_free(hmm, berg_id, day)
    if value is not _FAILED:
        memo[key] = value
        return value
    return None


_FAILED = object()


def _regime_p_free(hmm, berg_id: str, day: date):
    try:
        from sqlalchemy import select

        from polaris.db.base import session_scope
        from polaris.db.models import Iceberg, IcebergFix
        from polaris.services.inference import _history_from_fixes

        with session_scope() as db:
            berg = db.scalar(select(Iceberg).where(Iceberg.iceberg_id == berg_id.upper()))
            if berg is None:
                return None
            fixes = db.scalars(
                select(IcebergFix)
                .where(IcebergFix.iceberg_pk == berg.id,
                       IcebergFix.is_prediction.is_(False),
                       IcebergFix.observed_at <= day)
                .order_by(IcebergFix.observed_at)).all()
            hist_u, hist_v = _history_from_fixes(fixes)
    except Exception as exc:                            # pragma: no cover
        log.debug("No regime for %s on %s: %s", berg_id, day, exc)
        return _FAILED
    speeds = [float(np.hypot(u, v)) for u, v in zip(hist_u, hist_v)]
    if not speeds:
        return None
    return float(hmm.p_free_now(speeds))


def radii_with_conformal(rows: list[dict], p_free: float | None, calib) -> list[dict]:
    """The filter's posterior rows with r90 widened by the conformal factor.

    `rows` carry the filter's own `lead_day` (days from its anchor fix), which
    is what the factors are fitted per. The factor is the verified 90% one for
    the berg's regime; it is applied only where it is above 1, so a circle is
    never drawn smaller than the filter's own. r50 is left as the filter's,
    and so is the fix itself (lead 0): the factors are fitted for forecast
    days, and the fix is an observation.
    """
    if calib is None:
        return [{**r, "r90_raw_km": r.get("r90_km")} for r in rows]
    out = []
    for r in rows:
        lead = int(r.get("lead_day") or 0)
        f = 1.0 if lead < 1 else max(1.0, float(calib.factor(0.9, p_free, lead_day=lead)))
        raw = r.get("r90_km")
        out.append({**r, "r90_raw_km": raw,
                    "r90_km": None if raw is None else float(raw) * f,
                    "r90_factor": round(f, 4)})
    return out


def _memo_file():
    from polaris.config import settings
    return settings.data_dir / "cache" / "berg_forecasts.json"


def save_forecast_memo(service, path=None) -> int:
    """Write the berg-forecast memo to disk. Returns the entries written.

    The particle filter behind each posterior costs one to two seconds per
    berg per day, and a voyage re-issues its forecast every simulated day.
    Precomputing the demonstration days once (scripts.warm_demo) and loading
    them at startup is what keeps a played-back voyage from pausing at every
    day boundary. The values are exactly what the function computed.
    """
    import json

    path = path or _memo_file()
    memo = _memo_for(service)
    with _FORECAST_LOCK:
        items = list(memo.items())
    entries = {f"{bid}|{day.isoformat()}|{horizon}|{int(bool(post))}": value
               for (bid, day, horizon, post), value in items}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"signature": _memo_signature(service),
                               "entries": entries}, default=float))
    tmp.replace(path)
    return len(entries)


def load_forecast_memo(service, path=None) -> int:
    """Load a saved berg-forecast memo if it matches this service's model and
    data. Returns the entries loaded (0 if absent or stale)."""
    import json

    path = path or _memo_file()
    if not path.exists():
        return 0
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        log.warning("Ignoring unreadable berg-forecast cache %s: %s", path, exc)
        return 0
    if data.get("signature") != _memo_signature(service):
        log.warning("Ignoring berg-forecast cache %s: built for a different "
                    "model or data range.", path)
        return 0
    memo = _memo_for(service)
    loaded = 0
    with _FORECAST_LOCK:
        for k, (track, posterior) in data.get("entries", {}).items():
            bid, day, horizon, post = k.rsplit("|", 3)
            key = (bid, date.fromisoformat(day), int(horizon), bool(int(post)))
            if key not in memo:
                memo[key] = (track, posterior)
                loaded += 1
    return loaded


def berg_forecast_since(service, berg_id: str, departure: date,
                        horizon_days: int = 7,
                        with_posterior: bool = True) -> tuple[list[dict], list[dict]]:
    """A berg's forecast track and credible radii, dated from DEPARTURE.

    The drift model forecasts from a berg's most recent fix. Asked without a
    date it uses the most recent fix in the whole archive, which for a
    historical departure can be months later than the voyage: the conflict
    check then paired the berg's position on the departure day with a track
    from another season entirely. So the forecast is anchored on the
    departure day, and each lead is re-expressed as whole days AFTER
    DEPARTURE - which is what every consumer of `lead_day` (the conflict
    clock, the avoidance envelope, the console's drifting berg) already
    assumed it meant.

    The posterior is run WITHOUT look-ahead assimilation. Anchored on the
    departure day, assimilation would fold in fixes observed after departure:
    information no navigator could have had when the plan was made. The model
    and its outputs are unchanged; only what is asked of them is.

    The track is rolled out far enough to cover any gap between the berg's
    last fix and departure; the posterior - a particle filter, and the
    expensive half - is then run for exactly that gap plus the horizon.

    Results are memoised per (berg, departure, horizon): the forecast issued
    for a day does not change, and the conflict endpoint, the avoidance
    planner and every voyage monitor departing that day all ask for it.
    """
    memo = _memo_for(service)
    key = (berg_id, departure, horizon_days, with_posterior)
    # Single flight: when several callers (a request, the warm-up worker)
    # want the same forecast, one computes it and the others wait for it.
    with _FORECAST_LOCK:
        hit = memo.get(key)
        if hit is not None:
            memo.move_to_end(key)
            return hit[0], monotone_r90(hit[1])
        flights = _flights_for(service)
        flight = flights.get(key)
        owner = flight is None
        if owner:
            flight = flights[key] = threading.Event()
    if not owner:
        flight.wait()
        with _FORECAST_LOCK:
            hit = memo.get(key)
        if hit is not None:
            return hit[0], monotone_r90(hit[1])
        # The owner failed outright; compute it here instead.
    try:
        track, posterior = _compute_forecast(service, memo, key, berg_id, departure,
                                             horizon_days, with_posterior)
        return track, monotone_r90(posterior)
    finally:
        if owner:
            with _FORECAST_LOCK:
                _flights_for(service).pop(key, None)
            flight.set()


def _flights_for(service) -> dict:
    flights = getattr(service, "_berg_forecast_flights", None)
    if flights is None:
        flights = {}
        try:
            setattr(service, "_berg_forecast_flights", flights)
        except AttributeError:
            pass
    return flights


def _compute_forecast(service, memo, key, berg_id, departure, horizon_days,
                      with_posterior):

    def _rebase(rows: list[dict]) -> list[dict]:
        out = []
        for row in rows:
            when = row.get("date")
            if when is None:
                continue
            days = (date.fromisoformat(str(when)[:10]) - departure).days
            if 1 <= days <= horizon_days:
                out.append({**row, "lead_day": days})
        return out

    gap = ANCHOR_LOOKBACK_DAYS
    try:
        result = service.predict_iceberg_track(
            berg_id, start_date=departure,
            horizon_days=horizon_days + ANCHOR_LOOKBACK_DAYS)
        track = _rebase(result.get("predictions", []))
        anchor = (result.get("anchor") or {}).get("date")
        if anchor:
            gap = max(0, (departure - date.fromisoformat(str(anchor)[:10])).days)
    except Exception as exc:
        log.debug("No track for %s from %s: %s", berg_id, departure, exc)
        track = []

    posterior: list[dict] = []
    if with_posterior:
        try:
            raw = _posterior_rows(service, berg_id, departure, horizon_days, gap)
            p_free = regime_p_free(service, berg_id, departure)
            posterior = _rebase([{**r, "p_free": p_free} for r in
                                 radii_with_conformal(raw, p_free, _conformal_for(service))])
        except Exception as exc:
            log.debug("No posterior for %s from %s: %s", berg_id, departure, exc)

    value = (track, posterior)
    with _FORECAST_LOCK:
        memo[key] = value
        if isinstance(memo, OrderedDict):
            memo.move_to_end(key)
            while len(memo) > _FORECAST_MEMO_MAX:
                memo.popitem(last=False)
    return value


def _posterior_rows(service, berg_id, departure, horizon_days, gap) -> list[dict]:
    """The posterior rows `iceberg_posterior(assimilate=False)` serves.

    The stress test needs the particles behind them, which that call does
    not return, so both come from one run of the filter: the cloud
    `stress.berg_cloud` keeps, summarised by the filter's own
    `Posterior.as_dict`. That is the same call on the same inputs (the last
    fix on or before the day, no look-ahead fixes, the same horizon, seed
    and particle count) and gives the same rows. Where the cloud's anchor
    gap is not the one the track found, the service is asked directly.
    """
    from polaris.routing.stress import berg_cloud

    cloud = berg_cloud(service, berg_id, departure, horizon_days)
    if cloud is not None and cloud[1] == gap:
        return [p.as_dict() for p in cloud[0]]
    return service.iceberg_posterior(
        berg_id, start_date=departure, horizon_days=horizon_days + gap,
        assimilate=False).get("posterior", [])


def find_conflicts(
    segments: list[dict],
    departure: date,
    bergs_now: list[dict],
    service,
    horizon_days: int = 7,
    max_bergs: int = 8,
    with_posterior: bool = True,
    t0_hours: float = 0.0,
    provider=None,
) -> list[dict]:
    """Conflicts between one route and the drifting iceberg field.

    `segments` are the scored route segments (they carry `hours`), `bergs_now`
    the catalogue positions at departure. Bergs are screened by proximity to
    the corridor before any rollout, because forecasting a track costs seconds
    and most of the catalogue is nowhere near any given passage.

    `t0_hours` is the time since departure at which `segments` begin. It is
    what lets a voyage monitor check only the route still AHEAD of the hull:
    the segments are the remainder, and the berg positions are taken at the
    absolute times the hull will reach each point. TCPA is reported in hours
    since departure either way.

    `provider(berg_id) -> (track, posterior)` supplies the berg forecasts,
    dated from departure. It defaults to `berg_forecast_since`; a voyage
    passes a memoised one, because the forecast issued at departure does not
    change as the voyage proceeds and re-running the particle filter at every
    check would be pure waste.
    """
    if len(segments) < 1 or not bergs_now:
        return []

    lats, lons, hours = _timeline(segments)
    if lats.size < 2:
        return []
    hours = hours + float(t0_hours)

    if provider is None:
        def provider(berg_id):
            return berg_forecast_since(service, berg_id, departure,
                                       horizon_days, with_posterior)

    # ---- screen: which bergs are anywhere near this corridor at all
    near = []
    for b in bergs_now:
        blat, blon = b.get("lat"), b.get("lon")
        if blat is None or blon is None:
            continue
        d = haversine_km(blon, blat, lons, lats)
        dmin = float(np.min(d))
        if dmin <= SCREEN_KM:
            near.append((dmin, b))
    near.sort(key=lambda x: x[0])
    near = near[:max_bergs]

    out: list[Conflict] = []
    for _, b in near:
        berg_id = b["iceberg_id"]
        anchor_lat, anchor_lon = float(b["lat"]), float(b["lon"])

        track, post = provider(berg_id)

        if track:
            bl, bo = _berg_at(track, anchor_lat, anchor_lon, hours)
        else:
            # No forecast: hold it where it was last seen and say so.
            bl = np.full_like(hours, anchor_lat)
            bo = np.full_like(hours, anchor_lon)

        d = haversine_km(bo, bl, lons, lats)
        k = int(np.argmin(d))
        cpa = float(d[k])
        if cpa > REPORT_KM:
            continue

        tcpa = float(hours[k])
        r50 = r90 = None
        if with_posterior and post:
            r50, r90 = _radii_at(post, tcpa)
        elif not with_posterior:
            post = []

        half_len = max(float(b.get("length_km") or 0.0), 0.0) / 2.0
        severity, note = _severity(cpa, r50, r90, half_len)
        # The ring a client draws and the router excludes: the berg's
        # own reach, its position uncertainty, and the standoff.
        safety_radius = (half_len + float(r90 or 0.0)
                         + settings.iceberg_safety_buffer_km)
        if not track:
            note += (" No drift forecast was available for this berg, so it "
                     "is held at its last observed position.")
        elif tcpa > horizon_days * 24.0:
            note += (f" Closest approach falls beyond the {horizon_days}-day "
                     "forecast horizon; the berg is held at its last "
                     "forecast position.")

        out.append(Conflict(
            iceberg_id=berg_id,
            length_km=float(b.get("length_km") or 0.0),
            width_km=float(b.get("width_km") or 0.0),
            is_grounded=bool(b.get("is_grounded")),
            cpa_km=cpa,
            tcpa_hours=tcpa,
            tcpa_date=(departure + timedelta(hours=tcpa)).isoformat()[:10],
            ship_lat=float(lats[k]), ship_lon=float(lons[k]),
            berg_lat=float(bl[k]), berg_lon=float(bo[k]),
            bearing_deg=_bearing(float(lats[k]), float(lons[k]),
                                 float(bl[k]), float(bo[k])),
            anchor_lat=anchor_lat, anchor_lon=anchor_lon,
            r50_km=r50, r90_km=r90,
            safety_radius_km=round(float(safety_radius), 2),
            inside_r50=bool(cpa < half_len + float(r50 or 0.0)),
            inside_r90=bool(r90 is not None and cpa < half_len + r90),
            inside_safety=bool(cpa < safety_radius),
            severity=severity, note=note,
            track=[{"lead_day": t["lead_day"], "lat": round(float(t["lat"]), 4),
                    "lon": round(float(t["lon"]), 4)} for t in track],
            posterior=[{"lead_day": r["lead_day"],
                        "r50_km": round(float(r["r50_km"]), 2),
                        "r90_km": round(float(r["r90_km"]), 2)} for r in post],
        ))

    order = {"critical": 0, "warning": 1, "caution": 2, "info": 3}
    out.sort(key=lambda c: (order.get(c.severity, 9), c.tcpa_hours))
    return [c.as_dict() for c in out]
