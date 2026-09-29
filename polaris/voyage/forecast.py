"""The environment a voyage sails through, as forecast at departure.

WHAT THIS IS
------------
One forecast, issued on the departure day, consumed exactly as the existing
engines serve it:

  * sea-ice concentration: the observed field on the departure day (lead 0,
    which the navigator genuinely has) and the model's leads 1-7,
  * iceberg positions on the departure day, each berg's drift forecast and
    its Bayesian posterior, dated from departure and run WITHOUT look-ahead
    assimilation (see `conflicts.berg_forecast_since`).

As the simulated clock advances the voyage re-reads the forecast at later
lead times: the ice and the bergs ahead are taken where the forecast puts
them when the ship gets there.

RE-ISSUE (HINDCAST)
-------------------
A single forecast issued at departure knows everything it will ever know at
T+0, so on its own it can never change its mind mid-voyage. Operationally the
forecast is re-run every day on that day's observations. This system holds a
real NSIDC observation for every day of its archive, and the same forecast
function can be initialised on any of them - the Shokalskiy validation
(`polaris.services.replay`) already does exactly that. So a voyage may re-issue its forecast each simulated day
from THAT DAY'S ARCHIVED OBSERVATION, and iceberg fixes up to that day. It is
a hindcast: nothing is invented, nothing from later than the simulated day is
used, and every re-issue is logged as such. It is never described as a new
detection.

WHERE IT ENDS
-------------
Lead 7 is the last day the forecast describes. Past it there is no sea-ice
field and the drift model holds each berg at its last forecast position.
Nothing downstream is allowed to treat that as knowledge: `sic_at` returns
None beyond the horizon, and the monitor reports that stretch of route as
UNASSESSED rather than clear.

Berg forecasts are memoised by the conflict engine per (berg, departure,
horizon). They do not change during a voyage, they are identical for every
voyage departing that day, and the particle filter behind the posterior
costs seconds per berg.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from datetime import date

import numpy as np

from polaris.grid import get_grid
from polaris.logging_conf import get_logger
from polaris.routing.conflicts import berg_forecast_since

log = get_logger(__name__)

HOURS_PER_LEAD = 24.0
_ISSUE_LOCK = threading.Lock()

def _cached_berg_track(service, berg_id: str, departure: date,
                       horizon_days: int) -> list:
    """The drift track alone: cheap, and all that placing a berg needs.
    Memoised by the conflict engine."""
    return berg_forecast_since(service, berg_id, departure, horizon_days,
                               with_posterior=False)[0]


def _interp_track(track: list[dict], anchor: tuple[float, float],
                  hours: float) -> tuple[float, float]:
    """(lat, lon) of a berg at `hours` after departure, from its dated track."""
    pts = [(0.0, anchor[0], anchor[1])] + [
        (float(p["lead_day"]) * HOURS_PER_LEAD, float(p["lat"]), float(p["lon"]))
        for p in track]
    if hours <= pts[0][0]:
        return pts[0][1], pts[0][2]
    for (h0, la0, lo0), (h1, la1, lo1) in zip(pts[:-1], pts[1:]):
        if hours <= h1:
            f = (hours - h0) / max(h1 - h0, 1e-9)
            step = lo1 - lo0
            lo1u = lo1 - 360.0 if step > 180 else lo1 + 360.0 if step < -180 else lo1
            lon = lo0 + f * (lo1u - lo0)
            return la0 + f * (la1 - la0), ((lon + 180.0) % 360.0 + 360.0) % 360.0 - 180.0
    return pts[-1][1], pts[-1][2]


# Two demonstration departures, each warmed for up to 25 voyage days, must fit
# without evicting one another.
ISSUE_CACHE_SIZE = 64


def issued_forecast(service, departure: date, issue_date: date | None = None,
                    horizon_days: int = 7) -> "VoyageForecast":
    """A VoyageForecast for one issue day, built once and reused.

    Every voyage departing on a given day re-issues on the same calendar
    days, so the forecast for each issue day is shared. The inference
    service keeps only a handful of forecasts, and a fortnight's voyage
    re-issues on more days than that: without this cache each voyage evicted
    and recomputed every one of them, about seven seconds apiece. Held on the
    service object, like the berg-forecast memo, so it cannot outlive it.
    """
    cache = getattr(service, "_voyage_issue_cache", None)
    if cache is None:
        cache = OrderedDict()
        try:
            setattr(service, "_voyage_issue_cache", cache)
        except AttributeError:
            return VoyageForecast(service, departure, horizon_days, issue_date)
    voyage_departure = service.forecast(departure).init_date
    key = (voyage_departure, issue_date or voyage_departure, horizon_days)
    # Single flight: a request and the warm-up worker often want the same
    # issue day at once; one builds it and the other waits for it.
    with _ISSUE_LOCK:
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit
        flights = getattr(service, "_voyage_issue_flights", None)
        if flights is None:
            flights = {}
            service._voyage_issue_flights = flights
        flight = flights.get(key)
        owner = flight is None
        if owner:
            flight = flights[key] = threading.Event()
    if not owner:
        flight.wait()
        with _ISSUE_LOCK:
            hit = cache.get(key)
        if hit is not None:
            return hit
    try:
        fc = VoyageForecast(service, departure, horizon_days, issue_date)
        with _ISSUE_LOCK:
            cache[key] = fc
            while len(cache) > ISSUE_CACHE_SIZE:
                cache.popitem(last=False)
        return fc
    finally:
        if owner:
            with _ISSUE_LOCK:
                flights.pop(key, None)
            flight.set()


class VoyageForecast:
    """The departure-day forecast for one voyage.

    The attributes and methods here are the whole interface the monitor and
    the engine use. A test can supply any object with the same shape - which
    is how the automated tests build deterministic hazard scenarios without
    touching production forecast data.
    """

    def __init__(self, service, departure: date, horizon_days: int = 7,
                 issue_date: date | None = None):
        store = service.store
        voyage_departure = service.forecast(departure).init_date
        issued = issue_date or voyage_departure
        result = service.forecast(issued)

        self.service = service
        # `departure` is the VOYAGE's departure; `issued` is the day this
        # forecast was initialised. They differ once the forecast has been
        # re-issued mid-voyage.
        self.departure: date = voyage_departure
        self.issued: date = result.init_date
        self.offset_hours = HOURS_PER_LEAD * (self.issued - self.departure).days
        self.horizon_days = int(horizon_days)
        self.horizon_hours = self.offset_hours + HOURS_PER_LEAD * (self.horizon_days + 1)
        self.model_version = result.model_version
        self.land_mask = store.land_mask
        self.valid_mask = store.valid_mask

        # Lead 0 is the observed field on the issue day. The rest are the
        # model's own leads, read only - the arrays are never written to.
        # Copies, not views: a view would keep the whole forecast result -
        # ensemble members included - alive for as long as this object is
        # cached. The values are identical; the forecast itself is untouched.
        fields = {0: np.array(store.sic(store.nearest_index(self.issued)))}
        for k in range(1, self.horizon_days + 1):
            fields[k] = np.array(result.at_lead(k))
        for f in fields.values():
            f.flags.writeable = False
        self._fields = fields
        # The ensemble spread per model lead, for the calibrated chance of
        # ice above the hull's limit. Lead 0 is observed and has none.
        spread = {k: np.array(result.uncertainty_at_lead(k))
                  for k in range(1, self.horizon_days + 1)} if result.n_members else {}
        for f in spread.values():
            f.flags.writeable = False
        self._spread = spread

        self.bergs_now = self._catalogue(service)

    # --------------------------------------------------------------- sea ice
    def lead_at(self, hours: float) -> int | None:
        """The lead of THIS issue describing `hours` after voyage departure,
        or None past its horizon."""
        rel = hours - self.offset_hours
        if rel < 0:
            return 0
        k = int(rel // HOURS_PER_LEAD)
        return k if k <= self.horizon_days else None

    def field_at(self, hours: float) -> np.ndarray | None:
        k = self.lead_at(hours)
        return None if k is None else self._fields[k]

    def spread_fields(self) -> dict[int, np.ndarray] | None:
        """Lead -> ensemble spread, or None when the forecast has no ensemble."""
        spread = getattr(self, "_spread", None)
        return spread or None

    def sic_at(self, hours: float, lat: float, lon: float) -> float | None:
        field = self.field_at(hours)
        if field is None:
            return None
        r, c = (int(v) for v in get_grid().lonlat_to_rowcol(lon, lat))
        return float(np.nan_to_num(field[r, c], nan=1.0))

    def projected_field(self, lon: float, lat: float, hours: float,
                        speed_kmh: float) -> np.ndarray:
        """Each cell at the lead of THIS issue the ship would reach it on.

        See `routing.timeaware.projected_field`: planning on this is planning
        against the ice at arrival time rather than today's.
        """
        from polaris.routing.timeaware import projected_field
        return projected_field(self._fields, lon, lat, hours, speed_kmh,
                               offset_hours=self.offset_hours)

    def worst_field(self, h_from: float, h_to: float) -> np.ndarray:
        """The heaviest forecast concentration per cell over a time window.

        Used only to plan a replacement route conservatively: a corridor that
        is open at every lead in the window is open whenever the ship gets
        there. Past the horizon the last lead stands in, and the monitor
        still reports that stretch as unassessed.
        """
        k0 = self.lead_at(h_from)
        k0 = self.horizon_days if k0 is None else k0
        k1 = self.lead_at(h_to)
        k1 = self.horizon_days if k1 is None else k1
        stack = [np.nan_to_num(self._fields[k], nan=1.0)
                 for k in range(k0, max(k0, k1) + 1)]
        return np.max(np.stack(stack), axis=0).astype(np.float32)

    # -------------------------------------------------------------- icebergs
    def provider(self, berg_id: str) -> tuple[list[dict], list[dict]]:
        """Track and posterior, dated from departure. The posterior runs a
        particle filter per berg, so the conflict engine asks for it only for
        the few bergs near a corridor, and memoises it."""
        return berg_forecast_since(self.service, berg_id, self.issued,
                                   self.horizon_days)

    def berg_positions_at(self, hours: float
                          ) -> tuple[list[tuple[float, float]], list[float], list[str]]:
        """Forecast berg positions at `hours` after departure, with lengths.

        For the router's cost grid when a replacement route is planned: the
        bergs are placed where the forecast puts them at the time of the
        replan, not where they were at departure.
        """
        positions, sizes, ids = [], [], []
        rel = hours - self.offset_hours
        for b in self.bergs_now:
            if rel <= 0:
                lat, lon = b["lat"], b["lon"]
            else:
                track = _cached_berg_track(self.service, b["iceberg_id"],
                                           self.issued, self.horizon_days)
                lat, lon = _interp_track(track, (b["lat"], b["lon"]), rel)
            positions.append((lon, lat))
            sizes.append(float(b.get("length_km") or 0.0))
            ids.append(b["iceberg_id"])
        return positions, sizes, ids

    def _catalogue(self, service) -> list[dict]:
        """Bergs placed on the departure day, joined with their size.

        The same join the conflicts endpoint performs, so the monitor judges
        a berg's footprint and grounded state exactly as the console's
        conflict panel does.
        """
        return berg_catalogue(service, self.issued)

    # --------------------------------------------------------------- escape
    def retreat_at(self, hours: float, vessel) -> tuple[np.ndarray, np.ndarray] | None:
        """(retreat hours, pocket labels) on the field describing `hours`."""
        from polaris.routing import escape as esc

        field = self.field_at(hours)
        if field is None:
            return None
        return esc.retreat_field(field, self.land_mask, self.valid_mask, vessel,
                                 self.grounded_footprint())

    def projected_retreat(self, lon: float, lat: float, hours: float, vessel) -> np.ndarray:
        """Each cell's retreat hours on the lead of THIS issue the ship reaches it."""
        from polaris.routing import escape as esc

        return esc.projected_retreat(self._fields, self.land_mask, self.valid_mask,
                                     vessel, lon, lat, t0_hours=hours,
                                     offset_hours=self.offset_hours,
                                     footprint=self.grounded_footprint())

    def grounded_footprint(self) -> np.ndarray | None:
        from polaris.routing import escape as esc

        if not hasattr(self, "_footprint"):
            self._footprint = esc.grounded_footprint(self.bergs_now)
        return self._footprint


def berg_catalogue(service, day: date, horizon_days: int = 10) -> list[dict]:
    """The bergs placed on `day`, with size and grounded state from the record.

    One join, shared by the voyage monitor and the route planner, so a berg's
    footprint and grounded state are judged the same way everywhere.
    """
    try:
        bergs = [dict(b) for b in service.iceberg_positions_on(day, horizon_days=horizon_days)]
    except Exception as exc:                  # pragma: no cover - defensive
        log.warning("Iceberg catalogue unavailable: %s", exc)
        return []
    if not bergs:
        return []

    from datetime import timedelta

    from sqlalchemy import select

    from polaris.api.routers.icebergs import GROUNDED_LOOKBACK_DAYS, _is_grounded
    from polaris.db.base import session_scope
    from polaris.db.models import Iceberg, IcebergFix

    ids = [b["iceberg_id"] for b in bergs]
    with session_scope() as db:
        meta = {v.iceberg_id: v for v in db.scalars(
            select(Iceberg).where(Iceberg.iceberg_id.in_(ids))).all()}
        recent = db.scalars(
            select(IcebergFix)
            .where(IcebergFix.iceberg_pk.in_([v.id for v in meta.values()]),
                   IcebergFix.is_prediction.is_(False),
                   IcebergFix.observed_at >= day - timedelta(days=GROUNDED_LOOKBACK_DAYS),
                   IcebergFix.observed_at <= day)
            .order_by(IcebergFix.iceberg_pk, IcebergFix.observed_at)).all()
        by_pk: dict[int, list] = {}
        for fix in recent:
            by_pk.setdefault(fix.iceberg_pk, []).append(fix)
        for b in bergs:
            berg = meta.get(b["iceberg_id"])
            if berg is not None:
                b["length_km"] = berg.length_km
                b["width_km"] = berg.width_km
                b["draft_m"] = berg.draft_m
                b["is_grounded"] = _is_grounded(by_pk.get(berg.id, []))
    return bergs
