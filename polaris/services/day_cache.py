"""Keep the demonstration days warm, and never compute one thing twice at once.

The three expensive calls the console's route assessment makes are the
sea-ice forecast for a day, the iceberg positions on a day and the iceberg
probability field for a day. The inference service memoises each, but in
small least-recently-used caches shared by everything: playing a fortnight's
voyage back re-issues a forecast for every simulated day, and that alone
evicted the day being planned on, so the next click on a route paid for the
whole thing again. Two requests arriving together for a cold day also both
computed it.

This layer sits over those three calls on the service instance. It changes
no result, only when a result is computed:

  * single flight: when several callers want the same thing at once, one
    computes it and the rest wait for that answer;
  * pinned days: results for the demonstration days (and the day after each,
    which the router plans on) are kept for the life of the process instead
    of competing for the shared cache.

The forecast engine itself is untouched. `install` is idempotent.
"""

from __future__ import annotations

import threading
from datetime import date, timedelta

from polaris.logging_conf import get_logger

log = get_logger(__name__)

_WRAPPED = ("forecast", "iceberg_positions_on", "iceberg_hazard_field")


def _key_and_day(name: str, args: tuple, kwargs: dict):
    """A hashable key for the call, and the calendar day it is about."""
    if name == "forecast":
        day = args[0] if args else kwargs.get("init_date")
        horizon = args[1] if len(args) > 1 else kwargs.get("horizon")
        return (name, day, horizon), day
    if name == "iceberg_positions_on":
        day = args[0] if args else kwargs.get("when")
        horizon = args[1] if len(args) > 1 else kwargs.get("horizon_days", 7)
        return (name, day, horizon), day
    day = args[0] if args else kwargs.get("when")
    horizon = args[1] if len(args) > 1 else kwargs.get("horizon_days", 7)
    particles = args[2] if len(args) > 2 else kwargs.get("n_particles", 200)
    return (name, day, horizon, particles), day


def install(service, pinned_days=()) -> None:
    """Wrap the service's three expensive calls. Safe to call again: later
    calls only add pinned days."""
    pinned = getattr(service, "_day_cache_pinned", None)
    if pinned is not None:
        pinned.update(pinned_days)
        return
    pinned = set(pinned_days)
    held: dict = {}
    flights: dict = {}
    lock = threading.Lock()

    def wrap(name, fn):
        def call(*args, **kwargs):
            key, day = _key_and_day(name, args, kwargs)
            with lock:
                if key in held:
                    return held[key]
                flight = flights.get(key)
                owner = flight is None
                if owner:
                    flight = flights[key] = threading.Event()
            if not owner:
                flight.wait()
                with lock:
                    if key in held:
                        return held[key]
                # Not pinned: the owner's result is now in the service's own
                # cache, so this call returns it without recomputing.
                return fn(*args, **kwargs)
            try:
                value = fn(*args, **kwargs)
                if value is not None and day in pinned:
                    with lock:
                        held[key] = value
                return value
            finally:
                with lock:
                    flights.pop(key, None)
                flight.set()

        call.__wrapped__ = fn
        call.__name__ = getattr(fn, "__name__", name)
        return call

    for name in _WRAPPED:
        setattr(service, name, wrap(name, getattr(service, name)))
    service._day_cache_pinned = pinned


def demo_days(days) -> set:
    """Each demonstration day plus the day after it: the router plans on the
    lead-1 forecast, so its iceberg positions and probability field are for
    the following day."""
    out = set()
    for d in days:
        out.add(d)
        out.add(d + timedelta(days=1))
    return out


def parse_days(raw: str, store) -> list[date]:
    days = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            day = date.fromisoformat(part)
        except ValueError:
            log.warning("Ignoring unparseable warm date %r", part)
            continue
        if store.index_of(day) is not None:
            days.append(day)
    return days
