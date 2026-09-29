"""Precompute the iceberg forecasts the console needs on the demonstration days.

A played-back voyage re-issues its forecast every simulated day, and each
re-issue needs a drift forecast and credible radii for every berg near the
route: a particle filter per berg, one to two seconds each. Computed on
demand, that pauses the ship at every day boundary. This script computes
them once for each demonstration departure and every voyage day after it,
for every tracked berg, and saves them to data/cache/berg_forecasts.json,
which the API loads at startup. It also keeps each drifting berg's particle
cloud, which the route stress test samples, under data/cache/clouds
(`polaris.routing.stress.berg_cloud`). The values are exactly what the
conflict engine and the stress test would compute on demand; only the
moment they are computed changes.

Run:   python -m scripts.warm_demo [--days 2023-09-15,2023-12-13,2023-12-15] [--voyage-days 24]
"""

from __future__ import annotations

import argparse
import time
from datetime import timedelta

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger("warm_demo")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", default=settings.warm_forecast_dates,
                    help="demonstration departure days, comma-separated")
    ap.add_argument("--voyage-days", type=int, default=24,
                    help="voyage days after each departure to cover")
    args = ap.parse_args(argv)
    setup_logging()

    from polaris.routing.conflicts import (
        berg_forecast_since, load_forecast_memo, regime_p_free, save_forecast_memo,
    )
    from polaris.routing.stress import berg_cloud
    from polaris.services.day_cache import parse_days
    from polaris.services.inference import get_inference_service

    service = get_inference_service()
    store = service.store
    loaded = load_forecast_memo(service)
    log.info("Existing cache entries loaded: %d", loaded)
    departures = parse_days(args.days, store)
    last = store.dates[-1]

    t0 = time.perf_counter()
    for departure in departures:
        for k in range(args.voyage_days + 1):
            day = departure + timedelta(days=k)
            if day > last:
                break
            issued = service.forecast(day).init_date
            bergs = service.iceberg_positions_on(issued, horizon_days=10)
            for b in bergs:
                berg_forecast_since(service, b["iceberg_id"], issued, 7)
                berg_forecast_since(service, b["iceberg_id"], issued, 7,
                                    with_posterior=False)
                # The stress test samples drifting bergs only; a grounded
                # one is held by its keep-out ring (`stress.route_stress`).
                p_free = regime_p_free(service, b["iceberg_id"], issued)
                if not (p_free is not None and p_free < 0.5):
                    berg_cloud(service, b["iceberg_id"], issued, 7)
            n = save_forecast_memo(service)
            log.info("%s + %2d days (%s): %d bergs, %d cached, %.0f s elapsed",
                     departure, k, issued, len(bergs), n,
                     time.perf_counter() - t0)
    log.info("Done in %.1f min.", (time.perf_counter() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
