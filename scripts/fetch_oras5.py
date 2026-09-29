"""Build the ORAS5 ocean-current climatology used by the iceberg drift model.

    python -m scripts.fetch_oras5                 # the project window
    python -m scripts.fetch_oras5 --years 2022    # one year, much faster
    python -m scripts.fetch_oras5 --dry-run       # show the cost, download nothing

Why this is a separate script rather than part of `download_data`
-----------------------------------------------------------------
ORAS5 has no server-side spatial or vertical subsetting. A request returns the
global field on all 75 model levels, so one variable-year is several GB on the
wire even though the reduced product this writes is about 40 MB. That is a
deliberate, opt-in cost, not something to trigger by accident inside the
general download step.

The module streams: each (variable, year) archive is reduced to the Southern
Ocean, depth-averaged over the iceberg keel bands, regridded onto the master
grid, and then deleted. Peak disk is one archive.

Without this cache the drift model still runs, falling back to the analytic
`climatological_current`. It will be less accurate and every response says so.
"""

from __future__ import annotations

import argparse

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

# CDS bills one "unit" per variable-month and rejects a request over 360.
COST_PER_VARIABLE_MONTH = 1.0
COST_LIMIT = 360.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="*", default=None,
                        help="Years to average. Default: the configured split years.")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Do not delete each archive after reducing it.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report the request size and exit.")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)

    from polaris.data.sources import oras5

    years = args.years or sorted({settings.train_start.year, settings.train_end.year,
                                  settings.val_end.year, settings.test_end.year})
    n_requests = len(oras5.VARIABLES) * len(years)
    cost = n_requests * 12 * COST_PER_VARIABLE_MONTH

    log.info("ORAS5 plan: years=%s, variables=%s", years, list(oras5.VARIABLES))
    log.info("  %d CDS requests, %.0f cost units total (per-request limit %.0f)",
             n_requests, cost, COST_LIMIT)
    log.info("  reduced output: %s", settings.processed_dir / oras5.CACHE_NAME)

    if args.dry_run:
        log.info("Dry run: nothing downloaded.")
        return 0

    if not settings.cds_api_key:
        log.error("CDS_API_KEY is not set. See .env.example; the same free "
                  "Copernicus account used for ERA5 works for ORAS5.")
        return 1

    try:
        dest = oras5.build_climatology(years=years, keep_raw=args.keep_raw)
    except Exception as exc:  # noqa: BLE001 - surface the reason, do not traceback
        log.error("ORAS5 build failed: %s", exc)
        log.error("The drift model will keep using the analytic climatology.")
        return 1

    log.info("ORAS5 climatology written to %s", dest)
    log.info("Rebuild the drift features so the new current field is used:")
    log.info("    python -m scripts.train_all --drift-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
