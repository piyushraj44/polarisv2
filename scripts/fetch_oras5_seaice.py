"""Build the ORAS5 sea-ice climatology used by the besetment risk model.

    python -m scripts.fetch_oras5_seaice                 # the training year
    python -m scripts.fetch_oras5_seaice --years 2022
    python -m scripts.fetch_oras5_seaice --dry-run

Why this is separate from `fetch_oras5`
---------------------------------------
Both pull from `reanalysis-oras5`, but they are wildly different in size. The
ocean-current job needs `all_levels`, so every field is 75 model levels and one
variable-year runs to several GB. The sea-ice fields are `single_level` and
therefore 2-D: all four variables for a whole year are a few hundred MB. There
is no reason to make someone who only wants the besetment inputs pay the
ocean-velocity download, or the other way round.

What these are for
------------------
Besetment is caused by pack ice *converging* on a stationary vessel, which is
the mechanism behind the Akademik Shokalskiy entrapment. Convergence is the
negative divergence of the ice drift field, so it needs the drift vectors:
`sea_ice_zonal_velocity` and `sea_ice_meridional_velocity`. Concentration and
thickness come along in the same request because they are nearly free at this
size and both bear on whether a hull can force a way out.

Without this cache the besetment model still runs, using concentration and its
rate of change alone, which is a proxy for the mechanism rather than the
mechanism itself. Responses say which of the two was used.
"""

from __future__ import annotations

import argparse

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

COST_LIMIT = 360.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="*", default=None,
                        help="Years to average. Default: the training-split year.")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Do not delete each archive after reducing it.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)

    from polaris.data.sources import oras5

    years = args.years or [settings.train_end.year]
    cost = len(oras5.SEAICE_VARIABLES) * 12 * len(years)

    log.info("ORAS5 sea-ice plan: years=%s", years)
    log.info("  variables: %s", ", ".join(oras5.SEAICE_VARIABLES))
    log.info("  %d requests, %.0f cost units (per-request limit %.0f)",
             len(years), cost, COST_LIMIT)
    log.info("  output: %s", settings.processed_dir / oras5.SEAICE_CACHE_NAME)

    if args.dry_run:
        log.info("Dry run: nothing downloaded.")
        return 0

    if not settings.cds_api_key:
        log.error("CDS_API_KEY is not set. The same free Copernicus account "
                  "used for ERA5 and the ORAS5 currents works here too.")
        return 1

    try:
        dest = oras5.build_seaice_climatology(years=years, keep_raw=args.keep_raw)
    except Exception as exc:  # noqa: BLE001 - report the reason, not a traceback
        log.error("ORAS5 sea-ice build failed: %s", exc)
        log.error("The besetment model will fall back to concentration change.")
        return 1

    log.info("ORAS5 sea-ice climatology written to %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
