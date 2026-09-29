"""Build the near-real-time store so the console can forecast from today.

    python -m scripts.ingest_nrt                  # fetch the last 45 days, build
    python -m scripts.ingest_nrt --no-fetch       # rebuild from the NRT cache
    python -m scripts.ingest_nrt --from-archive --as-of 2023-12-31
                                                  # the same build, from the
                                                  # archive's own raw files

Then serve it:

    PROCESSED_SUBDIR=processed_live python -m scripts.serve

Fetching needs EARTHDATA_USERNAME / EARTHDATA_PASSWORD (NSIDC-0081) and
CDS_API_KEY (ERA5T) in `.env`. `--from-archive` needs neither: it runs the
build, the auxiliary copy and the manifest on data already on disk, which is
how the path is tested without a network. See `polaris.data.nrt`.
"""

from __future__ import annotations

import argparse
from datetime import date

from polaris.logging_conf import get_logger, setup_logging

log = get_logger("ingest_nrt")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--as-of", type=date.fromisoformat, default=None,
                    help="the day to treat as today (default: today)")
    ap.add_argument("--days", type=int, default=45, help="length of the rolling window")
    ap.add_argument("--no-fetch", action="store_true", help="build from what is cached")
    ap.add_argument("--from-archive", action="store_true",
                    help="build from the archive's raw files instead of the NRT cache")
    args = ap.parse_args(argv)
    setup_logging()

    from polaris.config import settings
    from polaris.data import nrt

    as_of = args.as_of or date.today()
    start, last_sic, last_era5 = nrt.window(as_of, args.days)
    sources = {"as_of": as_of.isoformat()}
    if args.from_archive:
        nsidc_dir, era5_dir = settings.raw_dir / "nsidc", settings.raw_dir / "era5"
        sources["built_from"] = "archive raw files (a test of the path, not live data)"
        end = last_sic
    else:
        nsidc_dir, era5_dir = nrt.raw_dirs()
        if not args.no_fetch:
            sources.update(nrt.fetch(as_of, args.days))
        sources["built_from"] = "near-real-time cache"
        end = last_sic
    info = nrt.build(start, end, nsidc_dir, era5_dir, sources=sources,
                     from_archive=args.from_archive)
    log.info("Forecast from %s. Serve with PROCESSED_SUBDIR=%s python -m scripts.serve",
             info["forecast_from"], nrt.LIVE_SUBDIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
