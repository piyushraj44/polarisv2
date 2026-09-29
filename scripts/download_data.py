"""Download every external dataset POLARIS uses.

    python -m scripts.download_data              # everything for the main window
    python -m scripts.download_data --replay     # also the Dec 2013 replay window
    python -m scripts.download_data --skip-era5  # NSIDC + icebergs only

Nothing here is required to run the system: every source has a documented
fallback and the pipeline reports which one it used. Credentials go in `.env`;
see `.env.example`.
"""

from __future__ import annotations

import argparse
from datetime import date

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=settings.train_start)
    parser.add_argument("--end", type=date.fromisoformat, default=settings.test_end)
    parser.add_argument("--skip-nsidc", action="store_true")
    parser.add_argument("--skip-era5", action="store_true")
    parser.add_argument("--skip-icebergs", action="store_true")
    parser.add_argument("--replay", action="store_true",
                        help="Also fetch Nov 2013 - Jan 2014 for the Shokalskiy replay.")
    parser.add_argument("--meop-real", action="store_true",
                        help="Download the real 11.8 GB MEOP archive. Slow.")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    failures: list[str] = []

    if not args.skip_nsidc:
        try:
            from polaris.data.sources import nsidc

            files = nsidc.download(args.start, args.end)
            log.info("NSIDC: %d granules cached.", len(files))
        except Exception as exc:
            failures.append(f"NSIDC: {exc}")
            log.error("NSIDC download failed: %s", exc)

    if not args.skip_era5:
        try:
            from polaris.data.sources import era5

            files = era5.download(args.start, args.end)
            log.info("ERA5: %d files cached.", len(files))
        except Exception as exc:
            failures.append(f"ERA5: {exc}")
            log.error("ERA5 download failed: %s", exc)

    if not args.skip_icebergs:
        try:
            from polaris.data.sources import icebergs

            path = icebergs.download()
            log.info("Iceberg database: %s", path.name)
        except Exception as exc:
            failures.append(f"Icebergs: {exc}")
            log.error("Iceberg download failed: %s", exc)

    if args.replay:
        try:
            from polaris.data.sources import era5, nsidc

            nsidc.download(date(2013, 11, 25), date(2014, 1, 20),
                           out_dir=settings.raw_dir / "nsidc_replay")
            era5.download(date(2013, 11, 1), date(2014, 1, 31),
                          out_dir=settings.raw_dir / "era5_replay")
            log.info("Replay window cached.")
        except Exception as exc:
            failures.append(f"Replay: {exc}")
            log.error("Replay download failed: %s", exc)

    if args.meop_real:
        try:
            from polaris.data.sources import meop

            meop.download(confirm_large_download=True)
        except Exception as exc:
            failures.append(f"MEOP: {exc}")
            log.error("MEOP download failed: %s", exc)

    if failures:
        log.warning("Finished with %d failure(s). The pipeline will fall back "
                    "to synthetic data where needed:", len(failures))
        for item in failures:
            log.warning("  - %s", item)
        return 1
    log.info("All downloads complete. Next: python -m scripts.build_dataset")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
