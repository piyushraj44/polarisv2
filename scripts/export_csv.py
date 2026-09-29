"""Export every trained-model result as tidy CSV into `exports/`.

    python -m scripts.export_csv
    python -m scripts.export_csv --skip-routes    # faster
"""

from __future__ import annotations

import argparse

from polaris.config import settings
from polaris.logging_conf import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-routes", action="store_true",
                        help="Skip the route-scenario sweep, which is the slow part.")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    from polaris.ml.exports import export_all

    manifest = export_all(include_routes=not args.skip_routes)
    print(f"\nWrote {len(manifest)} CSV files to {settings.export_dir}")
    for item in sorted(manifest, key=lambda i: i["file"]):
        print(f"  {item['file']:44s} {item['rows']:>7d} rows")
    print(f"\nSee {settings.export_dir / 'README_EXPORTS.md'} for column documentation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
