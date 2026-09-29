"""Create the schema and populate it.

    python -m scripts.seed_db
    python -m scripts.seed_db --skip-icebergs
"""

from __future__ import annotations

import argparse

from polaris.config import settings
from polaris.db.seed import seed_all
from polaris.logging_conf import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-icebergs", action="store_true")
    parser.add_argument("--skip-seals", action="store_true")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    seed_all(skip_icebergs=args.skip_icebergs, skip_seals=args.skip_seals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
