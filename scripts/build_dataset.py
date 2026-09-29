"""Build the processed gridded store from the cached raw data.

    python -m scripts.build_dataset
    python -m scripts.build_dataset --replay      # build the 2013-14 replay store
"""

from __future__ import annotations

import argparse
from datetime import date

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=settings.train_start)
    parser.add_argument("--end", type=date.fromisoformat, default=settings.test_end)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)

    from polaris.data.preprocess import build_master

    out_dir, report = build_master(args.start, args.end)
    log.info("Main store: %s", report.as_dict())

    if args.replay:
        from polaris.services.replay import build_replay_store

        try:
            store = build_replay_store(force=True)
            log.info("Replay store: %d days %s..%s",
                     len(store), *store.date_range())
        except Exception as exc:
            log.error("Replay store build failed: %s", exc)
            return 1

    log.info("Next: python -m scripts.train_all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
