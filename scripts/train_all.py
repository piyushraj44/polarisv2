"""Run the whole training pipeline end to end.

    python -m scripts.train_all
    python -m scripts.train_all --quick     # fewer epochs/seeds, for a smoke test
"""

from __future__ import annotations

import argparse
import time

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="1 seed, 3 epochs. Verifies the pipeline, not the science.")
    parser.add_argument("--skip-seaice", action="store_true")
    parser.add_argument("--skip-drift", action="store_true")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    started = time.time()

    if not args.skip_seaice:
        from polaris.ml.seaice import train as seaice_train

        log.info("=== 1/5  Training the sea-ice ConvLSTM ===")
        seaice_args = (["--epochs", "3", "--steps-per-epoch", "24", "--seeds", "13",
                        "--val-stride", "20"] if args.quick
                       else ["--epochs", str(settings.epochs), "--steps-per-epoch", "64",
                             "--seeds", settings.ensemble_seeds, "--val-stride", "8"])
        if seaice_train.main(seaice_args) != 0:
            return 1

        from polaris.ml.seaice import evaluate as seaice_eval

        log.info("=== 2/5  Evaluating on the held-out test split ===")
        seaice_eval.evaluate(stride=3 if args.quick else 1)

    if not args.skip_drift:
        from polaris.ml.drift import train as drift_train

        log.info("=== 3/5  Training the hybrid iceberg-drift model ===")
        drift_args = ["--max-test-windows", "60"] if args.quick else ["--max-test-windows", "500"]
        if drift_train.main(drift_args) != 0:
            return 1

    log.info("=== 4/5  Exporting CSVs ===")
    from polaris.ml.exports import export_all

    export_all(include_routes=not args.quick)

    log.info("=== 5/5  Exporting the presentation snapshot ===")
    try:
        from scripts import export_presentation

        export_presentation.main([])
    except Exception as exc:
        # The presentation is a deliverable, not a dependency of the API, so a
        # failure here should not fail the training run.
        log.warning("Presentation snapshot failed (%s). Regenerate with "
                    "`python -m scripts.export_presentation`.", exc)

    log.info("Training pipeline complete in %.1f minutes.", (time.time() - started) / 60)
    log.info("Next: python -m scripts.seed_db  &&  python -m scripts.serve")
    log.info("Then open http://127.0.0.1:8000/ for the presentation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
