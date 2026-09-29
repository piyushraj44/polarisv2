"""Score the Bayesian position posterior on held-out iceberg tracks.

    python -m scripts.evaluate_posterior
    python -m scripts.evaluate_posterior --max-windows 150 --particles 400

Why this script exists
----------------------
A probabilistic forecast that is merely *wide* is useless and a probabilistic
forecast that is *tight and wrong* is dangerous. The only thing that separates
them is calibration, so the posterior is not claimed to work until it has been
scored on data the model never saw.

Three numbers come out, all measured, none asserted:

  * **Calibration.** Does the p% credible region contain the true position p%
    of the time? Empirical coverage below nominal means overconfidence, which
    for an exclusion zone is the dangerous direction.
  * **Sharpness.** The mean r90 radius per lead day, against the fixed
    `iceberg_penalty_radius_km`. This is where the fuel argument lives: on
    short leads the posterior should be much tighter than the constant.
  * **The assimilation effect.** The same windows run with and without
    mid-horizon fixes fed to the filter, which isolates the one thing a plain
    ensemble cannot do.

Outputs land in `exports/` as CSV for independent plotting.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import timedelta

import numpy as np

from polaris.config import settings
from polaris.data.preprocess import MasterStore
from polaris.data.sources import icebergs as iceberg_source
from polaris.logging_conf import get_logger, setup_logging
from polaris.ml import registry
from polaris.ml.drift import rollout as roll
from polaris.ml.drift.bayes import (
    ConformalCalibration, calibration_curve, fit_conformal, forecast_posterior,
    load_noise,
)
from polaris.ml.drift.grounding import GroundingHMM
from polaris.ml.drift.physics import current_source
from polaris.ml.drift.residual import DriftModelBundle

log = get_logger(__name__)

KIND = "drift_hybrid"
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def _write_csv(path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("Wrote %s (%d rows)", path, len(rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, default=settings.horizon_len)
    parser.add_argument("--particles", type=int, default=300)
    parser.add_argument("--max-windows", type=int, default=200)
    parser.add_argument("--min-fixes", type=int, default=60)
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    started = time.time()

    resolved = registry.resolve(KIND)
    if resolved is None:
        log.error("No trained drift model. Run `python -m polaris.ml.drift.train`.")
        return 1
    directory, meta = resolved

    noise = load_noise(directory)
    if noise is None:
        log.error("Model %s carries no fitted Bayesian noise. Retrain with "
                  "`python -m polaris.ml.drift.train` to produce it.", meta.version)
        return 1

    bundle = DriftModelBundle.load(directory, "gbm")
    store = MasterStore()
    tracks = iceberg_source.load_tracks(start=settings.train_start,
                                        end=settings.test_end,
                                        min_fixes=args.min_fixes)

    # Held-out windows only: anything at or before the validation cut was
    # either trained on or used to fit the noise.
    windows = roll.build_truth_windows(tracks, args.horizon,
                                       min_start=settings.val_end)
    if not windows:
        log.error("No held-out rollout windows available.")
        return 1
    if len(windows) > args.max_windows:
        stride = int(np.ceil(len(windows) / args.max_windows))
        windows = windows[::stride]
    log.info("Scoring %d held-out windows, %d particles, current source: %s",
             len(windows), args.particles, current_source())
    log.info("Fitted noise: %s", noise.as_dict())

    # ------------------------------------------------------------- run it ---
    by_lead: dict[int, list] = {k: [] for k in range(1, args.horizon + 1)}
    truth_by_lead: dict[int, list] = {k: [] for k in range(1, args.horizon + 1)}
    # Stratified copies. A grounded berg barely moves, so a spreading
    # posterior contains it almost regardless of whether the filter is
    # calibrated. Mobile bergs are the honest test.
    mob_posts: list = []
    mob_truth: list = []
    gnd_posts: list = []
    gnd_truth: list = []
    # Conformal needs the posterior, the truth and the regime together, plus
    # which half of the split each came from.
    conf_rows: list[dict] = []
    hmm = GroundingHMM.load(directory)
    assim_r90: list[float] = []
    free_r90: list[float] = []

    for i, w in enumerate(windows, 1):
        truth_by_date = {t["date"]: (t["lat"], t["lon"]) for t in w["truth"]}

        free = forecast_posterior(
            store, bundle, w["start_lat"], w["start_lon"], w["start_date"],
            w["geometry"], noise, horizon_days=args.horizon,
            n_particles=args.particles, observations=None,
            hist_u=w["hist_u"], hist_v=w["hist_v"], seed=1000 + i)

        is_mobile = bool(w.get("observed_travel_km", 0.0) >= roll.MOBILE_THRESHOLD_KM)
        # Regime as the model would infer it operationally, from the berg's
        # own history, not from the outcome label.
        if hmm is not None:
            speeds = [float(np.hypot(a, b))
                      for a, b in zip(w["hist_u"], w["hist_v"])]
            p_free = hmm.p_free_now(speeds)
        else:
            p_free = 1.0 if is_mobile else 0.0
        fold = i % 2
        for post in free[1:]:
            stamp = post.when
            if stamp in truth_by_date:
                by_lead[post.lead_day].append(post)
                truth_by_lead[post.lead_day].append(truth_by_date[stamp])
                if is_mobile:
                    mob_posts.append(post)
                    mob_truth.append(truth_by_date[stamp])
                else:
                    gnd_posts.append(post)
                    gnd_truth.append(truth_by_date[stamp])
                conf_rows.append({"post": post, "truth": truth_by_date[stamp],
                                  "p_free": p_free, "fold": fold})

        # Same window, but the filter is allowed to see the mid-horizon fix.
        mid = w["start_date"] + timedelta(days=args.horizon // 2)
        if mid in truth_by_date:
            assimilated = forecast_posterior(
                store, bundle, w["start_lat"], w["start_lon"], w["start_date"],
                w["geometry"], noise, horizon_days=args.horizon,
                n_particles=args.particles,
                observations={mid: truth_by_date[mid]},
                hist_u=w["hist_u"], hist_v=w["hist_v"], seed=1000 + i)
            free_r90.append(free[-1].spread_km(0.9))
            assim_r90.append(assimilated[-1].spread_km(0.9))

        if i % 25 == 0:
            log.info("  %d/%d windows", i, len(windows))

    # --------------------------------------------------------- calibration ---
    calib_rows: list[dict] = []
    for lead in range(1, args.horizon + 1):
        posts, truths = by_lead[lead], truth_by_lead[lead]
        if not posts:
            continue
        for row in calibration_curve(posts, truths, levels=LEVELS):
            calib_rows.append({"lead_day": lead, **row})

    pooled = calibration_curve(
        [p for lead in by_lead for p in by_lead[lead]],
        [t for lead in truth_by_lead for t in truth_by_lead[lead]],
        levels=LEVELS)

    # ----------------------------------------------------------- sharpness ---
    sharp_rows: list[dict] = []
    for lead in range(1, args.horizon + 1):
        posts, truths = by_lead[lead], truth_by_lead[lead]
        if not posts:
            continue
        r90 = float(np.mean([p.spread_km(0.9) for p in posts]))
        fixed = settings.iceberg_penalty_radius_km
        sharp_rows.append({
            "lead_day": lead,
            "n_windows": len(posts),
            "mean_r50_km": round(float(np.mean([p.spread_km(0.5) for p in posts])), 2),
            "mean_r90_km": round(r90, 2),
            "fixed_radius_km": fixed,
            "area_ratio_vs_fixed": round((r90 / fixed) ** 2, 3),
            "coverage_at_90": round(
                float(np.mean([p.contains(t[0], t[1], 0.9)
                               for p, t in zip(posts, truths)])), 3),
        })

    # -------------------------------------------------------------- output ---
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(settings.export_dir / "posterior_calibration_by_lead.csv", calib_rows)
    _write_csv(settings.export_dir / "posterior_sharpness_by_lead.csv", sharp_rows)
    _write_csv(settings.export_dir / "posterior_calibration_pooled.csv", pooled)

    if assim_r90:
        _write_csv(settings.export_dir / "posterior_assimilation_effect.csv", [{
            "n_windows": len(assim_r90),
            "mean_r90_km_no_assimilation": round(float(np.mean(free_r90)), 2),
            "mean_r90_km_with_midhorizon_fix": round(float(np.mean(assim_r90)), 2),
            "reduction_percent": round(
                100.0 * (1.0 - float(np.mean(assim_r90)) / max(float(np.mean(free_r90)), 1e-9)), 1),
        }])

    strat_rows: list[dict] = []
    for label, ps, ts in (("mobile", mob_posts, mob_truth),
                          ("grounded", gnd_posts, gnd_truth),
                          ("pooled", [p for l in by_lead for p in by_lead[l]],
                           [t for l in truth_by_lead for t in truth_by_lead[l]])):
        if not ps:
            continue
        for row in calibration_curve(ps, ts, levels=LEVELS):
            strat_rows.append({"subset": label, **row})
    _write_csv(settings.export_dir / "posterior_calibration_by_mobility.csv",
               strat_rows)

    # ------------------------------------------------------- conformal ---
    conformal_rows: list[dict] = []
    if conf_rows:
        fit_rows = [r for r in conf_rows if r["fold"] == 0]
        test_rows = [r for r in conf_rows if r["fold"] == 1]
        if fit_rows and test_rows:
            calib = fit_conformal([r["post"] for r in fit_rows],
                                  [r["truth"] for r in fit_rows],
                                  [r["p_free"] for r in fit_rows],
                                  levels=LEVELS)
            calib.save(directory)

            from polaris.grid import haversine_km

            for level in LEVELS:
                for regime in ("mobile", "grounded"):
                    subset = [r for r in test_rows
                              if ConformalCalibration.regime_of(r["p_free"]) == regime]
                    if not subset:
                        continue
                    raw = cal = 0
                    for r in subset:
                        post, (tlat, tlon) = r["post"], r["truth"]
                        mlat, mlon = post.mean_lat_lon
                        err = float(haversine_km(mlon, mlat, tlon, tlat))
                        raw += int(err <= post.spread_km(level))
                        cal += int(err <= calib.radius_km(post, level, r["p_free"]))
                    n = len(subset)
                    conformal_rows.append({
                        "regime": regime, "nominal": level, "n_verify": n,
                        "empirical_raw": round(raw / n, 4),
                        "empirical_conformal": round(cal / n, 4),
                        "factor": round(float(np.mean(
                            [calib.factor(level,
                                          1.0 if regime == "mobile" else 0.0,
                                          lead_day=max(int(x["post"].lead_day or 1), 1))
                             for x in subset])), 4),
                    })
            _write_csv(settings.export_dir / "posterior_conformal_coverage.csv",
                       conformal_rows)
            log.info("---- conformal calibration, fitted on fold 0, "
                     "verified on fold 1 ----")
            for regime in ("mobile", "grounded"):
                rows = [r for r in conformal_rows if r["regime"] == regime]
                if not rows:
                    continue
                log.info("  %-8s n=%-4d %s", regime, rows[0]["n_verify"],
                         "  ".join(
                             f"{100*r['nominal']:.0f}%: {100*r['empirical_raw']:.0f}"
                             f"->{100*r['empirical_conformal']:.0f}%" for r in rows))

    log.info("---- calibration by mobility (nominal -> empirical) ----")
    for label in ("mobile", "grounded", "pooled"):
        rows = [r for r in strat_rows if r["subset"] == label]
        if not rows:
            continue
        n = rows[0]["n"]
        log.info("  %-8s n=%-5d %s", label, n,
                 "  ".join(f"{100*r['nominal']:.0f}%->{100*r['empirical']:.0f}%"
                           for r in rows))

    log.info("---- pooled calibration (nominal -> empirical) ----")
    for row in pooled:
        log.info("  %4.0f%% -> %5.1f%%   mean radius %6.1f km",
                 100 * row["nominal"], 100 * row["empirical"], row["mean_radius_km"])
    log.info("---- sharpness vs the fixed %.0f km radius ----",
             settings.iceberg_penalty_radius_km)
    for row in sharp_rows:
        log.info("  lead +%dd  r90 %5.1f km  area %.2fx the fixed disc  "
                 "coverage %.0f%%", row["lead_day"], row["mean_r90_km"],
                 row["area_ratio_vs_fixed"], 100 * row["coverage_at_90"])
    if assim_r90:
        log.info("Assimilating one mid-horizon fix cuts the final r90 by %.1f%%",
                 100.0 * (1.0 - float(np.mean(assim_r90)) / max(float(np.mean(free_r90)), 1e-9)))
    log.info("Done in %.1f s", time.time() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
