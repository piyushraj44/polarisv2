"""Train and evaluate the hybrid iceberg-drift model.

Run:
    python -m polaris.ml.drift.train
    python -m polaris.ml.drift.train --horizon 7 --max-test-windows 400

Pipeline
--------
1. Load real BYU/NIC iceberg tracks for the study window.
2. Join every iceberg-day to the gridded store (real ERA5 wind, real NSIDC
   concentration at the berg's own cell).
3. Compute the physics drift velocity and the observed-minus-physics residual.
4. Chronological split, same boundaries as the sea-ice model.
5. Fit the residual GBM with a small hyperparameter search on validation.
6. Fit the MLP comparison model.
7. Roll out 7-day trajectories on the untouched test split and score ADE/FDE
   for hybrid, physics-only and persistence.
8. Permutation importance on the test split.
9. Save artifacts and register them.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np

from polaris.config import settings
from polaris.data.preprocess import MasterStore
from polaris.data.sources import icebergs as iceberg_source
from polaris.logging_conf import get_logger, setup_logging
from polaris.ml import registry
from polaris.ml.drift import rollout as roll
from polaris.ml.drift.features import build_drift_dataset, chronological_split
from polaris.ml.drift.residual import permutation_importance, train_gbm, train_mlp

log = get_logger(__name__)

KIND = "drift_hybrid"


def _improvement_pct(model: float, reference: float) -> float | None:
    """Percentage error reduction against a reference, or None if undefined.

    Persistence scores an exact 0 km FDE on a grounded berg, so the ratio is
    genuinely undefined rather than infinite. Reporting None is honest;
    reporting a huge number would not be.
    """
    if not np.isfinite(reference) or reference <= 1e-9:
        return None
    return float(100.0 * (1.0 - model / reference))


def evaluate_windows(store, bundle, windows, horizon: int, label: str,
                     hmm=None) -> dict:
    """Score hybrid, physics-only and persistence over a set of test windows."""
    scores = {"hybrid": [], "physics": [], "persistence": []}
    per_lead = {k: [[] for _ in range(horizon)] for k in scores}
    rows: list[dict] = []

    for w in windows:
        truth = w["truth"]
        hybrid = roll.rollout(store, bundle, w["start_lat"], w["start_lon"],
                              w["start_date"], w["geometry"], horizon,
                              w["hist_u"], w["hist_v"], hmm=hmm)
        physics = roll.rollout(store, None, w["start_lat"], w["start_lon"],
                               w["start_date"], w["geometry"], horizon,
                               w["hist_u"], w["hist_v"], hmm=hmm)
        persist = roll.persistence_rollout(w["start_lat"], w["start_lon"],
                                           w["start_date"], w["hist_u"][-1],
                                           w["hist_v"][-1], horizon)

        for name, traj in (("hybrid", hybrid), ("physics", physics),
                           ("persistence", persist)):
            err = roll.displacement_errors(traj, truth)
            scores[name].append(err)
            for item in err["per_lead"]:
                per_lead[name][item["lead_day"] - 1].append(item["error_km"])

        for lead in range(horizon):
            rows.append({
                "iceberg_id": w["iceberg_id"],
                "start_date": w["start_date"].isoformat(),
                "lead_day": lead + 1,
                "true_lat": truth[lead]["lat"], "true_lon": truth[lead]["lon"],
                "hybrid_lat": hybrid[lead]["lat"], "hybrid_lon": hybrid[lead]["lon"],
                "physics_lat": physics[lead]["lat"], "physics_lon": physics[lead]["lon"],
                "persistence_lat": persist[lead]["lat"],
                "persistence_lon": persist[lead]["lon"],
                "hybrid_error_km": scores["hybrid"][-1]["per_lead"][lead]["error_km"],
                "physics_error_km": scores["physics"][-1]["per_lead"][lead]["error_km"],
                "persistence_error_km":
                    scores["persistence"][-1]["per_lead"][lead]["error_km"],
                "u_residual_pred": hybrid[lead]["u_residual"],
                "v_residual_pred": hybrid[lead]["v_residual"],
            })

    mobile = np.array([bool(w["is_mobile"]) for w in windows])
    summary: dict = {}
    for name in scores:
        ade = np.array([s["ade_km"] for s in scores[name]])
        fde = np.array([s["fde_km"] for s in scores[name]])
        summary[name] = {
            "ade_km": float(ade.mean()),
            "fde_km": float(fde.mean()),
            "median_fde_km": float(np.median(fde)),
            # Roughly half the catalogue is grounded at any time. Averaging
            # those in makes every method look excellent, so the mobile subset
            # is reported separately: that is where drift skill is visible.
            "ade_km_mobile": float(ade[mobile].mean()) if mobile.any() else float("nan"),
            "fde_km_mobile": float(fde[mobile].mean()) if mobile.any() else float("nan"),
            "ade_km_grounded": (float(ade[~mobile].mean())
                                if (~mobile).any() else float("nan")),
            "fde_km_grounded": (float(fde[~mobile].mean())
                                if (~mobile).any() else float("nan")),
            "per_lead_mean_km": [float(np.mean(v)) if v else float("nan")
                                 for v in per_lead[name]],
        }
    summary["n_windows"] = len(windows)
    summary["n_mobile"] = int(mobile.sum())
    summary["n_grounded"] = int((~mobile).sum())

    for row, w in zip(rows, np.repeat(mobile, horizon)):
        row["is_mobile"] = bool(w)

    log.info("%s | %d windows (%d mobile, %d grounded)",
             label, len(windows), int(mobile.sum()), int((~mobile).sum()))
    for name in ("hybrid", "physics", "persistence"):
        s = summary[name]
        log.info("   %-12s ADE %6.2f / FDE %6.2f km   [mobile only: %6.2f / %6.2f]",
                 name, s["ade_km"], s["fde_km"], s["ade_km_mobile"], s["fde_km_mobile"])
    return {"summary": summary, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the hybrid iceberg-drift model.")
    parser.add_argument("--horizon", type=int, default=settings.horizon_len)
    parser.add_argument("--min-fixes", type=int, default=60)
    parser.add_argument("--max-test-windows", type=int, default=400,
                        help="Cap test rollouts for runtime; sampled evenly, not cherry-picked.")
    parser.add_argument("--skip-mlp", action="store_true")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    started = time.time()

    store = MasterStore()
    tracks = iceberg_source.load_tracks(
        start=settings.train_start, end=settings.test_end, min_fixes=args.min_fixes)

    # Fit the grounding regime model on the TRAINING period only. Fitting it
    # on the whole record would let the test period inform the gate.
    from polaris.ml.drift.grounding import (
        fit_grounding_hmm, speed_sequences_from_tracks,
    )

    train_tracks = tracks[tracks["date"] <= settings.train_end]
    try:
        hmm = fit_grounding_hmm(speed_sequences_from_tracks(train_tracks))
    except ValueError as exc:
        log.warning("Grounding HMM could not be fitted (%s); physics ungated.", exc)
        hmm = None

    df = build_drift_dataset(tracks, store, hmm=hmm)
    train_df, val_df, test_df = chronological_split(
        df, settings.train_end, settings.val_end)
    if len(train_df) < 200 or len(val_df) < 50:
        log.error("Not enough drift samples (train=%d val=%d).", len(train_df), len(val_df))
        return 1

    log.info("Fitting the residual GBM ...")
    gbm = train_gbm(train_df, val_df)

    mlp = None
    if not args.skip_mlp:
        log.info("Fitting the MLP comparison model ...")
        mlp = train_mlp(train_df, val_df)

    # ------------------------------------------------------- trajectory eval
    test_windows = roll.build_truth_windows(
        tracks, args.horizon, min_start=settings.val_end)
    if len(test_windows) > args.max_test_windows:
        stride = int(np.ceil(len(test_windows) / args.max_test_windows))
        log.info("Sub-sampling %d test windows to every %dth (%d total)",
                 len(test_windows), stride, len(test_windows[::stride]))
        test_windows = test_windows[::stride]
    if not test_windows:
        log.error("No test rollout windows available.")
        return 1

    gbm_eval = evaluate_windows(store, gbm, test_windows, args.horizon,
                                "GBM hybrid", hmm=hmm)
    mlp_summary = None
    if mlp is not None:
        mlp_eval = evaluate_windows(store, mlp, test_windows, args.horizon,
                                    "MLP hybrid", hmm=hmm)
        mlp_summary = mlp_eval["summary"]["hybrid"]

    importance = permutation_importance(gbm, test_df)
    log.info("Top drift features: %s",
             ", ".join(f"{r['feature']}={r['importance_rmse_increase']:.4f}"
                       for r in importance[:6]))

    # -------------------------------------------------------------- artifacts
    version = registry.new_version()
    out_dir = registry.artifact_dir(KIND, version)
    out_dir.mkdir(parents=True, exist_ok=True)
    gbm.save(out_dir)
    if mlp is not None:
        mlp.save(out_dir)

    (out_dir / "trajectory_predictions.json").write_text(
        json.dumps(gbm_eval["rows"][:5000], indent=1), encoding="utf-8")
    (out_dir / "feature_importance.json").write_text(
        json.dumps(importance, indent=2), encoding="utf-8")
    train_df.to_parquet(out_dir / "train_features.parquet", index=False)
    test_df.to_parquet(out_dir / "test_features.parquet", index=False)

    # Fit the Bayesian propagation noise on the VALIDATION split. It must not
    # be the training split, which the model has already seen and whose errors
    # would understate the real spread and yield an overconfident posterior.
    from polaris.ml.drift.bayes import fit_noise, save_noise
    from polaris.ml.drift.physics import current_source

    _current_src = current_source()
    drift_noise = fit_noise(val_df, gbm)
    save_noise(drift_noise, out_dir)
    if hmm is not None:
        hmm.save(out_dir)

    summary = gbm_eval["summary"]
    metrics = {
        "test_ade_km": summary["hybrid"]["ade_km"],
        "test_fde_km": summary["hybrid"]["fde_km"],
        "physics_ade_km": summary["physics"]["ade_km"],
        "physics_fde_km": summary["physics"]["fde_km"],
        "persistence_ade_km": summary["persistence"]["ade_km"],
        "persistence_fde_km": summary["persistence"]["fde_km"],
        "fde_improvement_vs_physics_pct": _improvement_pct(
            summary["hybrid"]["fde_km"], summary["physics"]["fde_km"]),
        "fde_improvement_vs_persistence_pct": _improvement_pct(
            summary["hybrid"]["fde_km"], summary["persistence"]["fde_km"]),
        "mobile_only": {
            "n_windows": summary["n_mobile"],
            "hybrid_ade_km": summary["hybrid"]["ade_km_mobile"],
            "hybrid_fde_km": summary["hybrid"]["fde_km_mobile"],
            "physics_ade_km": summary["physics"]["ade_km_mobile"],
            "physics_fde_km": summary["physics"]["fde_km_mobile"],
            "persistence_ade_km": summary["persistence"]["ade_km_mobile"],
            "persistence_fde_km": summary["persistence"]["fde_km_mobile"],
            "fde_improvement_vs_physics_pct": _improvement_pct(
                summary["hybrid"]["fde_km_mobile"], summary["physics"]["fde_km_mobile"]),
            "fde_improvement_vs_persistence_pct": _improvement_pct(
                summary["hybrid"]["fde_km_mobile"],
                summary["persistence"]["fde_km_mobile"]),
        },
        "n_grounded_windows": summary["n_grounded"],
        "val_residual_rmse_ms": gbm.metrics["val_residual_rmse_ms"],
        "mlp_comparison": mlp_summary,
        "per_lead_mean_km": {k: summary[k]["per_lead_mean_km"]
                             for k in ("hybrid", "physics", "persistence")},
        "n_test_windows": summary["n_windows"],
    }

    meta = registry.ArtifactMeta(
        kind=KIND, version=version,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        hyperparameters={"gbm": gbm.hyperparameters,
                         "mlp": mlp.hyperparameters if mlp else None,
                         "horizon_days": args.horizon,
                         "feature_columns": gbm.feature_columns},
        metrics=metrics,
        train_rows=len(train_df),
        data_source="observed",
        notes=(f"Physics: steady-state air/water drag balance, published coefficients, "
               f"untuned. Residual: HistGradientBoostingRegressor. Trained on "
               f"{df['iceberg_id'].nunique()} real BYU/NIC iceberg tracks, "
               f"{len(df)} iceberg-days. Chronological split at {settings.train_end} "
               f"and {settings.val_end}. Ocean current source: {_current_src}. "
               + ("Keel-depth-averaged ORAS5 reanalysis."
                  if _current_src == "oras5-reanalysis" else
                  "Parametric climatology, not a reanalysis; that error is "
                  "absorbed by the residual.")),
    )
    files = {p.name: p for p in out_dir.iterdir() if p.is_file()}
    registry.save_artifact(KIND, version, files, meta)
    registry.sync_to_database()

    log.info("Drift model %s trained in %.1f min", version, (time.time() - started) / 60)
    log.info("Test ADE %.2f km | FDE %.2f km (physics-only FDE %.2f km, "
             "persistence FDE %.2f km)",
             metrics["test_ade_km"], metrics["test_fde_km"],
             metrics["physics_fde_km"], metrics["persistence_fde_km"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
