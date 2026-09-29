"""Export every trained-model result as tidy CSV for independent analysis.

    python -m scripts.export_csv

Everything lands in `exports/`. Each file is tidy (one observation per row,
one variable per column) so it drops straight into pandas, seaborn or
matplotlib with no reshaping.

Nothing here recomputes or rounds a metric into something friendlier. These
are the numbers the evaluation scripts actually measured on held-out data.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from polaris.config import settings
from polaris.logging_conf import get_logger
from polaris.ml import registry

log = get_logger(__name__)

MANIFEST_NAME = "README_EXPORTS.md"


def _write(df: pd.DataFrame, name: str, description: str,
           manifest: list[dict]) -> Path:
    path = settings.export_dir / name
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    manifest.append({"file": name, "rows": len(df),
                     "columns": list(df.columns), "description": description})
    log.info("  %-42s %6d rows", name, len(df))
    return path


# ------------------------------------------------------------------ sea ice ---
def export_seaice(manifest: list[dict]) -> None:
    resolved = registry.resolve("seaice_convlstm")
    if resolved is None:
        log.warning("No sea-ice model; skipping its exports.")
        return
    directory, meta = resolved

    eval_path = directory / "test_evaluation.json"
    if eval_path.exists():
        results = json.loads(eval_path.read_text(encoding="utf-8"))

        rows = []
        for model_name, leads in results["per_lead"].items():
            for row in leads:
                rows.append({"model": model_name, **row})
        _write(pd.DataFrame(rows), "seaice_evaluation_by_lead.csv",
               "Sea-ice forecast skill per lead day for the model and each baseline, "
               "on the held-out test split. The headline table.", manifest)

        rows = [{"model": name, **row} for name, row in results["overall"].items()]
        _write(pd.DataFrame(rows), "seaice_evaluation_overall.csv",
               "Sea-ice metrics aggregated over all lead days and test windows.",
               manifest)

        _write(pd.DataFrame(results["skill_by_lead"]), "seaice_skill_by_lead.csv",
               "Fractional RMSE reduction of the model against each baseline, per "
               "lead day. Positive = the model wins; negative = the baseline wins.",
               manifest)

        _write(pd.DataFrame(results["per_window"]), "seaice_per_window_rmse.csv",
               "Per-forecast RMSE for the model and persistence, one row per test "
               "initialisation date. Use this for distributions and time series.",
               manifest)

        _write(pd.DataFrame({
            "lead_day": range(1, len(results["mean_ensemble_spread_by_lead"]) + 1),
            "mean_ensemble_spread": results["mean_ensemble_spread_by_lead"],
        }), "seaice_ensemble_spread.csv",
            "Mean across-seed ensemble standard deviation by lead day: the "
            "uncertainty band, and whether it widens with lead time as it should.",
            manifest)
    else:
        log.warning("No test_evaluation.json; run `python -m polaris.ml.seaice.evaluate`.")

    history_path = directory / "training_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        _write(pd.DataFrame(history), "seaice_training_history.csv",
               "Per-epoch training loss and validation metrics for every ensemble "
               "seed. Plot val_rmse against epoch, grouped by seed.", manifest)


# ------------------------------------------------------------------- drift ---
def export_drift(manifest: list[dict]) -> None:
    resolved = registry.resolve("drift_hybrid")
    if resolved is None:
        log.warning("No drift model; skipping its exports.")
        return
    directory, meta = resolved
    metrics = meta.metrics or {}

    rows = []
    per_lead = metrics.get("per_lead_mean_km", {})
    for model_name, values in per_lead.items():
        for lead, value in enumerate(values, start=1):
            rows.append({"model": model_name, "lead_day": lead,
                         "mean_displacement_error_km": value})
    if rows:
        _write(pd.DataFrame(rows), "iceberg_drift_error_by_lead.csv",
               "Mean great-circle position error by lead day for the hybrid model, "
               "physics-only and persistence, on held-out iceberg tracks.", manifest)

    summary_rows = [
        {"model": "hybrid_gbm",
         "ade_km": metrics.get("test_ade_km"), "fde_km": metrics.get("test_fde_km"),
         "ade_km_mobile": metrics.get("mobile_only", {}).get("hybrid_ade_km"),
         "fde_km_mobile": metrics.get("mobile_only", {}).get("hybrid_fde_km")},
        {"model": "physics_only",
         "ade_km": metrics.get("physics_ade_km"), "fde_km": metrics.get("physics_fde_km"),
         "ade_km_mobile": metrics.get("mobile_only", {}).get("physics_ade_km"),
         "fde_km_mobile": metrics.get("mobile_only", {}).get("physics_fde_km")},
        {"model": "persistence",
         "ade_km": metrics.get("persistence_ade_km"),
         "fde_km": metrics.get("persistence_fde_km"),
         "ade_km_mobile": metrics.get("mobile_only", {}).get("persistence_ade_km"),
         "fde_km_mobile": metrics.get("mobile_only", {}).get("persistence_fde_km")},
    ]
    mlp = metrics.get("mlp_comparison")
    if mlp:
        summary_rows.append({
            "model": "hybrid_mlp_comparison",
            "ade_km": mlp.get("ade_km"), "fde_km": mlp.get("fde_km"),
            "ade_km_mobile": mlp.get("ade_km_mobile"),
            "fde_km_mobile": mlp.get("fde_km_mobile")})
    _write(pd.DataFrame(summary_rows), "iceberg_drift_summary.csv",
           "ADE/FDE for every drift method, overall and restricted to icebergs that "
           "actually moved. The mobile columns are the meaningful comparison: "
           "roughly half the catalogue is grounded and scores near zero for every "
           "method.", manifest)

    traj_path = directory / "trajectory_predictions.json"
    if traj_path.exists():
        rows = json.loads(traj_path.read_text(encoding="utf-8"))
        _write(pd.DataFrame(rows), "iceberg_drift_predictions.csv",
               "Per-iceberg, per-lead-day predicted vs observed positions on the "
               "test split, with the error for each method. One row per "
               "(iceberg, start_date, lead_day).", manifest)

    imp_path = directory / "feature_importance.json"
    if imp_path.exists():
        rows = json.loads(imp_path.read_text(encoding="utf-8"))
        _write(pd.DataFrame(rows), "iceberg_drift_feature_importance.csv",
               "Permutation importance on the test split: the rise in residual RMSE "
               "(m/s) when each feature is shuffled.", manifest)

    for split in ("train", "test"):
        parquet = directory / f"{split}_features.parquet"
        if parquet.exists():
            df = pd.read_parquet(parquet)
            _write(df, f"iceberg_drift_features_{split}.csv",
                   f"The full {split} feature table for the drift residual model: "
                   f"one row per iceberg-day with every environmental feature, the "
                   f"physics prediction, and the observed residual. This is the "
                   f"master modelling dataset.", manifest)


# -------------------------------------------------------------------- MEOP ---
def export_meop(manifest: list[dict]) -> None:
    parquet = settings.processed_dir / "meop_anomalies.parquet"
    if not parquet.exists():
        log.warning("No MEOP anomalies; skipping.")
        return
    df = pd.read_parquet(parquet)
    _write(df, "meop_seal_anomalies.csv",
           "Seal-CTD profiles with observed, modelled and anomaly temperature and "
           "salinity at the 100 m reference depth. Check the `source` column: "
           "SYNTHETIC-MEOP-like means these are labelled stand-ins, not real MEOP "
           "observations.", manifest)


# ------------------------------------------------------------------ routes ---
def export_routes(manifest: list[dict], service=None) -> None:
    """Run a fixed set of demo voyages and export their comparison table."""
    from polaris.routing.alternatives import plan_routes
    from polaris.routing.vessels import DEMO_VESSELS, VesselProfile
    from polaris.services.inference import get_inference_service

    service = service or get_inference_service()
    store = service.store

    voyages = [
        {"name": "Gateway 60S to Bharati approach (Prydz Bay)",
         "origin": (76.0, -60.0), "destination": (76.3, -68.9)},
        {"name": "Gateway 58S to Maitri approach (Dronning Maud Land)",
         "origin": (11.0, -58.0), "destination": (11.6, -69.5)},
        {"name": "Weddell Sea to Prydz Bay long haul",
         "origin": (-20.0, -62.0), "destination": (80.0, -64.0)},
        {"name": "Commonwealth Bay approach (Shokalskiy area)",
         "origin": (145.0, -60.0), "destination": (144.4, -66.6)},
    ]
    season_dates = [date(2023, 2, 20), date(2023, 6, 15), date(2023, 9, 15),
                    date(2023, 12, 20)]

    rows: list[dict] = []
    for voyage in voyages:
        for when in season_dates:
            index = store.index_of(when)
            if index is None:
                continue
            sic = store.sic(index)
            try:
                bergs = service.iceberg_positions_on(when)
            except Exception:
                bergs = []
            berg_xy = [(b["lon"], b["lat"]) for b in bergs]

            for spec in DEMO_VESSELS:
                vessel = VesselProfile(
                    ship_id=spec["ship_id"], name=spec["name"],
                    ice_class=spec["ice_class"], length_m=spec["length_m"],
                    draft_m=spec["draft_m"],
                    service_speed_kn=spec["service_speed_kn"],
                    base_fuel_tph=spec["base_fuel_tph"], flag=spec.get("flag"))
                try:
                    options = plan_routes(sic, store.land_mask, store.valid_mask,
                                          vessel, voyage["origin"],
                                          voyage["destination"],
                                          berg_positions=berg_xy)
                except Exception as exc:
                    rows.append({
                        "voyage": voyage["name"], "date": when.isoformat(),
                        "month": when.strftime("%b"),
                        "ship": vessel.name, "ice_class": vessel.ice_class.value,
                        "profile": None, "routable": False,
                        "failure_reason": type(exc).__name__,
                    })
                    continue
                for option in options:
                    s = option.score
                    rows.append({
                        "voyage": voyage["name"], "date": when.isoformat(),
                        "month": when.strftime("%b"),
                        "ship": vessel.name, "ice_class": vessel.ice_class.value,
                        "max_sic_rating": vessel.max_sic,
                        "profile": option.profile, "routable": True,
                        "failure_reason": None,
                        "distance_km": round(s.distance_km, 2),
                        "duration_hours": round(s.duration_hours, 2),
                        "fuel_tonnes": round(s.fuel_tonnes, 3),
                        "risk_score": round(s.risk_score, 2),
                        "max_sic": round(s.max_sic, 4),
                        "mean_sic": round(s.mean_sic, 4),
                        "heavy_ice_km": round(s.heavy_ice_km, 2),
                        "closest_iceberg_km": (round(s.closest_iceberg_km, 2)
                                               if s.closest_iceberg_km else None),
                        "mean_speed_kn": round(s.mean_speed_kn, 2),
                        "n_icebergs_considered": len(berg_xy),
                    })
    _write(pd.DataFrame(rows), "route_scenarios.csv",
           "Every demo voyage crossed with four seasonal dates, four vessels and "
           "three routing profiles. `routable=False` rows are real refusals: that "
           "hull cannot make that passage on that date. Good for seasonal and "
           "ice-class comparisons.", manifest)


# ------------------------------------------------------------ observations ---
def export_observations(manifest: list[dict], service=None) -> None:
    """Daily hemispheric sea-ice statistics from the observed record."""
    from polaris.services.inference import get_inference_service

    service = service or get_inference_service()
    store = service.store
    valid = store.valid_mask
    cell_km2 = 625.0

    rows = []
    for i, when in enumerate(store.dates):
        field = store.sic(i)
        masked = field[valid]
        rows.append({
            "date": when.isoformat(),
            "year": when.year, "month": when.month,
            "day_of_year": when.timetuple().tm_yday,
            "extent_km2": float((masked > 0.15).sum()) * cell_km2,
            "area_km2": float(masked.sum()) * cell_km2,
            "mean_sic": float(masked.mean()),
            "mean_sic_where_ice": float(masked[masked > 0.15].mean())
            if (masked > 0.15).any() else 0.0,
            "split": _split_of(when),
        })
    _write(pd.DataFrame(rows), "seaice_daily_observations.csv",
           "Daily hemispheric sea-ice extent, area and mean concentration from the "
           "real NSIDC record, with the train/val/test split label. The seasonal "
           "cycle and the record-low 2023 minimum are both visible here.", manifest)


def export_iceberg_tracks(manifest: list[dict]) -> None:
    """The observed iceberg tracks, as loaded into the registry."""
    from sqlalchemy import select

    from polaris.db.base import session_scope
    from polaris.db.models import Iceberg, IcebergFix

    with session_scope() as db:
        bergs = {b.id: b for b in db.scalars(select(Iceberg)).all()}
        fixes = db.scalars(
            select(IcebergFix).where(IcebergFix.is_prediction.is_(False))
            .order_by(IcebergFix.iceberg_pk, IcebergFix.observed_at)).all()
        rows = [{
            "iceberg_id": bergs[f.iceberg_pk].iceberg_id,
            "date": f.observed_at.isoformat(),
            "lat": f.lat, "lon": f.lon,
            "length_km": bergs[f.iceberg_pk].length_km,
            "width_km": bergs[f.iceberg_pk].width_km,
            "draft_m": bergs[f.iceberg_pk].draft_m,
        } for f in fixes]
    if rows:
        _write(pd.DataFrame(rows), "iceberg_observed_tracks.csv",
               "Every observed iceberg fix in the study window from the BYU/NIC "
               "database. Plot lat/lon grouped by iceberg_id for the track map.",
               manifest)


def export_model_registry(manifest: list[dict]) -> None:
    rows = []
    for item in registry.list_artifacts():
        rows.append({
            "kind": item["kind"], "version": item["version"],
            "trained_at": item["trained_at"], "is_active": item.get("is_active"),
            "train_rows": item.get("train_rows"),
            "data_source": item.get("data_source"),
            "metrics_json": json.dumps(item.get("metrics", {})),
            "hyperparameters_json": json.dumps(item.get("hyperparameters", {})),
        })
    if rows:
        _write(pd.DataFrame(rows), "model_registry.csv",
               "Every trained artifact with its hyperparameters and held-out "
               "metrics, as JSON strings in the last two columns.", manifest)


def _split_of(when: date) -> str:
    if when <= settings.train_end:
        return "train"
    if when <= settings.val_end:
        return "val"
    return "test"


# --------------------------------------------------------------------- all ---
def export_all(include_routes: bool = True) -> list[dict]:
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    log.info("Writing CSV exports to %s", settings.export_dir)

    export_observations(manifest)
    export_seaice(manifest)
    export_drift(manifest)
    export_iceberg_tracks(manifest)
    export_meop(manifest)
    export_model_registry(manifest)
    if include_routes:
        export_routes(manifest)

    _write_manifest(manifest)
    log.info("Wrote %d CSV files.", len(manifest))
    return manifest


def _write_manifest(manifest: list[dict]) -> None:
    lines = [
        "# POLARIS CSV exports",
        "",
        "Generated by `python -m scripts.export_csv`. Every file is tidy: one",
        "observation per row, one variable per column.",
        "",
        "All metrics are measured on held-out data by the evaluation scripts.",
        "Nothing here is hardcoded or rounded into something more flattering.",
        "",
    ]
    for item in sorted(manifest, key=lambda i: i["file"]):
        lines.append(f"## `{item['file']}`")
        lines.append("")
        lines.append(item["description"])
        lines.append("")
        lines.append(f"**Rows:** {item['rows']}  ")
        lines.append(f"**Columns:** `{'`, `'.join(item['columns'])}`")
        lines.append("")
    (settings.export_dir / MANIFEST_NAME).write_text("\n".join(lines), encoding="utf-8")
