"""Health, readiness, and system metadata."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from polaris.api.deps import DbSession, Inference
from polaris.api.schemas import HealthResponse, ModelInfo
from polaris.config import settings
from polaris.grid import GRID_CRS, get_grid
from polaris.ml import registry
from polaris.ml.drift.physics import wind_factor_table
from polaris.routing.ice_cost import WEIGHT_PROFILES
from polaris.routing.scoring import RISK_WEIGHTS
from polaris.routing.vessels import ICE_CLASS_LIMITS
from polaris.services import llm

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse,
            summary="Liveness and dependency status")
def health(db: DbSession, service: Inference) -> HealthResponse:
    """Report what is loaded and what is degraded.

    `status` is "ok" only when the database, the gridded store and both models
    are available. "degraded" means the API still answers but some responses
    will fall back to baselines or synthetic data; the `warnings` list says
    which.
    """
    warnings: list[str] = []

    try:
        db.execute(text("SELECT 1"))
        database_ok = True
    except Exception as exc:
        database_ok = False
        warnings.append(f"Database unreachable: {exc}")

    status_info = service.status()

    if not status_info["store"].get("loaded"):
        warnings.append("Gridded store not built. Run `python -m scripts.build_dataset`.")
    elif status_info["store"].get("sic_source") == "synthetic":
        warnings.append("Sea-ice fields are SYNTHETIC, not observed satellite data.")

    if not status_info["seaice_model"]["loaded"]:
        warnings.append("No trained sea-ice model; forecasts fall back to persistence.")
    if not status_info["drift_model"]["loaded"]:
        warnings.append("No trained drift model; iceberg tracks are physics-only.")

    warnings.extend(settings.validate_runtime())

    # Which store is being served: the archive, or the near-real-time one.
    from polaris.data.nrt import read_manifest
    nrt_info = read_manifest()
    if nrt_info is not None:
        status_info["store"] = {**status_info["store"], "nrt": nrt_info}

    if not database_ok or not status_info["store"].get("loaded"):
        overall = "error"
    elif warnings:
        overall = "degraded"
    else:
        overall = "ok"

    return HealthResponse(
        status=overall, version=settings.app_version, environment=settings.environment,
        database=database_ok, store=status_info["store"],
        seaice_model=status_info["seaice_model"],
        drift_model=status_info["drift_model"],
        llm=llm.health(), warnings=warnings,
    )


@router.get("/meta/grid", summary="Master grid definition")
def grid_info() -> dict:
    """Everything a client needs to georeference a raster response."""
    grid = get_grid()
    lat, lon = grid.lat_lon
    return {
        "crs": GRID_CRS,
        "crs_note": ("NSIDC Sea Ice Polar Stereographic South, Hughes 1980 "
                     "ellipsoid, true scale at 70 S. This is the native grid of "
                     "the NSIDC product, NOT EPSG:3031 (which uses WGS-84 and "
                     "71 S). All API coordinates are WGS-84 lon/lat regardless."),
        "ny": grid.ny, "nx": grid.nx,
        "cell_size_m": grid.cell_size_m,
        "x_min": grid.x_min, "y_max": grid.y_max,
        "lat_range": [float(lat.min()), float(lat.max())],
        "lon_range": [float(lon.min()), float(lon.max())],
        "total_cells": grid.ny * grid.nx,
    }


@router.get("/meta/config", summary="Public configuration and model conventions")
def public_config() -> dict:
    """Constants a frontend needs to render legends and explain numbers."""
    return {
        "ice_class_limits": {k.value: v for k, v in ICE_CLASS_LIMITS.items()},
        "routing_profiles": WEIGHT_PROFILES,
        "risk_weights": RISK_WEIGHTS,
        "ice_threshold": 0.15,
        "horizon_days": settings.horizon_len,
        "history_days": settings.history_len,
        "iceberg_wind_factor_table": wind_factor_table(),
        "units": {
            "distance": "km", "duration": "hours", "fuel": "tonnes",
            "co2": "tonnes, fuel x 3.206 (IMO factor for gas oil)",
            "speed": "knots", "concentration": "fraction 0-1",
            "coordinates": "WGS-84 decimal degrees, [lon, lat] order",
        },
        "splits": {
            "train": [settings.train_start.isoformat(), settings.train_end.isoformat()],
            "val": [settings.val_start.isoformat(), settings.val_end.isoformat()],
            "test": [settings.test_start.isoformat(), settings.test_end.isoformat()],
        },
    }


@router.get("/models", response_model=list[ModelInfo],
            summary="Registered model artifacts and their held-out metrics")
def list_models() -> list[ModelInfo]:
    """Every trained artifact on disk, newest first.

    Metrics here are measured on the held-out test split by the training
    scripts. Nothing is hardcoded.
    """
    return [
        ModelInfo(
            kind=item["kind"], version=item["version"],
            trained_at=item["trained_at"], is_active=bool(item.get("is_active")),
            train_rows=int(item.get("train_rows", 0)),
            hyperparameters=item.get("hyperparameters", {}),
            metrics=item.get("metrics", {}),
            data_source=item.get("data_source", "unknown"),
            notes=item.get("notes", ""),
        )
        for item in registry.list_artifacts()
    ]
