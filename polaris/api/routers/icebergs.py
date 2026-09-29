"""Iceberg registry and hybrid drift forecasts."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from polaris.api.deps import (
    DbSession, Inference, OptionalUser, Timer, build_meta, log_prediction,
    require_date_in_store,
)
from polaris.api.schemas import IcebergDetail, IcebergPrediction, IcebergSummary
from polaris.config import settings
from polaris.db.models import DataSource, Iceberg, IcebergFix
from polaris.grid import haversine_km
from polaris.ml.drift.rollout import MOBILE_THRESHOLD_KM

router = APIRouter(prefix="/icebergs", tags=["icebergs"])

GROUNDED_LOOKBACK_DAYS = 30


def _is_grounded(fixes: list[IcebergFix]) -> bool:
    """Derived from observed mobility over the last month of fixes.

    Not a bathymetric determination: we have no depth grid. It says the berg
    has not moved, which for routing purposes is what matters - a pinned berg
    is a fixed hazard rather than a drifting one.
    """
    if len(fixes) < 2:
        return False
    cutoff = fixes[-1].observed_at - timedelta(days=GROUNDED_LOOKBACK_DAYS)
    recent = [f for f in fixes if f.observed_at >= cutoff]
    if len(recent) < 2:
        return False
    travelled = float(haversine_km(recent[0].lon, recent[0].lat,
                                   recent[-1].lon, recent[-1].lat))
    return travelled < MOBILE_THRESHOLD_KM


@router.get("", response_model=list[IcebergSummary],
            summary="Tracked icebergs and their latest observed positions")
def list_icebergs(
    db: DbSession,
    service: Inference,
    active_only: bool = Query(True),
    min_length_km: float = Query(0.0, ge=0.0),
    near_lat: float | None = Query(None, ge=-90, le=-40),
    near_lon: float | None = Query(None, ge=-180, le=180),
    within_km: float = Query(1000.0, gt=0, le=5000),
    as_of: date | None = Query(
        None, description="Position the bergs as they were on this day. "
                          "Without it you get each berg's LAST observed fix, "
                          "which may be months from the day you are planning."),
    limit: int = Query(200, ge=1, le=1000),
) -> list[IcebergSummary]:
    """Registry from the BYU/NIC Antarctic Iceberg Tracking Database.

    Pass `near_lat`/`near_lon` to filter to bergs within `within_km` of a
    position, which is what a route-planning client wants.

    PASS `as_of` IF YOU ARE DRAWING A CHART. Without it every berg comes back
    at its last observed fix, wherever in the archive that falls. A client
    that plots those alongside a route planned for some other day is drawing
    hazards where they are not: measured against the routing positions, the
    median berg was 38 km from its last fix and the worst was 386 km. Worse,
    a berg whose last fix is too old to place on the planning day is not in
    the routing hazard field at all, so it would be drawn as a hazard that
    nothing is checking. With `as_of` set, the positions are exactly the ones
    the router and the conflict engine used, and bergs that cannot be placed
    on that day are omitted rather than shown somewhere they are not.
    """
    positions: dict[str, dict] | None = None
    # An empty list for a date with no data would read as "no icebergs",
    # which is the most dangerous possible way of saying "no information".
    require_date_in_store(service, as_of)
    if as_of is not None:
        try:
            positions = {b["iceberg_id"]: b
                         for b in service.iceberg_positions_on(as_of,
                                                               horizon_days=10)}
        except Exception:                        # pragma: no cover - defensive
            positions = {}

    stmt = select(Iceberg).where(Iceberg.length_km >= min_length_km)
    if active_only:
        stmt = stmt.where(Iceberg.is_active.is_(True))

    out: list[IcebergSummary] = []
    for berg in db.scalars(stmt.order_by(Iceberg.length_km.desc())).all():
        placed = None
        if positions is not None:
            placed = positions.get(berg.iceberg_id)
            if placed is None:
                # No fix recent enough to place it on the planning day. The
                # router cannot see it either, so drawing it would invent a
                # hazard nothing is checking. Decided before its fixes are
                # loaded: most of the registry is skipped here on any day.
                continue
        fixes = [f for f in berg.fixes if not f.is_prediction]
        if not fixes:
            continue
        last = fixes[-1]

        if placed is not None:
            lat, lon = float(placed["lat"]), float(placed["lon"])
        else:
            lat, lon = last.lat, last.lon

        if near_lat is not None and near_lon is not None:
            if float(haversine_km(near_lon, near_lat, lon, lat)) > within_km:
                continue
        out.append(IcebergSummary(
            iceberg_id=berg.iceberg_id, name=berg.name,
            length_km=berg.length_km, width_km=berg.width_km, draft_m=berg.draft_m,
            lat=lat, lon=lon, last_observed=last.observed_at,
            is_active=berg.is_active, is_grounded=_is_grounded(fixes),
            source=berg.source,
        ))
        if len(out) >= limit:
            break
    return out


@router.get("/{iceberg_id}", response_model=IcebergDetail,
            summary="Observed track and hybrid drift forecast for one iceberg")
def iceberg_detail(
    iceberg_id: str,
    service: Inference, db: DbSession, user: OptionalUser,
    start_date: date | None = Query(None,
                                    description="Anchor date. Defaults to the last fix."),
    horizon_days: int = Query(settings.horizon_len, ge=1, le=14),
    track_days: int = Query(90, ge=0, le=1095,
                            description="How much observed history to return."),
) -> IcebergDetail:
    """Forecast produced by the physics force balance plus the learned residual.

    Each prediction also carries the physics-only position for the same lead
    day, so a client can show what the learned correction actually did.
    `uncertainty_km` grows as sqrt(lead) and is scaled from the model's own
    held-out final-displacement error, not invented.
    """
    with Timer() as timer:
        try:
            result = service.predict_iceberg_track(iceberg_id, start_date, horizon_days)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": "ICEBERG_NOT_FOUND", "message": str(exc)},
            ) from exc

        berg = db.scalar(select(Iceberg).where(Iceberg.iceberg_id == iceberg_id.upper()))
        anchor_date = date.fromisoformat(result["anchor"]["date"])
        cutoff = anchor_date - timedelta(days=track_days)
        observed = db.scalars(
            select(IcebergFix)
            .where(IcebergFix.iceberg_pk == berg.id,
                   IcebergFix.is_prediction.is_(False),
                   IcebergFix.observed_at >= cutoff,
                   IcebergFix.observed_at <= anchor_date)
            .order_by(IcebergFix.observed_at)
        ).all()

        response = IcebergDetail(
            iceberg_id=result["iceberg_id"], name=result["name"],
            geometry=result["geometry"], anchor=result["anchor"],
            method=result["method"],
            observed_track=[{"date": f.observed_at.isoformat(),
                             "lat": f.lat, "lon": f.lon} for f in observed],
            predictions=[IcebergPrediction(**p) for p in result["predictions"]],
            meta=build_meta(DataSource.MODEL, result["model_version"], notes=(
                "Physics: steady-state air/water drag balance with published "
                "coefficients. Residual: gradient-boosted regression on real "
                "BYU/NIC tracks. Ocean current is a parametric climatology, not "
                "a reanalysis.")),
        )
    log_prediction(db, "/icebergs/{id}", timer.elapsed_ms, model_kind="drift_hybrid",
                   model_version=result["model_version"], user=user,
                   request_summary={"iceberg_id": iceberg_id,
                                    "horizon_days": horizon_days})
    return response


@router.get("/{iceberg_id}/explain", summary="Why the drift model predicted what it did")
def explain(iceberg_id: str, service: Inference) -> dict:
    """Feature importances plus this berg's physics parameters.

    Importance is permutation importance on the held-out test split: the rise
    in residual RMSE when a feature is shuffled.
    """
    import json

    from polaris.ml import registry
    from polaris.ml.drift.physics import current_source

    resolved = registry.resolve("drift_hybrid")
    if resolved is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "MODEL_NOT_TRAINED",
                    "message": "Run `python -m polaris.ml.drift.train` first."},
        )
    directory, meta = resolved
    path = directory / "feature_importance.json"
    importance = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    try:
        track = service.predict_iceberg_track(iceberg_id, horizon_days=1)
        geometry = track["geometry"]
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"error": "ICEBERG_NOT_FOUND",
                                    "message": str(exc)}) from exc

    return {
        "iceberg_id": iceberg_id.upper(),
        "geometry": geometry,
        "physics_note": (
            f"This berg inherits {100 * geometry['wind_factor']:.2f}% of the "
            f"wind-minus-current difference (alpha={geometry['alpha']:.5f}). Large "
            f"tabular bergs are current-followers, which is why the Arctic '2% of "
            f"wind speed' rule does not transfer to the Antarctic."),
        "feature_importance": importance[:15],
        "importance_metric": "increase in residual RMSE (m/s) when the feature is permuted",
        "ocean_current_source": current_source(),
        "ocean_current_note": (
            "The force balance gives this berg "
            f"{100 / (1 + geometry['alpha']):.1f}% of the ocean current and only "
            f"{100 * geometry['wind_factor']:.2f}% of the wind, so the current "
            "field is the dominant term in the top two features below. "
            "'oras5-reanalysis' means that term comes from the Copernicus ORAS5 "
            "ocean reanalysis, averaged over this berg's keel depth. "
            "'analytic-climatology' means the ORAS5 cache has not been built and "
            "a parametric stand-in is in use, which is materially less accurate."),
        "model_version": meta.version,
        "test_metrics": meta.metrics,
    }


@router.get("/{iceberg_id}/posterior",
            summary="Bayesian posterior over the berg's position")
def posterior(
    iceberg_id: str,
    service: Inference,
    horizon_days: int = Query(7, ge=1, le=14),
    n_particles: int = Query(500, ge=50, le=5000),
    assimilate: bool = Query(True,
                             description="Feed real fixes inside the window to "
                                         "the filter, so the spread contracts "
                                         "on days the berg was re-sighted."),
) -> dict:
    """Position uncertainty as a distribution rather than a single radius.

    A particle filter propagates the trained hybrid drift model, perturbed by
    the forcing error measured on the held-out split, and applies a Bayesian
    update whenever an observation is available. The returned `r50_km` and
    `r90_km` are credible radii: they widen with lead time and collapse on
    each assimilated fix, which a fixed exclusion radius cannot do.
    """
    try:
        return service.iceberg_posterior(
            iceberg_id, horizon_days=horizon_days, n_particles=n_particles,
            assimilate=assimilate)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"error": "ICEBERG_NOT_FOUND",
                                    "message": str(exc)}) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "POSTERIOR_UNAVAILABLE", "message": str(exc)}) from exc


@router.get("/hazard/field", summary="Gridded probability an iceberg occupies a cell")
def hazard_field(
    service: Inference,
    when: date | None = Query(None, alias="date",
                              description="Defaults to the latest day in the store."),
    horizon_days: int = Query(7, ge=1, le=14),
    stride: int = Query(3, ge=1, le=8,
                        description="Subsampling factor for transport."),
) -> dict:
    """The union posterior hazard field: per cell, P(some berg occupies it).

    This is the surface the router plans against when `use_iceberg_posterior`
    is set, exposed so a client can draw the same thing the planner sees
    rather than a decorative circle. Values are probabilities in [0, 1];
    cells outside the domain are null.

    It is expensive: a particle filter per berg. The result is memoised per
    day, so the first call for a date pays and the rest do not.
    """
    import numpy as np

    from polaris.grid import get_grid

    store = service.store
    index = store.nearest_index(when) if when else len(store) - 1
    actual = store.dates[index]

    try:
        field = service.iceberg_hazard_field(actual, horizon_days=horizon_days)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "HAZARD_UNAVAILABLE",
                    "message": f"Hazard field unavailable: {exc}"}) from exc
    if field is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "HAZARD_UNAVAILABLE",
                    "message": "No drift model or no active icebergs, so no "
                               "posterior hazard field can be built."})

    grid = get_grid()
    lat, lon = grid.lat_lon
    sub = np.asarray(field)[::stride, ::stride]
    mask = store.valid_mask[::stride, ::stride]
    values = [[round(float(v), 4) if m else None for v, m in zip(rv, rm)]
              for rv, rm in zip(sub, mask)]

    return {
        "date": actual.isoformat(),
        "horizon_days": horizon_days,
        "stride": stride,
        "ny": sub.shape[0], "nx": sub.shape[1],
        "values": values,
        "lat_bounds": [float(lat.min()), float(lat.max())],
        "lon_bounds": [float(lon.min()), float(lon.max())],
        "max_probability": round(float(np.nanmax(sub)), 4),
        "quantity": "P(an iceberg physically occupies this cell)",
        "meta": build_meta(DataSource.MODEL, notes=(
            "Union of per-iceberg occupancy posteriors, counted from the "
            "particle filter's own particles. The conformal correction applies "
            "to the credible radii drawn on the chart and used for safety "
            "zones, not to this field.")).model_dump(),
    }


@router.get("/stats/registry", summary="Registry statistics")
def registry_stats(db: DbSession) -> dict:
    total = db.scalar(select(func.count(Iceberg.id))) or 0
    active = db.scalar(select(func.count(Iceberg.id))
                       .where(Iceberg.is_active.is_(True))) or 0
    fixes = db.scalar(select(func.count(IcebergFix.id))
                      .where(IcebergFix.is_prediction.is_(False))) or 0
    first = db.scalar(select(func.min(IcebergFix.observed_at)))
    last = db.scalar(select(func.max(IcebergFix.observed_at)))
    return {
        "total_icebergs": total, "active_icebergs": active,
        "observed_fixes": fixes,
        "date_range": [first.isoformat() if first else None,
                       last.isoformat() if last else None],
        "source": "BYU/NIC Antarctic Iceberg Tracking Database, consolidated v8.0",
        "citation": "Budge & Long (2018), IEEE JSTARS, doi:10.1109/JSTARS.2017.2784186",
    }
