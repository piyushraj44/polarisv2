"""MEOP seal-borne CTD profiles and the ocean bias-correction layer."""

from __future__ import annotations

from datetime import date

import numpy as np
from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from polaris.api.deps import DbSession, StridePar, build_meta
from polaris.api.schemas import SealCoverage, SealProfileDetail, SealProfileOut
from polaris.db.models import SealProfile
from polaris.grid import get_grid
from polaris.ml.meop import bias

router = APIRouter(prefix="/seals", tags=["seals"])


def _to_out(row: SealProfile) -> SealProfileOut:
    return SealProfileOut(
        profile_id=row.profile_id, platform_code=row.platform_code,
        species=row.species, date=row.profile_date, lat=row.lat, lon=row.lon,
        max_depth_m=row.max_depth_m, ref_depth_m=row.ref_depth_m,
        obs_temperature_c=row.obs_temperature_c,
        model_temperature_c=row.model_temperature_c,
        temperature_anomaly_c=row.temperature_anomaly_c,
        obs_salinity_psu=row.obs_salinity_psu,
        salinity_anomaly_psu=row.salinity_anomaly_psu,
        source=row.source, data_source=row.data_source.value,
    )


@router.get("", response_model=list[SealProfileOut],
            summary="Seal-CTD profiles as map pins")
def list_profiles(
    db: DbSession,
    start: date | None = Query(None),
    end: date | None = Query(None),
    species: str | None = Query(None),
    limit: int = Query(500, ge=1, le=2000),
) -> list[SealProfileOut]:
    """Profile positions with their observed-minus-model temperature anomaly.

    Each row is a map pin; clicking one should call `/seals/{profile_id}` for
    the full depth profile so the UI can show measured against modelled.
    """
    stmt = select(SealProfile).order_by(SealProfile.profile_date).limit(limit)
    if start:
        stmt = stmt.where(SealProfile.profile_date >= start)
    if end:
        stmt = stmt.where(SealProfile.profile_date <= end)
    if species:
        stmt = stmt.where(SealProfile.species.ilike(f"%{species}%"))
    return [_to_out(row) for row in db.scalars(stmt).all()]


@router.get("/coverage", response_model=SealCoverage,
            summary="How much of the domain the profiles actually constrain")
def coverage() -> SealCoverage:
    """Honest coverage statistics for the bias-correction layer.

    Read `coverage_fraction` before trusting the correction anywhere: outside
    the decorrelation radius the correction is exactly zero by construction.
    """
    summary = bias.load_summary()
    if summary is None:
        summary = bias.build_bias_field()["summary"]
    return SealCoverage(**summary)


@router.get("/bias-field", summary="Gridded ocean temperature bias correction")
def bias_field(stride: StridePar = 4) -> dict:
    """The IDW-interpolated correction field and its coverage mask.

    `values` is the temperature anomaly in degrees Celsius at the reference
    depth; `covered` is the boolean mask. Cells where `covered` is false have
    a correction of exactly 0.0 and should be rendered as "no data", not as
    "no anomaly".
    """
    path = bias.settings.processed_dir / bias.FIELD_FILE
    if path.exists():
        with np.load(path) as data:
            field, covered = data["field"], data["coverage"]
    else:
        built = bias.build_bias_field()
        field, covered = built["field"], built["coverage"]

    grid = get_grid()
    lat, lon = grid.lat_lon
    sub_f = field[::stride, ::stride]
    sub_c = covered[::stride, ::stride]
    summary = bias.load_summary() or {}

    return {
        "stride": stride,
        "ny": sub_f.shape[0], "nx": sub_f.shape[1],
        "values": [[round(float(v), 4) if c else None for v, c in zip(rv, rc)]
                   for rv, rc in zip(sub_f, sub_c)],
        "covered": [[bool(c) for c in rc] for rc in sub_c],
        "lat_bounds": [float(lat.min()), float(lat.max())],
        "lon_bounds": [float(lon.min()), float(lon.max())],
        "units": "degrees Celsius (observed minus modelled)",
        "summary": summary,
        "meta": build_meta(summary.get("data_source", "synthetic"), notes=(
            "Sparse bias-correction layer built by inverse-distance weighting "
            "of seal-CTD anomalies. Not a dense sensor network.")).model_dump(),
    }


@router.get("/{profile_id}", response_model=SealProfileDetail,
            summary="Full depth profile: measured against modelled")
def profile_detail(profile_id: str, db: DbSession) -> SealProfileDetail:
    """The demo moment: one seal dive, observed and modelled side by side."""
    row = db.scalar(select(SealProfile).where(SealProfile.profile_id == profile_id))
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "PROFILE_NOT_FOUND",
                    "message": f"No seal profile with id {profile_id!r}."})

    from polaris.data.sources import meop as meop_source

    doy = row.profile_date.timetuple().tm_yday
    levels = []
    for level in (row.levels or []):
        depth = float(level["depth_m"])
        modelled = float(meop_source.background_ocean_temperature(row.lat, depth, doy))
        levels.append({
            "depth_m": depth,
            "observed_temperature_c": level.get("temperature_c"),
            "modelled_temperature_c": round(modelled, 4),
            "anomaly_c": (round(float(level["temperature_c"]) - modelled, 4)
                          if level.get("temperature_c") is not None else None),
            "observed_salinity_psu": level.get("salinity_psu"),
        })

    base = _to_out(row)
    return SealProfileDetail(**base.model_dump(), levels=levels)
