"""Sea-ice observation and forecast endpoints."""

from __future__ import annotations

from datetime import date

import numpy as np
from fastapi import APIRouter, HTTPException, Query, status

from polaris.api.deps import (
    DbSession, Inference, LeadDayPar, OptionalUser, StridePar, Timer,
    build_meta, log_prediction,
)
from polaris.api.schemas import ForecastSummary, SeaIceField, SeaIcePoint
from polaris.grid import get_grid
from polaris.ml.seaice.baselines import ICE_THRESHOLD, evaluate_forecast
from polaris.routing.vessels import ICE_CLASS_LIMITS

router = APIRouter(prefix="/sea-ice", tags=["sea-ice"])

CELL_KM2 = (get_grid().cell_size_m / 1000.0) ** 2


def _to_nested(values: np.ndarray, mask: np.ndarray,
               stride: int) -> list[list[float | None]]:
    """Subsample a field to a JSON-safe nested list, null outside the mask."""
    sub = values[::stride, ::stride]
    sub_mask = mask[::stride, ::stride]
    out: list[list[float | None]] = []
    for row_values, row_mask in zip(sub, sub_mask):
        out.append([round(float(v), 4) if m else None
                    for v, m in zip(row_values, row_mask)])
    return out


def _bounds() -> tuple[list[float], list[float]]:
    grid = get_grid()
    lat, lon = grid.lat_lon
    return ([float(lat.min()), float(lat.max())],
            [float(lon.min()), float(lon.max())])


@router.get("/current", response_model=SeaIceField,
            summary="Observed sea-ice concentration for a day")
def current(
    service: Inference, db: DbSession, user: OptionalUser,
    when: date | None = Query(None, alias="date",
                              description="Defaults to the latest day in the store."),
    stride: StridePar = 4,
) -> SeaIceField:
    """The observed NSIDC field, snapped to the nearest available day.

    `values` is a `ny x nx` nested array of concentration in [0, 1], row-major
    from the grid's top-left, with `null` for land and out-of-domain cells.
    Multiply the row/column index by `stride` to recover the native index.
    """
    with Timer() as timer:
        store = service.store
        index = store.nearest_index(when) if when else len(store) - 1
        actual = store.dates[index]
        field = store.sic(index)
        lat_b, lon_b = _bounds()
        extent = float(((field > ICE_THRESHOLD) & store.valid_mask).sum()) * CELL_KM2
        response = SeaIceField(
            date=actual, lead_day=0, stride=stride,
            ny=len(range(0, field.shape[0], stride)),
            nx=len(range(0, field.shape[1], stride)),
            values=_to_nested(field, store.valid_mask, stride),
            uncertainty=None, lat_bounds=lat_b, lon_bounds=lon_b,
            extent_km2=round(extent, 1),
            meta=build_meta(store.sic_source, notes=(
                f"NSIDC-0051 daily concentration. Requested {when or 'latest'}, "
                f"served {actual}.")),
        )
    log_prediction(db, "/sea-ice/current", timer.elapsed_ms, user=user,
                   request_summary={"date": str(actual), "stride": stride},
                   data_source=store.sic_source.value)
    return response


@router.get("/forecast", response_model=SeaIceField,
            summary="Forecast concentration for one lead day")
def forecast(
    service: Inference, db: DbSession, user: OptionalUser,
    init_date: date | None = Query(None, description="Forecast initialisation date."),
    lead_day: LeadDayPar = 1,
    stride: StridePar = 4,
    include_uncertainty: bool = Query(True,
                                      description="Include the ensemble spread."),
) -> SeaIceField:
    """ConvLSTM ensemble forecast.

    `meta.data_source` is `model` when the trained ensemble produced this, and
    `baseline` when it fell back to persistence. `uncertainty` is the per-cell
    standard deviation across ensemble members; it is all zeros for a
    single-member or baseline forecast.
    """
    with Timer() as timer:
        store = service.store
        result = service.forecast(init_date)
        if lead_day == 0:
            index = store.nearest_index(result.init_date)
            field = store.sic(index)
            spread = np.zeros_like(field)
            source = store.sic_source
            target = result.init_date
        else:
            field = result.at_lead(lead_day)
            spread = result.uncertainty_at_lead(lead_day)
            source = result.data_source
            target = result.lead_date(lead_day)

        lat_b, lon_b = _bounds()
        extent = float(((field > ICE_THRESHOLD) & store.valid_mask).sum()) * CELL_KM2
        response = SeaIceField(
            date=target, lead_day=lead_day, stride=stride,
            ny=len(range(0, field.shape[0], stride)),
            nx=len(range(0, field.shape[1], stride)),
            values=_to_nested(field, store.valid_mask, stride),
            uncertainty=(_to_nested(spread, store.valid_mask, stride)
                         if include_uncertainty else None),
            lat_bounds=lat_b, lon_bounds=lon_b, extent_km2=round(extent, 1),
            meta=build_meta(source, result.model_version, notes=(
                f"Initialised {result.init_date}, valid {target} "
                f"(lead day {lead_day}). Ensemble of {result.n_members} member(s).")),
        )
    log_prediction(db, "/sea-ice/forecast", timer.elapsed_ms,
                   model_kind="seaice_convlstm", model_version=result.model_version,
                   user=user, data_source=result.data_source.value,
                   request_summary={"init_date": str(result.init_date),
                                    "lead_day": lead_day})
    return response


@router.get("/summary", response_model=ForecastSummary,
            summary="Forecast summary across all lead days")
def summary(
    service: Inference,
    init_date: date | None = Query(None),
) -> ForecastSummary:
    """Compact per-lead-day figures. Cheap enough to poll for a dashboard."""
    store = service.store
    result = service.forecast(init_date)
    rows = []
    for lead in range(1, result.horizon + 1):
        field = result.at_lead(lead)
        spread = result.uncertainty_at_lead(lead)
        valid = store.valid_mask
        rows.append({
            "lead_day": lead,
            "date": result.lead_date(lead).isoformat(),
            "extent_km2": round(float(((field > ICE_THRESHOLD) & valid).sum()) * CELL_KM2, 1),
            "mean_sic": round(float(field[valid].mean()), 4),
            "mean_uncertainty": round(float(spread[valid].mean()), 5),
            "max_uncertainty": round(float(spread[valid].max()), 5),
        })
    return ForecastSummary(
        init_date=result.init_date, horizon_days=result.horizon,
        n_ensemble_members=result.n_members, lead_days=rows,
        meta=build_meta(result.data_source, result.model_version),
    )


@router.get("/point", response_model=SeaIcePoint,
            summary="Concentration at a single position")
def point(
    service: Inference,
    lat: float = Query(..., ge=-90, le=-40),
    lon: float = Query(..., ge=-180, le=180),
    init_date: date | None = Query(None),
    lead_day: LeadDayPar = 0,
) -> SeaIcePoint:
    """Click-to-inspect: the actual number under the cursor, plus which ice
    classes can transit it."""
    grid = get_grid()
    store = service.store
    if not grid.contains_lonlat(lon, lat):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "OUT_OF_DOMAIN",
                    "message": f"({lat}, {lon}) is outside the Antarctic grid."},
        )

    row, col = (int(v) for v in grid.lonlat_to_rowcol(lon, lat))
    result = service.forecast(init_date)

    if lead_day == 0:
        index = store.nearest_index(result.init_date)
        value = float(store.sic(index)[row, col])
        spread = None
        target = store.dates[index]
        source = store.sic_source
    else:
        value = float(result.at_lead(lead_day)[row, col])
        spread = float(result.uncertainty_at_lead(lead_day)[row, col])
        target = result.lead_date(lead_day)
        source = result.data_source

    return SeaIcePoint(
        lat=lat, lon=lon, sic=round(value, 4),
        uncertainty=round(spread, 5) if spread is not None else None,
        date=target, lead_day=lead_day,
        navigable_for_ice_class={k.value: bool(value <= v)
                                 for k, v in ICE_CLASS_LIMITS.items()},
        meta=build_meta(source, result.model_version,
                        notes=f"Grid cell (row={row}, col={col})."),
    )


@router.get("/besetment", summary="P(besetment conditions) at a position")
def besetment(
    service: Inference,
    db: DbSession,
    lat: float = Query(..., ge=-90.0, le=-30.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    lead_day: int = Query(1, ge=1, le=7),
    init_date: date | None = Query(None),
    ship_id: str | None = Query(
        None, description="Score against this vessel's ice class. The same "
                          "ice field traps a light hull and is navigable for "
                          "an icebreaker, so 'no way out' is vessel-specific."),
) -> dict:
    """Probability that the ice state satisfies the entrapment criterion.

    Read the name carefully. This is **not** the probability that a vessel
    will be beset. Exactly one labelled besetment event exists in this
    dataset, the Akademik Shokalskiy in December 2013, so a ship-outcome
    frequency cannot be estimated from it and is not offered.

    What is offered is a probability over forecast uncertainty, which can be
    validated at scale: the criterion is evaluated on every ensemble member,
    the votes update a Beta prior centred on the criterion's own
    climatological base rate, and the member deviations are first inflated by
    the measured spread-to-skill ratio because the raw 3-seed ensemble is
    roughly nine times under-dispersed.
    """
    escape_sic = None
    if ship_id is not None:
        from polaris.api.deps import resolve_vessel

        from polaris.ml.besetment import escape_sic_for_vessel

        _, profile = resolve_vessel(db, ship_id)
        escape_sic = escape_sic_for_vessel(profile.max_sic)

    try:
        out = service.besetment_risk(lat=lat, lon=lon, lead_day=lead_day,
                                     init_date=init_date, escape_sic=escape_sic)
        out["ship_id"] = ship_id
        return out
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "INVALID_REQUEST", "message": str(exc)}) from exc


@router.get("/skill", summary="Model skill against the mandatory baselines")
def skill(
    service: Inference,
    init_date: date | None = Query(None),
) -> dict:
    """Compare the model against persistence and climatology for one init date.

    This is a single-case comparison for the UI, not the headline evaluation.
    The full held-out test-split metrics live in `GET /api/v1/models` and in
    `exports/seaice_evaluation_by_lead.csv`.
    """
    store = service.store
    result = service.forecast(init_date)
    idx = store.nearest_index(result.init_date)

    truth_idx = [idx + k for k in range(1, result.horizon + 1)]
    if truth_idx[-1] >= len(store):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "NO_VERIFICATION_DATA",
                    "message": (f"Verification requires {result.horizon} days after "
                                f"{result.init_date}, which run past the end of the "
                                f"record ({store.dates[-1]}). Choose an earlier date.")},
        )
    truth = np.stack([store.sic(i) for i in truth_idx])

    out = {"init_date": result.init_date.isoformat(),
           "horizon_days": result.horizon,
           "verified_against": "observed NSIDC",
           "scores": {}}
    out["scores"]["model"] = evaluate_forecast(result.sic, truth, store.valid_mask)
    for name, field in result.baselines.items():
        out["scores"][name] = evaluate_forecast(field, truth, store.valid_mask)

    model_rmse = out["scores"]["model"]["rmse"]
    out["skill_vs"] = {
        name: round(1.0 - model_rmse / s["rmse"], 4) if s["rmse"] > 0 else None
        for name, s in out["scores"].items() if name != "model"
    }
    out["interpretation"] = (
        "skill_vs is the fractional RMSE reduction against each baseline. "
        "Positive means the model is better; negative means the baseline wins. "
        "Sea ice is highly persistent, so losing to persistence at lead day 1 "
        "is expected and is reported rather than hidden."
    )
    out["meta"] = build_meta(result.data_source, result.model_version).model_dump()
    return out
