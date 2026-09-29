"""Judge and plan routes against the ice at the time the ship gets there.

The router plans on one day's field. A passage takes a week or more, and the
forecast says the ice will move in that time: a corridor open on day 1 can be
closed by day 4, when the ship actually reaches it. Two tools, shared by the
planner and by the voyage monitor so they cannot disagree:

  ice_at_arrival   every segment's concentration read at the lead day the
                   hull reaches it. Above the hull's rated limit is a hard
                   violation - the besetment condition this system defines -
                   whatever the day-1 field said.

  projected_field  one field in which each cell holds the forecast
                   concentration at the time the ship would ARRIVE there,
                   estimated from its distance and the vessel's speed. The
                   ordinary A* on this field is a time-dependent plan: the
                   cost of a cell is the ice it will have when the ship is in
                   it. The estimate is optimistic (a straight line at service
                   speed), so every route planned on it is re-checked with
                   `ice_at_arrival` before it is trusted.

`worst_field` - the heaviest concentration per cell over a whole window - is
kept as the conservative last resort. It is correct but pessimistic: a cell
that is open when the ship passes and closes a week later is blocked by it.

Lead 0 is the observed field on the day the forecast was issued; leads 1..N
are the model's own. Past the last lead there is no forecast: segments there
are reported as unassessed, never as clear.
"""

from __future__ import annotations

import numpy as np

from polaris.grid import get_grid, haversine_km

HOURS_PER_LEAD = 24.0


def lead_fields(service, when) -> tuple[dict[int, np.ndarray], object]:
    """Lead 0 (observed on the issue day) and the model's leads, read only."""
    store = service.store
    result = service.forecast(when)
    fields = {0: store.sic(store.nearest_index(result.init_date))}
    for k in range(1, int(result.horizon) + 1):
        fields[k] = result.at_lead(k)
    return fields, result


def lead_spread(result) -> dict[int, np.ndarray]:
    """The ensemble spread for each model lead, read only."""
    return {k: result.uncertainty_at_lead(k) for k in range(1, int(result.horizon) + 1)}


def lead_for(hours: float, horizon: int, offset_hours: float = 0.0) -> int | None:
    rel = hours - offset_hours
    if rel < 0:
        return 0
    k = int(rel // HOURS_PER_LEAD)
    return k if k <= horizon else None


def arrival_readings(segments: list[dict], fields: dict[int, np.ndarray],
                     t0_hours: float = 0.0, offset_hours: float = 0.0,
                     spread: dict[int, np.ndarray] | None = None) -> list[dict]:
    """Each segment's forecast concentration at the time the hull reaches it.

    `segments` are scored segment dicts carrying `hours`; the first begins at
    `t0_hours` after departure. The concentration is read at the segment's
    end, at the lead day of its arrival time; `sic` and `lead_day` are None
    past the forecast horizon. Every arrival-time check - the hull-limit test
    and the Polar Code RIO - reads the ice through this one function, so they
    cannot disagree about what the ship meets. With `spread` (lead -> the
    ensemble spread field) each forecast reading also carries the spread at
    its cell, for the calibrated chance of ice above the limit.
    """
    if not segments:
        return []
    horizon = max(fields)
    # One vectorised projection for every segment end: the transform is
    # element-wise, so these are exactly the cells a per-point call returns.
    rows, cols = get_grid().lonlat_to_rowcol(
        np.array([s["to_lon"] for s in segments], dtype=float),
        np.array([s["to_lat"] for s in segments], dtype=float))
    t = float(t0_hours)
    out, raw = [], []
    for s, r, c in zip(segments, rows, cols):
        t += float(s.get("hours") or 0.0)
        k = lead_for(t, horizon, offset_hours)
        raw.append(np.nan if k is None else float(fields[k][int(r), int(c)]))
        out.append({"at_hours": t, "lead_day": k, "lat": s["to_lat"],
                    "lon": s["to_lon"], "distance_km": float(s.get("distance_km") or 0.0),
                    "sic": None})
        if spread is not None:
            out[-1]["spread"] = (float(spread[k][int(r), int(c)])
                                 if k is not None and k in spread else None)
    # NaN (no data) reads as fully ice-covered, as it always has; done once.
    clean = np.nan_to_num(np.asarray(raw, dtype=float), nan=1.0)
    for reading, value in zip(out, clean):
        if reading["lead_day"] is not None:
            reading["sic"] = float(value)
    return out


def ice_at_arrival(segments: list[dict], fields: dict[int, np.ndarray],
                   limit: float, t0_hours: float = 0.0,
                   offset_hours: float = 0.0) -> dict:
    """Where a route meets ice above `limit` at the time the hull gets there.

    `segments` are scored segment dicts carrying `hours`; the first begins at
    `t0_hours` after departure. Returns the violations, the km beyond the
    forecast and the worst concentration met.
    """
    over, unassessed_km, worst = [], 0.0, 0.0
    for r in arrival_readings(segments, fields, t0_hours, offset_hours):
        if r["sic"] is None:
            unassessed_km += r["distance_km"]
            continue
        worst = max(worst, r["sic"])
        if r["sic"] > limit + 1e-6:
            over.append({"at_hours": round(r["at_hours"], 2), "lead_day": r["lead_day"],
                         "lat": r["lat"], "lon": r["lon"], "sic": round(r["sic"], 3),
                         "km": r["distance_km"]})
    return {"violations": over, "unassessed_km": unassessed_km, "worst_sic": worst}


def projected_field(fields: dict[int, np.ndarray], lon: float, lat: float,
                    t0_hours: float, speed_kmh: float,
                    offset_hours: float = 0.0) -> np.ndarray:
    """Each cell at the forecast lead the ship would reach it on.

    Arrival is estimated as a straight line from (lon, lat) at `speed_kmh`,
    starting `t0_hours` after departure. Past the horizon the last lead
    stands in; the monitor still reports that stretch as unassessed.
    """
    grid = get_grid()
    glat, glon = grid.lat_lon
    horizon = max(fields)
    arrive = t0_hours + haversine_km(lon, lat, glon, glat) / max(speed_kmh, 1e-3)
    rel = arrive - offset_hours
    lead = np.clip(np.floor(rel / HOURS_PER_LEAD), 0, horizon).astype(int)
    out = np.empty(grid.shape, dtype=np.float32)
    for k in range(horizon + 1):
        mask = lead == k
        out[mask] = np.nan_to_num(fields[k], nan=1.0)[mask]
    return out


def worst_field(fields: dict[int, np.ndarray], k0: int, k1: int) -> np.ndarray:
    """The heaviest concentration per cell over leads k0..k1 inclusive."""
    horizon = max(fields)
    k0 = min(max(k0, 0), horizon)
    k1 = min(max(k1, k0), horizon)
    stack = [np.nan_to_num(fields[k], nan=1.0) for k in range(k0, k1 + 1)]
    return np.max(np.stack(stack), axis=0).astype(np.float32)
