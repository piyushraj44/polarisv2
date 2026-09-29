"""How far the ship is from getting out: retreat time to the open sea.

The 2013 besetment was not a ship sailing into ice it could not handle. The
Akademik Shokalskiy went in through water it could navigate, and the pack
closed behind it. A route can be legal at every hour it is sailed and still
lead somewhere with no way back. This module measures the way back.

The metric
----------
For one forecast day and one hull, the retreat time of a cell is the
shortest steaming time, in hours, from that cell to the open sea through
water this hull may enter: concentration at or below its limit, clear of the
land buffer the router keeps, and outside any grounded berg's footprint.
Time uses the hull's own speed curve (`VesselProfile.hours_per_km`), so a
kilometre of 60% pack counts for what it costs this ship.

"Open sea" is water under 15% ice that is connected, through water under 15%
ice, to the edge of the grid. The edge runs from about 39 S to 55 S and holds
no ice in any season, so this is the Southern Ocean itself. An enclosed
polynya is not an exit: its water is open, but the ship would still be inside
the pack.

A cell the hull may enter but from which no such path exists is CUT OFF on
that day: the corridor behind it has closed. Retreat time is then infinite.
A cell the hull may not enter has no retreat time at all (NaN) - that is the
hull limit's business, not this module's.

What the router does with it
----------------------------
It is priced, never blocked. A retreat within `FREE_HOURS` is ordinary
pack-edge navigation and costs nothing extra; from there the cost rises
linearly to its full value, `ESCAPE_RISK`, at a retreat of `CAP_HOURS` - one
forecast day, the interval at which the ice picture refreshes - and stays
there, cut-off cells included. `ESCAPE_RISK` is 4.0 risk units, the same
scale as a cell the iceberg posterior says is certainly occupied. The term is
zero in open water, so the cheapest kilometre still costs exactly 1.0 and the
A* heuristic stays admissible.

The final approach
------------------
Many stations sit inside the pack. If the destination itself is cut off on a
day, every route to it ends in the same pocket, and calling that "escape
lost" on every approach would be noise. Cells in the destination's own
pocket are therefore reported as the final approach, not as a lost retreat.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from polaris.grid import get_grid, haversine_km
from polaris.routing.ice_cost import LAND_BUFFER_CELLS, dilate
from polaris.routing.vessels import VesselProfile

OPEN_SEA_SIC = 0.15
FREE_HOURS = 6.0
CAP_HOURS = 24.0
ESCAPE_RISK = 4.0

# A* moves: no diagonal step may cut a corner, so reachability under A* is
# exactly 4-connectivity, and the pocket labels use it.
_FOUR = ndimage.generate_binary_structure(2, 1)

_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_CACHE_SIZE = 48
_LOCK = threading.Lock()


def navigable(sic: np.ndarray, land_mask: np.ndarray, valid_mask: np.ndarray,
              limit: float, footprint: np.ndarray | None = None) -> np.ndarray:
    """Cells this hull may enter on one day, by the router's own static rules."""
    sic = np.nan_to_num(np.asarray(sic, dtype=np.float32), nan=1.0)
    nav = (sic <= limit) & np.asarray(valid_mask, dtype=bool)
    nav &= ~dilate(np.asarray(land_mask, dtype=bool), LAND_BUFFER_CELLS)
    if footprint is not None:
        nav &= ~np.asarray(footprint, dtype=bool)
    return nav


def open_sea(sic: np.ndarray, nav: np.ndarray) -> np.ndarray:
    """Water under 15% ice connected, under 15% ice, to the grid's edge."""
    low = nav & (np.nan_to_num(sic, nan=1.0) < OPEN_SEA_SIC)
    labels, n = ndimage.label(low, structure=_FOUR)
    if n == 0:
        return np.zeros_like(low)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    keep = np.unique(edge[edge > 0])
    return np.isin(labels, keep)


_RATIO: np.ndarray | None = None


def _ground_ratio() -> np.ndarray:
    """Ground km per projected km per cell: the router's own factor."""
    global _RATIO
    if _RATIO is None:
        from polaris.routing.astar import _ground_ratio as ratio
        _RATIO = np.asarray(ratio(get_grid()), dtype=np.float64)
    return _RATIO


def _retreat(sic: np.ndarray, nav: np.ndarray, vessel: VesselProfile) -> np.ndarray:
    """Hours from each navigable cell to the open sea; inf if cut off, NaN if not navigable."""
    grid = get_grid()
    ny, nx = nav.shape
    step = grid.cell_size_m / 1000.0
    # Hours per ground km in each cell, as the A* edge cost prices a step.
    hpk = (np.asarray(vessel.hours_per_km(np.nan_to_num(sic, nan=1.0)), dtype=np.float64)
           * _ground_ratio())
    idx = np.arange(ny * nx).reshape(ny, nx)
    src, dst, w = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), ny - max(0, dr)
        c0, c1 = max(0, -dc), nx - max(0, dc)
        a = (slice(r0, r1), slice(c0, c1))
        b = (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))
        ok = nav[a] & nav[b]
        length = step
        if dr and dc:
            # No corner cutting, exactly as A*: both orthogonal cells open.
            ok &= nav[r0 + dr:r1 + dr, c0:c1] & nav[r0:r1, c0 + dc:c1 + dc]
            length = step * np.sqrt(2.0)
        src.append(idx[a][ok])
        dst.append(idx[b][ok])
        w.append(length * 0.5 * (hpk[a][ok] + hpk[b][ok]))
    src = np.concatenate(src)
    dst = np.concatenate(dst)
    w = np.concatenate(w)
    graph = csr_matrix((w, (src, dst)), shape=(ny * nx, ny * nx))
    sea = open_sea(sic, nav)
    out = np.full(ny * nx, np.nan)
    flat_nav = nav.ravel()
    out[flat_nav] = np.inf
    sources = np.flatnonzero(sea.ravel())
    if sources.size:
        dist = dijkstra(graph, directed=False, indices=sources, min_only=True)
        reach = flat_nav & np.isfinite(dist)
        out[reach] = dist[reach]
    out[sea.ravel()] = 0.0
    return out.reshape(ny, nx)


def _key(sic, land_mask, valid_mask, vessel, footprint) -> tuple:
    return (hash(np.ascontiguousarray(sic).tobytes()),
            hash(np.ascontiguousarray(land_mask).tobytes()),
            hash(np.ascontiguousarray(valid_mask).tobytes()),
            vessel.ice_class, round(float(vessel.max_sic), 4),
            float(vessel.service_speed_kn),
            None if footprint is None else hash(np.ascontiguousarray(footprint).tobytes()))


def retreat_field(sic: np.ndarray, land_mask: np.ndarray, valid_mask: np.ndarray,
                  vessel: VesselProfile, footprint: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray]:
    """(retreat hours, pocket labels) for one day's field; cached by content.

    Pocket labels are the 4-connected components of navigable water; 0 is
    not navigable. Arrays are read-only: they are shared between callers.
    """
    key = _key(sic, land_mask, valid_mask, vessel, footprint)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    nav = navigable(sic, land_mask, valid_mask, vessel.max_sic, footprint)
    hours = _retreat(np.nan_to_num(sic, nan=1.0), nav, vessel).astype(np.float32)
    labels, _ = ndimage.label(nav, structure=_FOUR)
    hours.flags.writeable = False
    labels.flags.writeable = False
    with _LOCK:
        _CACHE[key] = (hours, labels)
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return hours, labels


def grounded_footprint(bergs: list[dict]) -> np.ndarray | None:
    """Cells inside a grounded berg's own half-length. None if there are none."""
    grounded = [b for b in bergs or [] if b.get("is_grounded")
                and b.get("lat") is not None and b.get("lon") is not None]
    if not grounded:
        return None
    grid = get_grid()
    lat, lon = grid.lat_lon
    out = np.zeros(grid.shape, dtype=bool)
    for b in grounded:
        radius = max(float(b.get("length_km") or 0.0), 0.0) / 2.0
        r, c = (int(v) for v in grid.lonlat_to_rowcol(float(b["lon"]), float(b["lat"])))
        out[r, c] = True                       # the berg's own cell, whatever its size
        if radius <= 0.0:
            continue
        reach = int(np.ceil(radius * 1000.0 / grid.cell_size_m)) + 1
        r0, r1 = max(r - reach, 0), min(r + reach + 1, grid.ny)
        c0, c1 = max(c - reach, 0), min(c + reach + 1, grid.nx)
        d = haversine_km(float(b["lon"]), float(b["lat"]), lon[r0:r1, c0:c1], lat[r0:r1, c0:c1])
        out[r0:r1, c0:c1] |= d <= radius
    return out


def escape_cost(hours: np.ndarray) -> np.ndarray:
    """Risk units added per cell: 0 within FREE_HOURS, ESCAPE_RISK from CAP_HOURS."""
    h = np.asarray(hours, dtype=np.float64)
    ramp = (np.where(np.isnan(h), 0.0, h) - FREE_HOURS) / (CAP_HOURS - FREE_HOURS)
    cost = ESCAPE_RISK * np.clip(ramp, 0.0, 1.0)     # inf clips to the full cost
    return np.where(np.isnan(h), 0.0, cost).astype(np.float32)


def arrival_leads(fields: dict[int, np.ndarray], lon: float, lat: float,
                  t0_hours: float, speed_kmh: float, offset_hours: float = 0.0
                  ) -> np.ndarray:
    """The lead each cell would be reached on: `timeaware.projected_field`'s rule."""
    from polaris.routing.timeaware import HOURS_PER_LEAD

    grid = get_grid()
    glat, glon = grid.lat_lon
    horizon = max(fields)
    arrive = t0_hours + haversine_km(lon, lat, glon, glat) / max(speed_kmh, 1e-3)
    return np.clip(np.floor((arrive - offset_hours) / HOURS_PER_LEAD), 0, horizon).astype(int)


def projected_retreat(fields: dict[int, np.ndarray], land_mask: np.ndarray,
                      valid_mask: np.ndarray, vessel: VesselProfile, lon: float,
                      lat: float, t0_hours: float = 0.0, offset_hours: float = 0.0,
                      footprint: np.ndarray | None = None) -> np.ndarray:
    """Each cell's retreat hours on the lead the ship would reach it."""
    lead = arrival_leads(fields, lon, lat, t0_hours, vessel.service_speed_kmh, offset_hours)
    out = np.full(lead.shape, np.nan, dtype=np.float32)
    for k in np.unique(lead):
        hours, _ = retreat_field(fields[int(k)], land_mask, valid_mask, vessel, footprint)
        mask = lead == k
        out[mask] = hours[mask]
    return out


def route_escape(readings: list[dict], fields: dict[int, np.ndarray],
                 land_mask: np.ndarray, valid_mask: np.ndarray, vessel: VesselProfile,
                 destination: tuple[float, float], footprint: np.ndarray | None = None
                 ) -> dict:
    """Retreat along a route at the times the hull reaches each leg.

    `readings` are `timeaware.arrival_readings`: the same legs, cells and
    lead days as the hull-limit check and the Polar Code. `destination` is
    (lon, lat). Legs past the horizon are unassessed.
    """
    grid = get_grid()
    d_r, d_c = (int(v) for v in grid.lonlat_to_rowcol(*destination))
    if not readings:
        return _summary([], 0.0)
    rows, cols = grid.lonlat_to_rowcol(np.array([r["lon"] for r in readings], dtype=float),
                                       np.array([r["lat"] for r in readings], dtype=float))
    legs, unassessed = [], 0.0
    by_lead: dict[int, tuple[np.ndarray, np.ndarray]] = {}   # one cache lookup per lead
    for rd, r, c in zip(readings, rows, cols):
        k = rd.get("lead_day")
        if k is None:
            unassessed += float(rd.get("distance_km") or 0.0)
            continue
        if k not in by_lead:
            by_lead[k] = retreat_field(fields[k], land_mask, valid_mask, vessel, footprint)
        hours, labels = by_lead[k]
        h = float(hours[int(r), int(c)])
        pocket = int(labels[int(r), int(c)])
        final = bool(pocket and not np.isfinite(h) and pocket == int(labels[d_r, d_c]))
        legs.append({"at_hours": float(rd["at_hours"]), "lead_day": int(k),
                     "lat": float(rd["lat"]), "lon": float(rd["lon"]),
                     "km": float(rd.get("distance_km") or 0.0),
                     "hours": None if np.isnan(h) else h, "final_approach": final})
    return _summary(legs, unassessed)


def _summary(legs: list[dict], unassessed_km: float) -> dict:
    judged = [g for g in legs if g["hours"] is not None and not g["final_approach"]]
    cut = [g for g in judged if not np.isfinite(g["hours"])]
    far = [g for g in judged if np.isfinite(g["hours"]) and g["hours"] >= CAP_HOURS]
    finite = [g for g in judged if np.isfinite(g["hours"])]
    worst = max(finite, key=lambda g: g["hours"]) if finite else None

    def point(g):
        return None if g is None else {
            "at_hours": round(g["at_hours"], 2), "lead_day": g["lead_day"],
            "lat": round(g["lat"], 4), "lon": round(g["lon"], 4),
            "hours": None if not np.isfinite(g["hours"]) else round(g["hours"], 2)}

    return {
        "method": ("Hours from each leg to the open sea (under 15% ice, joined to "
                   "the ocean) through water this hull may enter, on the forecast "
                   "for the time it gets there, at its own speed in that ice."),
        "cut_off": bool(cut),
        "cut_off_km": round(sum(g["km"] for g in cut), 1),
        "first_cut_off": point(cut[0]) if cut else None,
        "longest_hours": None if worst is None else round(worst["hours"], 2),
        "longest": point(worst),
        "km_beyond_a_day": round(sum(g["km"] for g in far), 1),
        "final_approach_km": round(sum(g["km"] for g in legs if g["final_approach"]), 1),
        "assessed_km": round(sum(g["km"] for g in legs if g["hours"] is not None), 1),
        "unassessed_km": round(unassessed_km, 1),
        "free_hours": FREE_HOURS, "cap_hours": CAP_HOURS,
    }
