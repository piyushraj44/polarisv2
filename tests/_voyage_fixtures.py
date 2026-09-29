"""Deterministic hazard scenarios for the voyage engine.

A synthetic forecast with exactly the interface of
`polaris.voyage.forecast.VoyageForecast`, built on the real grid over open
water, so each test can put a berg or a band of ice precisely where and WHEN
it wants. Nothing here touches production forecast data: the spec for this
work is explicit that a demo hazard must never be manufactured by altering
the real forecast, and a test fixture is the sanctioned alternative.

Scenario shape: a vessel sails due east along grid row 150 from column 90 to
column 170, about 2,000 km, roughly 90 hours for a 12 kn hull in open water.
Everything happens well inside a 7-day horizon unless a test shrinks it.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from polaris.db.models import IceClass
from polaris.grid import get_grid
from polaris.routing.alternatives import plan_routes
from polaris.routing.vessels import VesselProfile
from polaris.voyage.forecast import VoyageForecast, _interp_track

DEPARTURE = date(2023, 12, 15)
ROW, COL_A, COL_B = 150, 90, 170


def lonlat(row: int, col: int) -> tuple[float, float]:
    lon, lat = get_grid().rowcol_to_lonlat(np.array([row]), np.array([col]))
    return float(lon[0]), float(lat[0])


def vessel(ice_class=IceClass.PC5) -> VesselProfile:
    return VesselProfile(ship_id="TEST", name="Test Vessel", ice_class=ice_class,
                         length_m=100.0, draft_m=7.0, service_speed_kn=12.0,
                         base_fuel_tph=1.1)


def open_water() -> np.ndarray:
    return np.zeros(get_grid().shape, dtype=np.float32)


def berg(iceberg_id: str, row: int, col: int, length_km: float = 10.0,
         r50: float = 10.0, r90: float = 20.0):
    """A stationary berg: catalogue entry plus its (track, posterior)."""
    lon, lat = lonlat(row, col)
    entry = {"iceberg_id": iceberg_id, "lat": lat, "lon": lon,
             "length_km": length_km, "width_km": length_km / 2,
             "draft_m": 200.0, "is_grounded": False}
    track = [{"lead_day": d, "lat": lat, "lon": lon} for d in range(1, 8)]
    post = [{"lead_day": d, "r50_km": r50, "r90_km": r90} for d in range(1, 8)]
    return entry, (track, post)


class SyntheticForecast(VoyageForecast):
    """VoyageForecast's interface, with every input supplied by the test."""

    def __init__(self, fields: dict[int, np.ndarray] | None = None,
                 bergs: list | None = None, issued_offset_days: int = 0,
                 horizon_days: int = 7, departure: date = DEPARTURE):
        grid = get_grid()
        self.service = None
        self.departure = departure
        self.issued = departure + timedelta(days=issued_offset_days)
        self.offset_hours = 24.0 * issued_offset_days
        self.horizon_days = horizon_days
        self.horizon_hours = self.offset_hours + 24.0 * (horizon_days + 1)
        self.model_version = "synthetic"
        self.land_mask = np.zeros(grid.shape, dtype=bool)
        self.valid_mask = np.ones(grid.shape, dtype=bool)
        base = open_water()
        fields = fields or {}
        self._fields = {k: fields.get(k, base) for k in range(horizon_days + 1)}
        bergs = bergs or []
        self.bergs_now = [entry for entry, _ in bergs]
        self._tracks = {entry["iceberg_id"]: tp for entry, tp in bergs}
        self.provider_calls = 0

    def provider(self, berg_id: str):
        self.provider_calls += 1
        return self._tracks.get(berg_id, ([], []))

    def berg_positions_at(self, hours: float):
        rel = hours - self.offset_hours
        positions, sizes, ids = [], [], []
        for b in self.bergs_now:
            track, _ = self._tracks.get(b["iceberg_id"], ([], []))
            lat, lon = _interp_track(track, (b["lat"], b["lon"]), max(rel, 0.0))
            positions.append((lon, lat))
            sizes.append(float(b["length_km"]))
            ids.append(b["iceberg_id"])
        return positions, sizes, ids


def planned_segments(v: VesselProfile, objective: str = "BALANCED",
                     row: int = ROW, col_a: int = COL_A, col_b: int = COL_B) -> list[dict]:
    """The route the planner gives on open water, as the console would send it."""
    grid = get_grid()
    opt = plan_routes(open_water(), np.zeros(grid.shape, dtype=bool),
                      np.ones(grid.shape, dtype=bool), v,
                      lonlat(row, col_a), lonlat(row, col_b),
                      profiles=[objective], simplify=False)[0]
    return [s.as_dict() for s in opt.score.segments]


def endpoints(row: int = ROW, col_a: int = COL_A, col_b: int = COL_B):
    return lonlat(row, col_a), lonlat(row, col_b)


def ice_wall(col0: int, col1: int, sic: float = 0.99) -> np.ndarray:
    """A band of ice across every row between two columns."""
    f = open_water()
    f[:, col0:col1] = sic
    return f
