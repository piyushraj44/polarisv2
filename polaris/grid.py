"""The POLARIS master grid.

Every raster in this system lives on exactly one grid: the native NSIDC
Southern-Hemisphere polar-stereographic sea-ice grid at 25 km.

    shape        (ny, nx) = (332, 316)
    cell size    25 000 m
    extent       x in [-3 950 000, 3 950 000], y in [-3 950 000, 4 350 000]
    CRS          EPSG:3412 (NSIDC Sea Ice Polar Stereographic South)

Note on the CRS. The planning documents named EPSG:3031. EPSG:3031 is the
*SCAR* Antarctic polar stereographic: WGS-84 ellipsoid, true scale at 71 S.
The NSIDC passive-microwave sea-ice grids are distributed on EPSG:3412:
Hughes-1980 ellipsoid, true scale at 70 S. Using 3031 to index a 3412 raster
misplaces every cell by a few kilometres. We therefore use 3412 as the
authoritative grid CRS and emit WGS-84 latitude/longitude in every API
response, so no client ever has to know which projection we used internally.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer

GRID_CRS = "EPSG:3412"
GEODETIC_CRS = "EPSG:4326"

NY = 332
NX = 316
CELL_SIZE_M = 25_000.0
X_MIN = -3_950_000.0
Y_MAX = 4_350_000.0

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class MasterGrid:
    """Immutable description of the master grid plus cached coordinates."""

    ny: int = NY
    nx: int = NX
    cell_size_m: float = CELL_SIZE_M
    x_min: float = X_MIN
    y_max: float = Y_MAX

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def x_centers(self) -> np.ndarray:
        return self.x_min + self.cell_size_m * (np.arange(self.nx) + 0.5)

    @property
    def y_centers(self) -> np.ndarray:
        return self.y_max - self.cell_size_m * (np.arange(self.ny) + 0.5)

    @functools.cached_property
    def xx_yy(self) -> tuple[np.ndarray, np.ndarray]:
        xx, yy = np.meshgrid(self.x_centers, self.y_centers)
        return xx, yy

    @functools.cached_property
    def lat_lon(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-cell centre latitude and longitude, shape (ny, nx)."""
        xx, yy = self.xx_yy
        tf = Transformer.from_crs(GRID_CRS, GEODETIC_CRS, always_xy=True)
        lon, lat = tf.transform(xx, yy)
        return lat.astype(np.float32), lon.astype(np.float32)

    @property
    def lat(self) -> np.ndarray:
        return self.lat_lon[0]

    @property
    def lon(self) -> np.ndarray:
        return self.lat_lon[1]

    # ------------------------------------------------------------- mapping ---
    def lonlat_to_rowcol(
        self, lon: float | np.ndarray, lat: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nearest grid indices for geodetic coordinates. Clipped to the grid."""
        tf = _fwd_transformer()
        x, y = tf.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        col = np.floor((np.asarray(x) - self.x_min) / self.cell_size_m).astype(int)
        row = np.floor((self.y_max - np.asarray(y)) / self.cell_size_m).astype(int)
        return np.clip(row, 0, self.ny - 1), np.clip(col, 0, self.nx - 1)

    def rowcol_to_lonlat(
        self, row: int | np.ndarray, col: int | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Geodetic centre coordinates of the given cells."""
        row = np.asarray(row)
        col = np.asarray(col)
        x = self.x_min + self.cell_size_m * (col + 0.5)
        y = self.y_max - self.cell_size_m * (row + 0.5)
        tf = _inv_transformer()
        lon, lat = tf.transform(x, y)
        return np.asarray(lon), np.asarray(lat)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.ny and 0 <= col < self.nx

    def contains_lonlat(self, lon: float, lat: float) -> bool:
        """True when the point falls inside the projected grid extent."""
        tf = _fwd_transformer()
        x, y = tf.transform(lon, lat)
        return (
            self.x_min <= x <= self.x_min + self.nx * self.cell_size_m
            and self.y_max - self.ny * self.cell_size_m <= y <= self.y_max
        )


@functools.lru_cache(maxsize=1)
def _fwd_transformer() -> Transformer:
    return Transformer.from_crs(GEODETIC_CRS, GRID_CRS, always_xy=True)


@functools.lru_cache(maxsize=1)
def _inv_transformer() -> Transformer:
    return Transformer.from_crs(GRID_CRS, GEODETIC_CRS, always_xy=True)


@functools.lru_cache(maxsize=1)
def get_grid() -> MasterGrid:
    return MasterGrid()


def crs_wkt() -> str:
    return CRS.from_user_input(GRID_CRS).to_wkt()


# ------------------------------------------------------------------ geodesy ---
def haversine_km(
    lon1: float | np.ndarray,
    lat1: float | np.ndarray,
    lon2: float | np.ndarray,
    lat2: float | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in kilometres. Vectorised."""
    lon1, lat1, lon2, lat2 = map(np.radians, (np.asarray(lon1, dtype=float),
                                              np.asarray(lat1, dtype=float),
                                              np.asarray(lon2, dtype=float),
                                              np.asarray(lat2, dtype=float)))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def displace_lonlat(
    lon: float, lat: float, u_ms: float, v_ms: float, seconds: float
) -> tuple[float, float]:
    """Advance a point by an eastward/northward velocity for `seconds`.

    A local tangent-plane step. Accurate for the sub-degree daily displacements
    an iceberg makes; we are not integrating around the pole.
    """
    dy_km = v_ms * seconds / 1000.0
    dx_km = u_ms * seconds / 1000.0
    new_lat = lat + dy_km / 111.32
    coslat = max(np.cos(np.radians(np.clip(new_lat, -89.9, 89.9))), 1e-6)
    new_lon = lon + dx_km / (111.32 * coslat)
    if new_lon > 180.0:
        new_lon -= 360.0
    elif new_lon < -180.0:
        new_lon += 360.0
    return float(new_lon), float(np.clip(new_lat, -89.9, 89.9))
