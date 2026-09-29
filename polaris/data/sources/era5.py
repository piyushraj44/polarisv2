"""ERA5 surface forcing via the Copernicus Climate Data Store.

Variables: 10 m u/v wind, 2 m temperature, mean sea-level pressure.

Scale choices, made deliberately for a hackathon-scale demonstrator:

* 1.0 deg horizontal resolution rather than the native 0.25 deg. The four
  fields we use are smooth at synoptic scale, and 0.25 deg over three years
  would be ~1.3 GB of download on a queue we do not control. Documented as a
  limitation rather than hidden.
* One snapshot per day at 12:00 UTC rather than a 24-hour mean. Halves the
  request and keeps the daily cadence aligned with the NSIDC daily product.

Auth: a free CDS account. Put the API token in CDS_API_KEY; see `.env.example`.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.grid import get_grid
from polaris.logging_conf import get_logger

log = get_logger(__name__)

DATASET = "reanalysis-era5-single-levels"
VARIABLES = {
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "2m_temperature": "t2m",
    "mean_sea_level_pressure": "msl",
}
AREA = [-40, -180, -90, 180]   # N, W, S, E
GRID_RES = [1.0, 1.0]
SNAPSHOT_HOUR = "12:00"


class ERA5Unavailable(RuntimeError):
    """Raised when ERA5 cannot be fetched."""


def _client():
    import cdsapi

    if not settings.cds_api_key:
        raise ERA5Unavailable("CDS_API_KEY is not configured.")
    return cdsapi.Client(url=settings.cds_api_url, key=settings.cds_api_key,
                         quiet=True, progress=False)


def download(start: date, end: date, out_dir: Path | None = None) -> list[Path]:
    """Download ERA5, one request per calendar year. Returns local NetCDF paths.

    Years already present on disk are skipped, so an interrupted download can
    be resumed by re-running the same command.
    """
    out_dir = out_dir or (settings.raw_dir / "era5")
    out_dir.mkdir(parents=True, exist_ok=True)

    client = _client()
    paths: list[Path] = []
    for year in range(start.year, end.year + 1):
        target = out_dir / f"era5_sh_{year}.nc"
        if target.exists() and target.stat().st_size > 10_000:
            log.info("ERA5 %d already cached (%s)", year, target.name)
            paths.append(target)
            continue

        months = [f"{m:02d}" for m in range(1, 13)]
        if year == start.year:
            months = [m for m in months if int(m) >= start.month]
        if year == end.year:
            months = [m for m in months if int(m) <= end.month]

        request = {
            "product_type": ["reanalysis"],
            "variable": list(VARIABLES.keys()),
            "year": [str(year)],
            "month": months,
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [SNAPSHOT_HOUR],
            "area": AREA,
            "grid": GRID_RES,
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        log.info("Submitting ERA5 request for %d (this may queue at CDS)", year)
        try:
            client.retrieve(DATASET, request, str(target))
        except Exception as exc:
            log.warning("ERA5 %d request failed: %s", year, exc)
            continue
        if target.exists():
            paths.append(target)

    if not paths:
        raise ERA5Unavailable("No ERA5 files were retrieved.")
    return paths


def _canonical_name(ds, wanted: str) -> str | None:
    """CDS renames variables between backends; match loosely."""
    for name in ds.data_vars:
        if name == wanted or name.lower().startswith(wanted):
            return str(name)
    aliases = {
        "u10": ("u10", "10u", "eastward_wind"),
        "v10": ("v10", "10v", "northward_wind"),
        "t2m": ("t2m", "2t", "air_temperature"),
        "msl": ("msl", "mean_sea_level_pressure"),
    }
    for name in ds.data_vars:
        if str(name).lower() in aliases.get(wanted, ()):
            return str(name)
    return None


class _BilinearWeights:
    """Precomputed bilinear interpolation from the ERA5 lat/lon grid.

    The target points never move, so the weights are built once and reused for
    every timestep and every variable. Building a fresh interpolator per field
    would mean thousands of constructions for a three-year window.
    """

    def __init__(self, src_lat: np.ndarray, src_lon: np.ndarray) -> None:
        grid = get_grid()
        glat, glon = grid.lat_lon
        self.shape = grid.shape

        self.lat_order = np.argsort(src_lat)
        lat_s = src_lat[self.lat_order]

        # Normalise to [-180, 180) and pad both ends so the antimeridian
        # interpolates instead of clamping.
        lon_norm = ((src_lon + 180.0) % 360.0) - 180.0
        self.lon_order = np.argsort(lon_norm)
        lon_s = lon_norm[self.lon_order]
        pad_lon = np.concatenate(([lon_s[-1] - 360.0], lon_s, [lon_s[0] + 360.0]))

        qlat = np.clip(glat.ravel(), lat_s[0], lat_s[-1])
        qlon = np.clip(glon.ravel(), pad_lon[0], pad_lon[-1])

        self.iy = np.clip(np.searchsorted(lat_s, qlat) - 1, 0, len(lat_s) - 2)
        self.ix = np.clip(np.searchsorted(pad_lon, qlon) - 1, 0, len(pad_lon) - 2)
        wy = ((qlat - lat_s[self.iy]) /
              (lat_s[self.iy + 1] - lat_s[self.iy])).astype(np.float32)
        wx = ((qlon - pad_lon[self.ix]) /
              (pad_lon[self.ix + 1] - pad_lon[self.ix])).astype(np.float32)

        self.w00 = (1.0 - wy) * (1.0 - wx)
        self.w01 = (1.0 - wy) * wx
        self.w10 = wy * (1.0 - wx)
        self.w11 = wy * wx
        self.signature = (tuple(np.round(src_lat, 4)), tuple(np.round(src_lon, 4)))

    def apply(self, plane: np.ndarray) -> np.ndarray:
        p = plane[self.lat_order][:, self.lon_order]
        p = np.concatenate([p[:, -1:], p, p[:, :1]], axis=1)
        vals = (self.w00 * p[self.iy, self.ix]
                + self.w01 * p[self.iy, self.ix + 1]
                + self.w10 * p[self.iy + 1, self.ix]
                + self.w11 * p[self.iy + 1, self.ix + 1])
        return vals.reshape(self.shape).astype(np.float32)


def read_and_regrid(files: list[Path]) -> tuple[list[date], dict[str, np.ndarray]]:
    """Read ERA5 files and bilinearly interpolate onto the master grid.

    Files are opened one at a time and concatenated in date order. We
    deliberately avoid `open_mfdataset`, which pulls in dask for no benefit at
    this data volume.

    Returns (dates, {"u10": [T,ny,nx], "v10": ..., "t2m": ..., "msl": ...}).
    """
    import pandas as pd
    import xarray as xr

    if not files:
        raise ERA5Unavailable("No ERA5 files to read.")

    weights: _BilinearWeights | None = None
    all_dates: list[date] = []
    chunks: dict[str, list[np.ndarray]] = {s: [] for s in VARIABLES.values()}

    for path in sorted(files):
        with xr.open_dataset(path, engine="netcdf4", decode_timedelta=False) as ds:
            time_name = "valid_time" if "valid_time" in ds.coords else "time"
            times = pd.to_datetime(ds[time_name].values)
            lat_name = "latitude" if "latitude" in ds.coords else "lat"
            lon_name = "longitude" if "longitude" in ds.coords else "lon"
            src_lat = np.asarray(ds[lat_name].values, dtype=float)
            src_lon = np.asarray(ds[lon_name].values, dtype=float)

            if weights is None:
                weights = _BilinearWeights(src_lat, src_lon)
            elif weights.signature != (tuple(np.round(src_lat, 4)),
                                       tuple(np.round(src_lon, 4))):
                raise ERA5Unavailable(
                    f"{path.name} is on a different lat/lon grid than the "
                    "earlier files; re-download with a consistent request."
                )

            for cds_name, short in VARIABLES.items():
                var = _canonical_name(ds, short)
                if var is None:
                    raise ERA5Unavailable(
                        f"Variable {short} ({cds_name}) missing from {path.name}.")
                cube = np.squeeze(np.asarray(ds[var].values, dtype=np.float32))
                if cube.ndim == 2:
                    cube = cube[None, ...]
                chunks[short].append(
                    np.stack([weights.apply(cube[t]) for t in range(cube.shape[0])]))

            all_dates.extend(t.date() for t in times)
        log.info("Regridded ERA5 %s (%d steps)", path.name, len(times))

    order = np.argsort(np.array(all_dates))
    dates = [all_dates[i] for i in order]
    out = {short: np.concatenate(parts)[order] for short, parts in chunks.items()}
    log.info("ERA5 ready: %d days %s..%s", len(dates), dates[0], dates[-1])
    return dates, out
