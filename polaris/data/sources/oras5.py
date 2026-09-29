"""ORAS5 ocean reanalysis: the real current field under the icebergs.

Why this module exists
----------------------
The iceberg force balance in `polaris.ml.drift.physics` collapses to

    Ui = (Uw + alpha * Ua) / (1 + alpha),     alpha ~ 0.0166

so a tabular berg inherits 98.4% of the *water* velocity and only 1.6% of the
wind. The water term is therefore not a detail, it is the model. Until this
module existed that term came from `climatological_current()`, three Gaussian
bumps in latitude with no time dependence at all. Two consequences, both
measurable in `exports/iceberg_drift_feature_importance.csv`:

  * `u_physics` and `v_physics` are the top two features of the residual
    learner by a factor of ~12 over everything else combined, and both are
    almost entirely a closed-form function of latitude,
  * the `u_current` / `v_current` / `current_speed` columns carry no
    information the model does not already have from `lat` / `lon`, because
    they are a deterministic transform of position.

ORAS5 replaces that with an assimilating ocean reanalysis.

Source
------
Copernicus Climate Data Store, dataset `reanalysis-oras5`, which uses the same
free CDS account already configured for ERA5 (`CDS_API_KEY`). No new
credential is required.

    product_type        operational (2015->) | consolidated (1958-2014)
    vertical_resolution all_levels  (ocean velocity is 3D only; there is no
                                     surface-only option for velocity)
    variable            rotated_zonal_velocity, rotated_meridional_velocity

We take the *rotated* pair deliberately. ORAS5 runs on the ORCA025 tripolar
grid, and `zonal_velocity` / `meridional_velocity` are components along the
model's own curvilinear axes. The `rotated_*` pair is resolved onto true east
and true north, which is what a lat/lon force balance needs. Using the
unrotated pair would silently shear every drift vector.

Volume, and how this module keeps it bounded
--------------------------------------------
ORAS5 has no server-side spatial or vertical subsetting: a request returns the
global field on all 75 levels. One variable-month is ~1442 x 1021 x 75 float32,
about 440 MB raw. The full 3-year window for both components is therefore tens
of GB, which is not something this project should carry.

So this module never keeps a raw file. For each (variable, year) it downloads,
immediately reduces to
    Southern Ocean only (lat <= -35), depth-averaged over iceberg keel bands,
    regridded onto the 332 x 316 POLARIS grid,
and then deletes the raw download. Peak disk is one raw file; the cached
product is ~40 MB.

What is produced
----------------
`data/processed/oras5_currents.npz` holding, per calendar month and per
reference draft, the mean current over 0 -> draft:

    u[12, n_draft, 332, 316], v[...], plus coverage counts.

That is a genuine upgrade on three axes at once: the field is observationally
constrained rather than invented, it varies through the seasonal cycle, and it
is resolved in depth, so a 400 m keel is forced by the water it actually sits
in rather than by the surface.

Honest limitations, kept visible rather than buried
---------------------------------------------------
  * ORAS5 is monthly. This module builds a month-of-year climatology over the
    requested years, so the field has a seasonal cycle but no interannual or
    eddy-resolving variability. It is a climatology, but a measured one.
  * The rotated velocities are archived on the C-grid U and V points. We
    regrid each independently onto cell centres, which leaves a half-cell
    (~6-12 km) stagger relative to a formally collocated field. That is below
    the 25 km grid spacing and is not corrected.
  * Below-bathymetry and land cells are NaN in the source and are excluded
    from both the depth average and the neighbour search.
"""

from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.grid import get_grid
from polaris.logging_conf import get_logger

log = get_logger(__name__)

DATASET = "reanalysis-oras5"

# CDS variable -> the NetCDF short name ORAS5 ships it under.
VARIABLES = {
    "rotated_zonal_velocity": "vozocrte",
    "rotated_meridional_velocity": "vomecrtn",
}

# ORAS5 splits at 2015. Anything from 2015 on is the operational stream.
CONSOLIDATED_LAST_YEAR = 2014

# Only the Southern Ocean is ever retained. -35 is well north of the master
# grid's northern edge, so nothing the grid can address is cut off.
LAT_CUTOFF = -35.0

# Reference keel depths, metres. For each we store the mean current over
# 0 -> draft, which is the quantity the water-drag term actually integrates.
# The span covers `BergGeometry.from_size`, which clips draft to [60, 400] m.
DRAFT_LEVELS: tuple[float, ...] = (30.0, 60.0, 120.0, 250.0, 400.0)

# Inverse-distance regridding. ORAS5 is ~14-28 km in the Southern Ocean against
# our 25 km cells, so a handful of neighbours is the right amount of smoothing.
IDW_NEIGHBOURS = 4
IDW_MAX_DIST_KM = 80.0

CACHE_NAME = "oras5_currents.npz"
SEAICE_CACHE_NAME = "oras5_seaice.npz"

# Sea-ice fields, all `single_level` and therefore 2-D: about 1/75th the size
# of one 3-D ocean-velocity field. The whole set for a year is a few hundred
# MB against the ocean job's several GB.
#
# These exist for besetment, not for drift. A vessel is trapped when pack ice
# CONVERGES on it, and convergence is the divergence of the ice drift field:
# div(u_ice) < 0 means ice is piling up. The besetment detector currently has
# no convergence term at all and infers closure from concentration change,
# which is a proxy for the mechanism rather than the mechanism.
SEAICE_VARIABLES = {
    "sea_ice_zonal_velocity": "iicevelu",
    "sea_ice_meridional_velocity": "iicevelv",
    "sea_ice_concentration": "ileadfra",
    "sea_ice_thickness": "iicethic",
}
SEAICE_SHORT = tuple(SEAICE_VARIABLES.values())


class ORAS5Unavailable(RuntimeError):
    """Raised when ORAS5 cannot be fetched or read."""


def _client():
    import cdsapi

    if not settings.cds_api_key:
        raise ORAS5Unavailable("CDS_API_KEY is not configured.")
    return cdsapi.Client(url=settings.cds_api_url, key=settings.cds_api_key,
                         quiet=True, progress=False)


def _product_type(year: int) -> str:
    return "consolidated" if year <= CONSOLIDATED_LAST_YEAR else "operational"


# ------------------------------------------------------------- download ---
def download_year(variable: str, year: int, out_dir: Path) -> Path:
    """Fetch one variable for one whole year. Returns the downloaded archive.

    One request per (variable, year) is the compromise that keeps each CDS job
    small enough to come back in reasonable time while still amortising the
    queue wait over twelve months.
    """
    if variable not in VARIABLES:
        raise ORAS5Unavailable(f"Unknown ORAS5 variable {variable!r}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"oras5_{VARIABLES[variable]}_{year}.zip"
    if target.exists() and target.stat().st_size > 100_000:
        log.info("ORAS5 %s %d already cached (%s)", variable, year, target.name)
        return target

    request = {
        "product_type": [_product_type(year)],
        "vertical_resolution": "all_levels",
        "variable": [variable],
        "year": [str(year)],
        "month": [f"{m:02d}" for m in range(1, 13)],
    }
    log.info("Submitting ORAS5 request: %s %d (queues at CDS; the archive is "
             "large because ORAS5 has no server-side subsetting)", variable, year)
    _client().retrieve(DATASET, request, str(target))
    if not target.exists():
        raise ORAS5Unavailable(f"ORAS5 {variable} {year} did not download.")
    return target


def _member_files(archive: Path, work_dir: Path) -> list[Path]:
    """Return the NetCDF members of a CDS delivery, extracting if zipped."""
    if archive.suffix.lower() != ".zip":
        return [archive]
    work_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".nc"):
                continue
            dest = work_dir / Path(name).name
            if not dest.exists():
                with zf.open(name) as src, open(dest, "wb") as fh:
                    fh.write(src.read())
            out.append(dest)
    if not out:
        raise ORAS5Unavailable(f"No NetCDF members inside {archive.name}.")
    return sorted(out)


# ------------------------------------------------------------ regridding ---
def _unit_sphere(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Lat/lon in degrees -> unit-sphere xyz.

    Chordal distance on the sphere is monotonic in great-circle distance, so a
    Euclidean KD-tree over these points gives correct nearest neighbours with
    no antimeridian seam and no polar singularity. A tree built on raw lon/lat
    would have both.
    """
    la, lo = np.radians(lat), np.radians(lon)
    cl = np.cos(la)
    return np.column_stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)])


class _Regridder:
    """Inverse-distance interpolation from scattered ORCA025 points.

    Built once per run from the source mask and reused for every month and
    both velocity components. Only wet points are ever inserted, so land and
    sub-bathymetry cells cannot bleed into an ocean value.
    """

    def __init__(self, src_lat: np.ndarray, src_lon: np.ndarray) -> None:
        from scipy.spatial import cKDTree

        grid = get_grid()
        self.shape = grid.shape
        glat, glon = grid.lat_lon

        tree = cKDTree(_unit_sphere(src_lat, src_lon))
        q = _unit_sphere(glat.ravel(), glon.ravel())
        k = min(IDW_NEIGHBOURS, len(src_lat))
        chord, idx = tree.query(q, k=k)
        if k == 1:
            chord, idx = chord[:, None], idx[:, None]

        # Chord length -> great-circle km, then drop neighbours that are too
        # far to be evidence about this cell.
        km = 2.0 * 6371.0088 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        w = 1.0 / np.maximum(km, 1.0) ** 2
        w[km > IDW_MAX_DIST_KM] = 0.0

        self.idx = idx
        self.wsum = w.sum(axis=1)
        self.w = np.divide(w, self.wsum[:, None],
                           out=np.zeros_like(w), where=self.wsum[:, None] > 0)
        self.valid = self.wsum > 0

    def apply(self, values: np.ndarray) -> np.ndarray:
        """Interpolate one flat array of wet-point values onto the grid."""
        out = np.full(self.idx.shape[0], np.nan, dtype=np.float32)
        gathered = values[self.idx]
        out[self.valid] = (self.w[self.valid] * gathered[self.valid]).sum(axis=1)
        return out.reshape(self.shape)


# ------------------------------------------------------------- reduction ---
def _find(ds, candidates: tuple[str, ...]) -> str | None:
    names = {str(n).lower(): str(n) for n in list(ds.variables) + list(ds.coords)}
    for c in candidates:
        if c in names:
            return names[c]
    return None


def _depth_mean_to_drafts(cube: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Thickness-weighted mean of a [nz, ...] cube over 0 -> each draft.

    Returns [n_draft, ...]. NaN levels (land, below bathymetry) are dropped
    from both numerator and denominator, so a shelf cell shallower than the
    draft averages over the water that is actually there rather than being
    poisoned to NaN.
    """
    # Level thicknesses from the midpoint depths.
    edges = np.zeros(len(depth) + 1)
    edges[1:-1] = 0.5 * (depth[:-1] + depth[1:])
    edges[-1] = depth[-1] + (depth[-1] - edges[-2])
    thick_full = np.diff(edges)

    wet = np.isfinite(cube)
    filled = np.where(wet, cube, 0.0)

    out = np.full((len(DRAFT_LEVELS),) + cube.shape[1:], np.nan, dtype=np.float32)
    for i, draft in enumerate(DRAFT_LEVELS):
        # Partial thickness for the level straddling the keel bottom.
        overlap = np.clip(draft - edges[:-1], 0.0, thick_full)
        if overlap.sum() <= 0:
            continue
        shape = (-1,) + (1,) * (cube.ndim - 1)
        w = overlap.reshape(shape)
        num = (filled * w).sum(axis=0)
        den = (wet * w).sum(axis=0)
        out[i] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return out


def _reduce_member(path: Path, short: str,
                   regridder: _Regridder | None) -> tuple[int, np.ndarray, _Regridder]:
    """Read one monthly ORAS5 file and reduce it to [n_draft, ny, nx].

    Returns (month, field, regridder). The regridder is built on first call
    from the wet mask of the surface level and reused thereafter.
    """
    import xarray as xr

    with xr.open_dataset(path, engine="netcdf4", decode_timedelta=False) as ds:
        var = _find(ds, (short, short.lower()))
        if var is None:
            # Fall back to the only 3D data variable present.
            cands = [str(n) for n in ds.data_vars
                     if ds[n].ndim >= 3 and "nav" not in str(n).lower()]
            if not cands:
                raise ORAS5Unavailable(f"No velocity variable found in {path.name}.")
            var = cands[0]

        lat_name = _find(ds, ("nav_lat", "latitude", "lat"))
        lon_name = _find(ds, ("nav_lon", "longitude", "lon"))
        dep_name = _find(ds, ("deptht", "depthu", "depthv", "depth", "olevel"))
        if lat_name is None or lon_name is None or dep_name is None:
            raise ORAS5Unavailable(
                f"{path.name} lacks nav_lat/nav_lon/depth coordinates.")

        lat2d = np.asarray(ds[lat_name].values, dtype=np.float32)
        lon2d = np.asarray(ds[lon_name].values, dtype=np.float32)
        depth = np.asarray(ds[dep_name].values, dtype=float).ravel()

        cube = np.squeeze(np.asarray(ds[var].values, dtype=np.float32))
        if cube.ndim != 3:
            raise ORAS5Unavailable(
                f"{path.name}: expected [depth, y, x], got shape {cube.shape}.")

        month = _month_of(ds, path)

    # ORAS5 marks land with 0.0 as often as with a fill value; a velocity of
    # exactly zero through the whole column is land, not a still ocean.
    cube = np.where(np.isfinite(cube), cube, np.nan)
    allzero = np.nansum(np.abs(cube), axis=0) == 0.0
    cube[:, allzero] = np.nan

    # Keep only rows that touch the Southern Ocean before anything expensive.
    keep_rows = np.any(lat2d <= LAT_CUTOFF, axis=1)
    lat2d, lon2d, cube = lat2d[keep_rows], lon2d[keep_rows], cube[:, keep_rows]

    banded = _depth_mean_to_drafts(cube, depth)          # [n_draft, y, x]

    south = (lat2d <= LAT_CUTOFF).ravel()
    surf_wet = np.isfinite(banded[0]).ravel() & south
    if not surf_wet.any():
        raise ORAS5Unavailable(f"{path.name}: no wet Southern Ocean cells.")

    if regridder is None:
        regridder = _Regridder(lat2d.ravel()[surf_wet], lon2d.ravel()[surf_wet])

    out = np.stack([regridder.apply(np.nan_to_num(b.ravel()[surf_wet]))
                    for b in banded])
    return month, out, regridder


def _month_of(ds, path: Path) -> int:
    """Calendar month for a monthly ORAS5 file, from the time axis or name."""
    import pandas as pd

    for cand in ("time_counter", "time", "time_centered"):
        if cand in ds.coords or cand in ds.variables:
            try:
                return int(pd.to_datetime(np.asarray(ds[cand].values).ravel()[0]).month)
            except Exception:  # noqa: BLE001 - fall through to the filename
                break
    for token in path.stem.split("_"):
        if len(token) == 6 and token.isdigit():
            return int(token[4:6])
    raise ORAS5Unavailable(f"Cannot determine the month of {path.name}.")


# ------------------------------------------------------------ build cache ---
def build_climatology(years: list[int] | None = None,
                      keep_raw: bool = False) -> Path:
    """Download, reduce and cache the month-of-year ORAS5 current climatology.

    Each (variable, year) archive is deleted as soon as it has been reduced,
    unless `keep_raw` is set. Returns the path to the cached npz.
    """
    years = years or sorted({settings.train_start.year, settings.train_end.year,
                             settings.val_end.year, settings.test_end.year})
    grid = get_grid()
    ny, nx = grid.shape
    nd = len(DRAFT_LEVELS)

    acc = {c: np.zeros((12, nd, ny, nx), dtype=np.float64) for c in ("u", "v")}
    cnt = {c: np.zeros((12, nd, ny, nx), dtype=np.int32) for c in ("u", "v")}

    raw_dir = settings.raw_dir / "oras5"
    work_dir = raw_dir / "_unpacked"
    regridder: _Regridder | None = None

    for variable, short in VARIABLES.items():
        comp = "u" if "zonal" in variable else "v"
        for year in years:
            archive = download_year(variable, year, raw_dir)
            members = _member_files(archive, work_dir)
            for member in members:
                month, field, regridder = _reduce_member(member, short, regridder)
                ok = np.isfinite(field)
                acc[comp][month - 1][ok] += field[ok]
                cnt[comp][month - 1][ok] += 1
                member.unlink(missing_ok=True)
            log.info("ORAS5 reduced %s %d (%d months)", variable, year, len(members))
            if not keep_raw:
                archive.unlink(missing_ok=True)

    out = {}
    for comp in ("u", "v"):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cnt[comp] > 0, acc[comp] / np.maximum(cnt[comp], 1), np.nan)
        out[comp] = mean.astype(np.float32)
        out[f"{comp}_count"] = cnt[comp]

    dest = settings.processed_dir / CACHE_NAME
    np.savez_compressed(
        dest, drafts=np.asarray(DRAFT_LEVELS, dtype=np.float32),
        years=np.asarray(years, dtype=np.int32), **out)
    covered = float(np.isfinite(out["u"][:, 0]).mean())
    log.info("ORAS5 climatology cached at %s (%.1f%% of grid cells wet)",
             dest, 100.0 * covered)
    return dest


# ---------------------------------------------------------- sea ice (2D) ---
def download_seaice_year(year: int, out_dir: Path) -> Path:
    """Fetch every sea-ice field for one year in a single request.

    These are `single_level` and therefore 2-D, so all four variables for
    twelve months come to a few hundred MB rather than the several GB one
    3-D ocean variable costs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"oras5_seaice_{year}.zip"
    if target.exists() and target.stat().st_size > 100_000:
        log.info("ORAS5 sea ice %d already cached (%s)", year, target.name)
        return target

    request = {
        "product_type": [_product_type(year)],
        "vertical_resolution": "single_level",
        "variable": list(SEAICE_VARIABLES),
        "year": [str(year)],
        "month": [f"{m:02d}" for m in range(1, 13)],
    }
    log.info("Submitting ORAS5 sea-ice request for %d (4 variables, 2-D)", year)
    _client().retrieve(DATASET, request, str(target))
    if not target.exists():
        raise ORAS5Unavailable(f"ORAS5 sea ice {year} did not download.")
    return target


def _canonical_seaice_short(var_name: str, path: Path) -> str | None:
    """Map a NetCDF variable name or filename back to our short key."""
    low = str(var_name).lower()
    stem = path.stem.lower()
    for short in SEAICE_SHORT:
        if short in low or stem.startswith(short):
            return short
    return None


def _which_seaice_var(ds, path: Path) -> str | None:
    """Identify which of the four sea-ice fields a member file holds."""
    names = {str(n).lower(): str(n) for n in ds.data_vars}
    for short in SEAICE_SHORT:
        if short in names:
            return names[short]
    for n in ds.data_vars:
        if "nav" in str(n).lower():
            continue
        import numpy as _np
        if _np.squeeze(ds[n].values).ndim == 2:
            return str(n)
    return None


def _reduce_seaice_member(path: Path):
    """Read one 2-D monthly sea-ice file and regrid it onto the master grid.

    Returns (month, short_name, field).

    Each field gets its own neighbour tree rather than sharing one. Ice
    velocity is defined only where there is ice, so its valid mask differs
    from concentration's; reusing one tree across them would interpolate
    velocity from cells that carry none.
    """
    import xarray as xr

    with xr.open_dataset(path, engine="netcdf4", decode_timedelta=False) as ds:
        var = _which_seaice_var(ds, path)
        if var is None:
            raise ORAS5Unavailable(f"No sea-ice variable found in {path.name}.")
        short = _canonical_seaice_short(var, path)
        if short is None:
            raise ORAS5Unavailable(f"Cannot classify {var!r} in {path.name}.")

        lat_name = _find(ds, ("nav_lat", "latitude", "lat"))
        lon_name = _find(ds, ("nav_lon", "longitude", "lon"))
        if lat_name is None or lon_name is None:
            raise ORAS5Unavailable(f"{path.name} lacks nav_lat/nav_lon.")

        lat2d = np.asarray(ds[lat_name].values, dtype=np.float32)
        lon2d = np.asarray(ds[lon_name].values, dtype=np.float32)
        plane = np.squeeze(np.asarray(ds[var].values, dtype=np.float32))
        if plane.ndim != 2:
            raise ORAS5Unavailable(
                f"{path.name}: expected a 2-D field, got {plane.shape}.")
        month = _month_of(ds, path)

    plane = np.where(np.isfinite(plane), plane, np.nan)

    keep_rows = np.any(lat2d <= LAT_CUTOFF, axis=1)
    lat2d, lon2d, plane = lat2d[keep_rows], lon2d[keep_rows], plane[keep_rows]

    south = (lat2d <= LAT_CUTOFF).ravel()
    wet = np.isfinite(plane).ravel() & south
    if not wet.any():
        raise ORAS5Unavailable(f"{path.name}: no valid Southern Ocean cells.")

    rg = _Regridder(lat2d.ravel()[wet], lon2d.ravel()[wet])
    return month, short, rg.apply(plane.ravel()[wet])


def build_seaice_climatology(years: list[int] | None = None,
                             keep_raw: bool = False) -> Path:
    """Download, reduce and cache the month-of-year sea-ice climatology.

    Writes `data/processed/oras5_seaice.npz` holding, per calendar month, the
    ice drift components, concentration and thickness on the master grid.
    """
    years = years or [settings.train_end.year]
    grid = get_grid()
    ny, nx = grid.shape

    acc = {k: np.zeros((12, ny, nx), dtype=np.float64) for k in SEAICE_SHORT}
    cnt = {k: np.zeros((12, ny, nx), dtype=np.int32) for k in SEAICE_SHORT}

    raw_dir = settings.raw_dir / "oras5"
    work_dir = raw_dir / "_unpacked_ice"

    for year in years:
        archive = download_seaice_year(year, raw_dir)
        members = _member_files(archive, work_dir)
        kept = 0
        for member in members:
            try:
                month, short, field = _reduce_seaice_member(member)
            except ORAS5Unavailable as exc:
                log.warning("Skipping %s: %s", member.name, exc)
                member.unlink(missing_ok=True)
                continue
            ok = np.isfinite(field)
            acc[short][month - 1][ok] += field[ok]
            cnt[short][month - 1][ok] += 1
            member.unlink(missing_ok=True)
            kept += 1
        log.info("ORAS5 sea ice reduced %d (%d of %d members)",
                 year, kept, len(members))
        if not keep_raw:
            archive.unlink(missing_ok=True)

    out = {}
    for short in SEAICE_SHORT:
        with np.errstate(invalid="ignore", divide="ignore"):
            out[short] = np.where(
                cnt[short] > 0, acc[short] / np.maximum(cnt[short], 1),
                np.nan).astype(np.float32)

    dest = settings.processed_dir / SEAICE_CACHE_NAME
    np.savez_compressed(dest, years=np.asarray(years, dtype=np.int32), **out)
    log.info("ORAS5 sea-ice climatology cached at %s", dest)
    return dest


class SeaIceFields:
    """Cached ORAS5 sea-ice drift, concentration and thickness."""

    def __init__(self, path: Path | None = None) -> None:
        path = path or (settings.processed_dir / SEAICE_CACHE_NAME)
        if not path.exists():
            raise ORAS5Unavailable(
                f"{path} is missing. Build it with "
                "`python -m scripts.fetch_oras5_seaice`.")
        with np.load(path) as z:
            self.u = z[SEAICE_VARIABLES["sea_ice_zonal_velocity"]]
            self.v = z[SEAICE_VARIABLES["sea_ice_meridional_velocity"]]
            self.conc = z[SEAICE_VARIABLES["sea_ice_concentration"]]
            self.thick = z[SEAICE_VARIABLES["sea_ice_thickness"]]
        self.path = path

    def drift(self, month: int) -> tuple[np.ndarray, np.ndarray]:
        """Ice drift (east, north) in m/s for a calendar month, 1 to 12."""
        i = int(np.clip(month, 1, 12)) - 1
        return self.u[i], self.v[i]

    def thickness(self, month: int) -> np.ndarray:
        return self.thick[int(np.clip(month, 1, 12)) - 1]


_ICE = None
_ICE_TRIED = False


def get_seaice():
    """Process-wide sea-ice field, or None when the cache is absent."""
    global _ICE, _ICE_TRIED
    if _ICE is None and not _ICE_TRIED:
        _ICE_TRIED = True
        try:
            _ICE = SeaIceFields()
            log.info("ORAS5 sea-ice fields loaded from %s", _ICE.path)
        except ORAS5Unavailable as exc:
            log.info("ORAS5 sea ice unavailable (%s). The besetment model "
                     "falls back to concentration change alone.", exc)
    return _ICE


# --------------------------------------------------------------- lookup ---
class OceanCurrents:
    """Cached ORAS5 current field with draft-aware, month-aware lookup."""

    def __init__(self, path: Path | None = None) -> None:
        path = path or (settings.processed_dir / CACHE_NAME)
        if not path.exists():
            raise ORAS5Unavailable(
                f"{path} is missing. Build it with "
                "`python -m scripts.fetch_oras5` or fall back to the analytic "
                "climatology.")
        with np.load(path) as z:
            self.u = z["u"]                  # [12, n_draft, ny, nx]
            self.v = z["v"]
            self.drafts = z["drafts"].astype(float)
        self.grid = get_grid()
        self.path = path

    # -- draft interpolation ------------------------------------------------
    def _draft_weights(self, draft_m: float) -> tuple[int, int, float]:
        d = self.drafts
        if draft_m <= d[0]:
            return 0, 0, 0.0
        if draft_m >= d[-1]:
            return len(d) - 1, len(d) - 1, 0.0
        j = int(np.searchsorted(d, draft_m)) - 1
        j = max(0, min(j, len(d) - 2))
        w = (draft_m - d[j]) / (d[j + 1] - d[j])
        return j, j + 1, float(w)

    def at(self, lat, lon, when: date | None = None,
           draft_m: float = 120.0) -> tuple[np.ndarray, np.ndarray]:
        """Mean current over 0 -> draft_m at the given positions, m/s.

        Cells with no ORAS5 coverage fall back to the analytic climatology so
        a caller always receives a finite vector.
        """
        from polaris.ml.drift.physics import climatological_current

        lat = np.atleast_1d(np.asarray(lat, dtype=float))
        lon = np.atleast_1d(np.asarray(lon, dtype=float))
        month = (when.month if when is not None else 1) - 1

        j0, j1, w = self._draft_weights(float(draft_m))
        rows, cols = self.grid.lonlat_to_rowcol(lon, lat)
        rows = np.clip(np.asarray(rows, dtype=int), 0, self.grid.ny - 1)
        cols = np.clip(np.asarray(cols, dtype=int), 0, self.grid.nx - 1)

        def pick(field):
            a = field[month, j0][rows, cols]
            b = field[month, j1][rows, cols]
            return (1.0 - w) * a + w * b

        u, v = pick(self.u), pick(self.v)
        gap = ~(np.isfinite(u) & np.isfinite(v))
        if gap.any():
            fu, fv = climatological_current(lat[gap], lon[gap])
            u = np.where(gap, np.nan_to_num(u), u)
            v = np.where(gap, np.nan_to_num(v), v)
            u[gap], v[gap] = fu, fv
        return u.astype(float), v.astype(float)


_FIELD: OceanCurrents | None = None
_TRIED = False


def get_currents() -> OceanCurrents | None:
    """Process-wide ORAS5 field, or None when the cache has not been built."""
    global _FIELD, _TRIED
    if _FIELD is None and not _TRIED:
        _TRIED = True
        try:
            _FIELD = OceanCurrents()
            log.info("ORAS5 current field loaded from %s", _FIELD.path)
        except ORAS5Unavailable as exc:
            log.warning("ORAS5 unavailable (%s). Falling back to the analytic "
                        "climatology; drift skill will be lower.", exc)
    return _FIELD


def is_available() -> bool:
    return get_currents() is not None
