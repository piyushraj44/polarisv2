"""NSIDC passive-microwave sea-ice concentration via NASA Earthdata.

Product: NSIDC-0051 v2, "Sea Ice Concentrations from Nimbus-7 SMMR and DMSP
SSM/I-SSMIS Passive Microwave Data", daily, Southern Hemisphere, 25 km. This
product is distributed on exactly the POLARIS master grid, so no regridding is
performed and no interpolation error is introduced.

Falls back to the NOAA/NSIDC Climate Data Record (G02202) if 0051 is not
available for the requested window.

Auth: an Earthdata Login is required. Set EARTHDATA_USERNAME and
EARTHDATA_PASSWORD in `.env`; see `.env.example`.
"""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.grid import get_grid
from polaris.logging_conf import get_logger

log = get_logger(__name__)

SHORT_NAMES = ["NSIDC-0051", "G02202_V4"]

# Flag values, expressed on the same 0-1 scale as the data. NSIDC-0051 v2
# ships `valid_range = [0, 250]` already divided by 250, so the flags land
# just above 1.0:  251 -> 1.004, 253 -> 1.012, 254 -> 1.016.
POLE_HOLE = 251 / 250.0
UNUSED = 252 / 250.0
COAST = 253 / 250.0
LAND = 254 / 250.0
MISSING = 255 / 250.0
_FLAG_ATOL = 1e-3

_DATE_RE = re.compile(r"(\d{8})")
_DAILY_RE = re.compile(r"_(\d{8})_")


class NSIDCUnavailable(RuntimeError):
    """Raised when NSIDC data cannot be fetched for the requested window."""


def _login() -> None:
    import earthaccess

    if not (settings.earthdata_username and settings.earthdata_password):
        raise NSIDCUnavailable(
            "EARTHDATA_USERNAME / EARTHDATA_PASSWORD are not configured."
        )
    os.environ["EARTHDATA_USERNAME"] = settings.earthdata_username
    os.environ["EARTHDATA_PASSWORD"] = settings.earthdata_password
    auth = earthaccess.login(strategy="environment", persist=False)
    if not getattr(auth, "authenticated", False):
        raise NSIDCUnavailable("Earthdata login was rejected. Check the credentials.")
    log.info("Earthdata login OK (user=%s)", settings.earthdata_username)


def download(start: date, end: date, out_dir: Path | None = None,
             short_names: list[str] | None = None) -> list[Path]:
    """Download every Southern-Hemisphere daily granule in [start, end].

    `short_names` are the CMR collections tried in order; the default is the
    archive product and its fallback, the near-real-time path passes
    NSIDC-0081.

    Returns the list of local file paths, sorted by date. Raises
    `NSIDCUnavailable` if nothing could be retrieved.
    """
    import earthaccess

    out_dir = out_dir or (settings.raw_dir / "nsidc")
    out_dir.mkdir(parents=True, exist_ok=True)

    _login()
    granules = []
    names = short_names or SHORT_NAMES
    for short_name in names:
        try:
            found = earthaccess.search_data(
                short_name=short_name,
                temporal=(start.isoformat(), end.isoformat()),
                bounding_box=(-180.0, -90.0, 180.0, -39.0),
            )
        except Exception as exc:  # network / CMR outage
            log.warning("CMR search failed for %s: %s", short_name, exc)
            continue
        # Keep only Southern-Hemisphere 25 km daily files.
        found = [g for g in found if _is_south_daily(g)]
        if found:
            log.info("%s: %d Southern-Hemisphere granules found", short_name, len(found))
            granules = found
            break

    if not granules:
        raise NSIDCUnavailable(
            f"No NSIDC granules found for {start}..{end} in {names}."
        )

    paths = earthaccess.download(granules, str(out_dir))
    files = sorted({Path(p) for p in paths if Path(p).exists()},
                   key=lambda p: _date_from_name(p) or date.min)
    log.info("Downloaded %d NSIDC files into %s", len(files), out_dir)
    return files


def _is_south_daily(granule) -> bool:
    """Southern Hemisphere, and daily rather than monthly.

    The NSIDC-0051 collection interleaves monthly aggregates
    (`..._S25km_202307_v2.0.nc`) with the dailies
    (`..._S25km_20230701_v2.0.nc`). Both match a naive hemisphere filter, so
    the discriminator is an 8-digit date token in the file name.
    """
    try:
        names = [ln.split("/")[-1] for ln in granule.data_links()]
    except Exception:
        return False
    joined = " ".join(names).lower()
    if "_n25km_" in joined or "_ps_n" in joined or "_nh_" in joined:
        return False
    is_south = "_s25km_" in joined or "_ps_s" in joined or "_sh_" in joined
    is_daily = any(_DAILY_RE.search(n) for n in names)
    return is_south and is_daily


def _date_from_name(path: Path) -> date | None:
    m = _DATE_RE.search(path.name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d").date()
    except ValueError:
        return None


def _pick_sic_variable(ds) -> str:
    """Locate the concentration variable across product/version differences."""
    candidates = [
        v for v in ds.data_vars
        if "ICECON" in v.upper() or "seaice_conc" in v.lower() or "ICEAREA" in v.upper()
    ]
    # Prefer the merged CDR field over the per-sensor ones.
    for preferred in ("cdr_seaice_conc", "nsidc_nt_seaice_conc"):
        if preferred in candidates:
            return preferred
    if not candidates:
        raise NSIDCUnavailable(
            f"No sea-ice concentration variable in {list(ds.data_vars)}"
        )
    return sorted(candidates)[-1]


def read_files(files: list[Path]) -> tuple[list[date], np.ndarray, np.ndarray]:
    """Read granules into (dates, sic[T,ny,nx] in 0-1, land_mask[ny,nx]).

    Flag values are stripped: land becomes the land mask, the pole hole and
    missing cells become NaN so downstream code can decide how to fill them.
    """
    import xarray as xr

    grid = get_grid()
    dates: list[date] = []
    frames: list[np.ndarray] = []
    land_mask = np.zeros(grid.shape, dtype=bool)

    for path in sorted(files, key=lambda p: _date_from_name(p) or date.min):
        d = _date_from_name(path)
        if d is None:
            continue
        try:
            with xr.open_dataset(path, decode_timedelta=False) as ds:
                var = _pick_sic_variable(ds)
                arr = np.asarray(ds[var].values, dtype=np.float32)
        except Exception as exc:
            log.warning("Skipping unreadable granule %s: %s", path.name, exc)
            continue

        arr = np.squeeze(arr)
        if arr.shape != grid.shape:
            log.warning("Skipping %s: shape %s != master grid %s",
                        path.name, arr.shape, grid.shape)
            continue

        # Products ship either 0-1 floats or 0-250 byte counts.
        if np.nanmax(arr) > 1.5:
            arr = arr / 250.0

        # Coast cells are as unnavigable as land for our purposes, so both go
        # into the land mask. Pole hole / unused / missing become NaN and are
        # filled downstream by the preprocessor.
        land_mask |= (np.isclose(arr, LAND, atol=_FLAG_ATOL)
                      | np.isclose(arr, COAST, atol=_FLAG_ATOL))
        bad = (arr > 1.0) | (arr < 0.0) | ~np.isfinite(arr)
        arr = np.where(bad, np.nan, arr)

        dates.append(d)
        frames.append(arr.astype(np.float32))

    if not frames:
        raise NSIDCUnavailable("No readable NSIDC granules.")
    log.info("Read %d NSIDC daily fields (%s..%s)", len(frames), dates[0], dates[-1])
    return dates, np.stack(frames), land_mask
