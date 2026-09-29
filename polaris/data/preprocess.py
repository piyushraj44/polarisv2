"""Build the analysis-ready gridded store from raw NSIDC and ERA5.

Output: `data/processed/`, holding one memory-mapped packed array per variable
plus a manifest.

Why memory-mapped packed `.npy` and not one big NetCDF or an in-memory cube.
A three-year daily window on the 332x316 master grid is 1095 x 104 912 cells.
As float32 that is 438 MB per variable, so 2.2 GB for the five channels before
any working copy. The development machine had 1.8 GB free. Packed
(uint8 concentration, int16 forcing) and memory-mapped, the same data is
~1.1 GB on disk and costs almost no resident memory, because training reads
64x64 patches and the OS pages in only what is touched.

Quantisation error from the packing is 1/500 in concentration and 0.005 m/s in
wind, both far below the observational uncertainty of the source products.

QC applied here, in order:
  1. intersect NSIDC and ERA5 on their common dates,
  2. mark NSIDC flag holes (pole hole, missing scans) and fill them from the
     nearest valid day, falling back to the day's own valid-cell median,
  3. force land cells to zero concentration,
  4. drop any day whose valid-cell coverage falls below 95%,
  5. compute the day-of-year climatology on the TRAIN SPLIT ONLY.

Point 5 matters. Climatology is one of the two baselines the model is judged
against, and computing it over the whole record would leak test-period
information into that baseline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.db.models import DataSource
from polaris.grid import get_grid
from polaris.logging_conf import get_logger

log = get_logger(__name__)

MANIFEST = "manifest.json"
FORCING_VARS = ("u10", "v10", "t2m", "msl")
CHANNELS = ("sic", *FORCING_VARS)
MIN_COVERAGE = 0.95

SIC_SCALE = 250.0
SIC_MISSING = 255

# dtype, scale, offset. value = raw * scale + offset
PACKING: dict[str, tuple[str, float, float]] = {
    "sic": ("uint8", 1.0 / SIC_SCALE, 0.0),
    "u10": ("int16", 0.01, 0.0),
    "v10": ("int16", 0.01, 0.0),
    "t2m": ("int16", 0.01, 250.0),
    "msl": ("int16", 1.0, 100_000.0),
}


@dataclass
class BuildReport:
    n_days: int
    start: str
    end: str
    sic_source: str
    forcing_source: str
    dropped_days: int
    filled_cells: int
    land_cells: int
    valid_cells: int
    store_mb: float

    def as_dict(self) -> dict:
        return asdict(self)


def _pack(values: np.ndarray, name: str) -> np.ndarray:
    dtype, scale, offset = PACKING[name]
    raw = np.rint((values - offset) / scale)
    info = np.iinfo(dtype)
    hi = info.max - 1 if name == "sic" else info.max   # reserve 255 for missing
    return np.clip(raw, info.min, hi).astype(dtype)


def _unpack(raw: np.ndarray, name: str) -> np.ndarray:
    _, scale, offset = PACKING[name]
    return raw.astype(np.float32) * np.float32(scale) + np.float32(offset)


# ------------------------------------------------------------------ inputs ---
def _nsidc_index(start: date, end: date,
                 raw_dir: Path | None = None) -> dict[date, Path]:
    from polaris.data.sources import nsidc

    raw_dir = raw_dir or (settings.raw_dir / "nsidc")
    if not raw_dir.exists():
        return {}
    out: dict[date, Path] = {}
    for path in raw_dir.glob("*.nc"):
        d = nsidc._date_from_name(path)
        if d is not None and start <= d <= end:
            out[d] = path
    return out


def _era5_index(
    start: date, end: date, raw_dir: Path | None = None
) -> tuple[dict[date, tuple[Path, int]], list[Path]]:
    """Map each available ERA5 date to (file, time index) without loading data."""
    import pandas as pd
    import xarray as xr

    raw_dir = raw_dir or (settings.raw_dir / "era5")
    if not raw_dir.exists():
        return {}, []
    index: dict[date, tuple[Path, int]] = {}
    files = sorted(raw_dir.glob("*.nc"))
    for path in files:
        try:
            with xr.open_dataset(path, engine="netcdf4", decode_timedelta=False) as ds:
                name = "valid_time" if "valid_time" in ds.coords else "time"
                times = pd.to_datetime(ds[name].values)
        except Exception as exc:
            log.warning("Cannot index ERA5 file %s: %s", path.name, exc)
            continue
        for i, t in enumerate(times):
            d = t.date()
            if start <= d <= end:
                index[d] = (path, i)
    return index, files


# ----------------------------------------------------------------- build ---
def build_master(
    start: date | None = None,
    end: date | None = None,
    out_dir: Path | None = None,
    nsidc_dir: Path | None = None,
    era5_dir: Path | None = None,
    climatology_from: Path | None = None,
) -> tuple[Path, BuildReport]:
    """Fuse raw inputs into the processed store. Returns (dir, report).

    `nsidc_dir` / `era5_dir` override the default raw locations. The replay
    store uses them to build from a different period without touching or
    renaming the main cache. `climatology_from` copies an existing store's
    climatology instead of computing one: a window with no training days,
    such as the near-real-time store, has none of its own to compute.
    """
    start = start or settings.train_start
    end = end or settings.test_end
    out_dir = out_dir or settings.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = get_grid()
    lat, lon = grid.lat_lon
    ny, nx = grid.shape

    nsidc_files = _nsidc_index(start, end, nsidc_dir)
    era5_index, era5_files = _era5_index(start, end, era5_dir)

    use_real_sic = bool(nsidc_files)
    use_real_forcing = bool(era5_index)

    if use_real_sic and use_real_forcing:
        dates = sorted(set(nsidc_files) & set(era5_index))
        if not dates:
            raise RuntimeError("NSIDC and ERA5 windows do not overlap.")
    elif use_real_sic:
        dates = sorted(nsidc_files)
    else:
        dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    if not use_real_sic or not use_real_forcing:
        if not settings.allow_synthetic_fallback:
            raise RuntimeError(
                "Real data missing and ALLOW_SYNTHETIC_FALLBACK is false. "
                "Run `python -m scripts.download_data` first."
            )
        log.warning("Falling back to SYNTHETIC data (sic_real=%s, forcing_real=%s)",
                    use_real_sic, use_real_forcing)

    n = len(dates)
    log.info("Building store for %d days (%s..%s)", n, dates[0], dates[-1])

    # ------------------------------------------------------------ pass 1: SIC
    sic_path = out_dir / "sic.npy"
    sic = np.lib.format.open_memmap(sic_path, mode="w+", dtype=np.uint8, shape=(n, ny, nx))
    land_mask = np.zeros((ny, nx), dtype=bool)

    if use_real_sic:
        land_mask, sic_source = _stream_nsidc(dates, nsidc_files, sic)
    else:
        land_mask, sic_source = _stream_synthetic_sic(dates, sic)

    valid = (~land_mask) & (lat <= -39.0)

    # ------------------------------------------------- pass 2: holes and QC
    filled, coverage = _fill_holes_inplace(sic, valid)
    keep = coverage >= MIN_COVERAGE
    dropped = int((~keep).sum())
    if dropped:
        log.warning("Dropping %d day(s) below %.0f%% coverage", dropped, MIN_COVERAGE * 100)
        sic_kept = sic[keep].copy()
        dates = [d for d, k in zip(dates, keep) if k]
        n = len(dates)
        del sic
        sic = np.lib.format.open_memmap(sic_path, mode="w+", dtype=np.uint8,
                                        shape=(n, ny, nx))
        sic[:] = sic_kept
        del sic_kept

    # Land is always open-water-zero for modelling purposes.
    for t in range(n):
        frame = sic[t]
        frame[land_mask] = 0
        sic[t] = frame
    sic.flush()

    # -------------------------------------------------------- pass 3: forcing
    if use_real_forcing:
        forcing_source = _stream_era5(dates, era5_index, out_dir)
    else:
        forcing_source = _stream_synthetic_forcing(dates, land_mask, out_dir)

    # ---------------------------------------------------- pass 4: climatology
    if climatology_from is not None:
        clim = np.load(climatology_from)
    else:
        clim = _climatology(dates, sic, settings.train_end)
    np.save(out_dir / "sic_climatology.npy", clim)

    np.savez_compressed(
        out_dir / "static.npz",
        land_mask=land_mask, valid_mask=valid,
        lat=lat.astype(np.float32), lon=lon.astype(np.float32),
    )

    store_mb = sum(p.stat().st_size for p in out_dir.glob("*.np*")) / 1e6
    report = BuildReport(
        n_days=n, start=dates[0].isoformat(), end=dates[-1].isoformat(),
        sic_source=sic_source.value, forcing_source=forcing_source.value,
        dropped_days=dropped, filled_cells=filled,
        land_cells=int(land_mask.sum()), valid_cells=int(valid.sum()),
        store_mb=round(store_mb, 1),
    )

    (out_dir / MANIFEST).write_text(json.dumps({
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "grid": {"crs": "EPSG:3412", "ny": ny, "nx": nx,
                 "cell_size_m": grid.cell_size_m},
        "dates": [d.isoformat() for d in dates],
        "packing": {k: {"dtype": v[0], "scale": v[1], "offset": v[2]}
                    for k, v in PACKING.items()},
        "splits": {
            "train": [settings.train_start.isoformat(), settings.train_end.isoformat()],
            "val": [settings.val_start.isoformat(), settings.val_end.isoformat()],
            "test": [settings.test_start.isoformat(), settings.test_end.isoformat()],
        },
        "report": report.as_dict(),
        "note": ("Climatology is computed on the training split only, so the "
                 "baseline carries no test-period information."),
    }, indent=2), encoding="utf-8")

    log.info("Store ready in %s (%.0f MB): %s", out_dir, store_mb, report.as_dict())
    return out_dir, report


# ------------------------------------------------------------------ passes ---
def _stream_nsidc(dates, files, sic_out) -> tuple[np.ndarray, DataSource]:
    """Read granules one at a time straight into the packed memmap."""
    import xarray as xr
    from polaris.data.sources import nsidc

    grid = get_grid()
    land_mask = np.zeros(grid.shape, dtype=bool)
    for t, d in enumerate(dates):
        path = files[d]
        try:
            with xr.open_dataset(path, decode_timedelta=False) as ds:
                arr = np.squeeze(np.asarray(
                    ds[nsidc._pick_sic_variable(ds)].values, dtype=np.float32))
        except Exception as exc:
            log.warning("Unreadable granule %s: %s", path.name, exc)
            sic_out[t] = SIC_MISSING
            continue
        if np.nanmax(arr) > 1.5:
            arr = arr / SIC_SCALE
        land_mask |= (np.isclose(arr, nsidc.LAND, atol=1e-3)
                      | np.isclose(arr, nsidc.COAST, atol=1e-3))
        bad = ~np.isfinite(arr) | (arr < 0.0) | (arr > 1.0)
        packed = _pack(np.where(bad, 0.0, arr), "sic")
        packed[bad] = SIC_MISSING
        sic_out[t] = packed
        if t % 200 == 0:
            log.info("  NSIDC %d/%d", t, len(dates))
    sic_out.flush()
    log.info("NSIDC streamed: %d days, %d land cells", len(dates), int(land_mask.sum()))
    return land_mask, DataSource.OBSERVED


def _stream_synthetic_sic(dates, sic_out) -> tuple[np.ndarray, DataSource]:
    from polaris.data.sources.synthetic import SyntheticOcean

    gen = SyntheticOcean(seed=20260101)
    chunk = 120
    for i in range(0, len(dates), chunk):
        block = dates[i:i + chunk]
        series = gen.series(block[0], block[-1])
        for j, frame in enumerate(series["sic"]):
            sic_out[i + j] = _pack(frame, "sic")
    sic_out.flush()
    return gen.land, DataSource.SYNTHETIC


def _stream_era5(dates, index, out_dir) -> DataSource:
    """Regrid ERA5 into packed memmaps, one source file at a time."""
    import xarray as xr
    from polaris.data.sources.era5 import VARIABLES, _BilinearWeights, _canonical_name

    grid = get_grid()
    ny, nx = grid.shape
    n = len(dates)
    slots = {d: t for t, d in enumerate(dates)}

    memmaps = {
        v: np.lib.format.open_memmap(out_dir / f"{v}.npy", mode="w+",
                                     dtype=PACKING[v][0], shape=(n, ny, nx))
        for v in FORCING_VARS
    }

    by_file: dict[Path, list[tuple[int, date]]] = {}
    for d, (path, i) in index.items():
        if d in slots:
            by_file.setdefault(path, []).append((i, d))

    weights: _BilinearWeights | None = None
    for path, entries in sorted(by_file.items()):
        entries.sort()
        with xr.open_dataset(path, engine="netcdf4", decode_timedelta=False) as ds:
            lat_name = "latitude" if "latitude" in ds.coords else "lat"
            lon_name = "longitude" if "longitude" in ds.coords else "lon"
            if weights is None:
                weights = _BilinearWeights(
                    np.asarray(ds[lat_name].values, dtype=float),
                    np.asarray(ds[lon_name].values, dtype=float))
            for short in VARIABLES.values():
                var = _canonical_name(ds, short)
                if var is None:
                    raise RuntimeError(f"ERA5 variable {short} missing from {path.name}")
                da = ds[var]
                for src_i, d in entries:
                    plane = np.squeeze(np.asarray(da.isel({da.dims[0]: src_i}).values,
                                                  dtype=np.float32))
                    memmaps[short][slots[d]] = _pack(weights.apply(plane), short)
        log.info("  ERA5 %s regridded (%d days)", path.name, len(entries))

    for m in memmaps.values():
        m.flush()
    return DataSource.OBSERVED


def _stream_synthetic_forcing(dates, land_mask, out_dir) -> DataSource:
    from polaris.data.sources.synthetic import SyntheticOcean

    grid = get_grid()
    ny, nx = grid.shape
    n = len(dates)
    memmaps = {
        v: np.lib.format.open_memmap(out_dir / f"{v}.npy", mode="w+",
                                     dtype=PACKING[v][0], shape=(n, ny, nx))
        for v in FORCING_VARS
    }
    gen = SyntheticOcean(seed=20260102)
    gen.land = land_mask
    chunk = 120
    for i in range(0, n, chunk):
        block = dates[i:i + chunk]
        series = gen.series(block[0], block[-1])
        for v in FORCING_VARS:
            for j, frame in enumerate(series[v]):
                memmaps[v][i + j] = _pack(frame, v)
    for m in memmaps.values():
        m.flush()
    return DataSource.SYNTHETIC


def _fill_holes_inplace(sic, valid) -> tuple[int, np.ndarray]:
    """Replace SIC_MISSING cells and report per-day valid coverage."""
    n = sic.shape[0]
    coverage = np.ones(n, dtype=float)
    filled = 0
    n_valid = max(int(valid.sum()), 1)

    for t in range(n):
        frame = sic[t]
        holes = (frame == SIC_MISSING) & valid
        n_holes = int(holes.sum())
        coverage[t] = 1.0 - n_holes / n_valid
        if n_holes == 0:
            continue
        filled += n_holes
        for offset in range(1, 6):
            for neighbour in (t - offset, t + offset):
                if not (0 <= neighbour < n):
                    continue
                donor = sic[neighbour]
                usable = holes & (donor != SIC_MISSING)
                if usable.any():
                    frame[usable] = donor[usable]
                    holes &= ~usable
            if not holes.any():
                break
        if holes.any():
            good = frame[valid & (frame != SIC_MISSING)]
            frame[holes] = np.uint8(np.median(good)) if good.size else 0
        frame[frame == SIC_MISSING] = 0
        sic[t] = frame

    if filled:
        log.info("Filled %d missing sea-ice cells", filled)
    return filled, coverage


def _climatology(dates, sic, upto: date) -> np.ndarray:
    """Day-of-year mean SIC over the training split. Returns packed uint8."""
    ny, nx = sic.shape[1:]
    total = np.zeros((366, ny, nx), dtype=np.float32)
    count = np.zeros(366, dtype=np.int64)

    for i, d in enumerate(dates):
        if d > upto:
            continue
        doy = d.timetuple().tm_yday - 1
        total[doy] += _unpack(sic[i], "sic")
        count[doy] += 1

    populated = count > 0
    if not populated.any():
        raise RuntimeError("Climatology has no training samples; check TRAIN_END.")
    total[populated] /= count[populated, None, None]

    have = np.flatnonzero(populated)
    for doy in np.flatnonzero(~populated):
        dist = np.minimum(np.abs(have - doy), 366 - np.abs(have - doy))
        total[doy] = total[have[int(np.argmin(dist))]]

    log.info("Climatology built from %d training days", int(count.sum()))
    return _pack(total, "sic")


# ------------------------------------------------------------------ access ---
class MasterStore:
    """Read handle on the processed store. Memory-mapped, decoded on access."""

    def __init__(self, path: Path | None = None) -> None:
        self.dir = path or settings.processed_dir
        manifest_path = self.dir / MANIFEST
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} not found. Run `python -m scripts.build_dataset` first."
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.dates: list[date] = [
            date.fromisoformat(s) for s in self.manifest["dates"]
        ]
        self._index = {d: i for i, d in enumerate(self.dates)}

        self._raw = {c: np.load(self.dir / f"{c}.npy", mmap_mode="r") for c in CHANNELS}
        self._clim = np.load(self.dir / "sic_climatology.npy", mmap_mode="r")
        static = np.load(self.dir / "static.npz")
        self.land_mask = static["land_mask"]
        self.valid_mask = static["valid_mask"]
        self.lat = static["lat"]
        self.lon = static["lon"]

        report = self.manifest.get("report", {})
        self.sic_source = DataSource(report.get("sic_source", "synthetic"))
        self.forcing_source = DataSource(report.get("forcing_source", "synthetic"))

    def __len__(self) -> int:
        return len(self.dates)

    # ---- accessors: every one returns decoded float32, never the raw ints ---
    def sic(self, index: int | slice) -> np.ndarray:
        return _unpack(self._raw["sic"][index], "sic")

    def forcing(self, name: str, index: int | slice) -> np.ndarray:
        return _unpack(self._raw[name][index], name)

    def channels_at(self, index: int) -> np.ndarray:
        """Stacked model input channels for one day: (5, ny, nx)."""
        return np.stack([self.sic(index)] +
                        [self.forcing(v, index) for v in FORCING_VARS]).astype(np.float32)

    def point(self, name: str, index: int, row: int, col: int) -> float:
        """One decoded cell. Touches a single element of the memmap."""
        return float(_unpack(self._raw[name][index, row, col], name))

    def window(
        self, name: str, index: int, row: int, col: int, halo: int = 2
    ) -> tuple[np.ndarray, int, int]:
        """Small decoded neighbourhood around a cell.

        Returns (patch, row_in_patch, col_in_patch). Iceberg rollouts need one
        cell and its immediate neighbours per step; decoding the whole
        332x316 frame for that is roughly 10 000 times more work than needed,
        and a 7-day rollout over hundreds of windows does it thousands of
        times.
        """
        ny, nx = self.valid_mask.shape
        r0, r1 = max(row - halo, 0), min(row + halo + 1, ny)
        c0, c1 = max(col - halo, 0), min(col + halo + 1, nx)
        patch = _unpack(self._raw[name][index, r0:r1, c0:c1], name)
        return patch, row - r0, col - c0

    def patch(self, t0: int, t1: int, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """Space-time crop across all channels: (T, C, h, w). The hot path."""
        return np.stack([
            _unpack(self._raw[c][t0:t1, r0:r1, c0:c1], c) for c in CHANNELS
        ], axis=1).astype(np.float32)

    def climatology_for(self, when: date) -> np.ndarray:
        return _unpack(self._clim[min(when.timetuple().tm_yday, 366) - 1], "sic")

    def climatology_cube(self, day_of_years: list[int]) -> np.ndarray:
        """Decoded climatology for a list of 1-based days of year.

        Always use this rather than touching `_clim` directly: that array is
        packed uint8 on a 1/250 scale, and feeding it to a baseline unmodified
        silently produces concentrations of 250 instead of 1.0.
        """
        return np.stack([
            _unpack(self._clim[min(int(d), 366) - 1], "sic") for d in day_of_years
        ]).astype(np.float32)

    def index_of(self, when: date) -> int | None:
        return self._index.get(when)

    def nearest_index(self, when: date) -> int:
        exact = self._index.get(when)
        if exact is not None:
            return exact
        return int(np.argmin([abs((d - when).days) for d in self.dates]))

    def split_indices(self) -> dict[str, list[int]]:
        """Chronological train/val/test indices. Never randomised."""
        out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        for i, d in enumerate(self.dates):
            if settings.train_start <= d <= settings.train_end:
                out["train"].append(i)
            elif settings.val_start <= d <= settings.val_end:
                out["val"].append(i)
            elif settings.test_start <= d <= settings.test_end:
                out["test"].append(i)
        return out

    def date_range(self) -> tuple[date, date]:
        return self.dates[0], self.dates[-1]

    def extent_km2(self, index: int, threshold: float = 0.15) -> float:
        cell_km2 = (get_grid().cell_size_m / 1000.0) ** 2
        return float(((self.sic(index) > threshold) & self.valid_mask).sum()) * cell_km2


def days_between(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]
