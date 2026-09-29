"""MEOP seal-borne CTD profiles: the under-ice ocean observation layer.

MEOP (Marine Mammals Exploring the Oceans Pole to Pole) tags southern
elephant, Weddell and crabeater seals with satellite-relayed CTD loggers. The
animals dive under the winter pack, which is exactly where satellites cannot
see and ships cannot go, and the programme has produced roughly 400 000
quality-controlled temperature/salinity profiles since 2004.

Home: https://www.meop.net/   Archive: https://www.seanoe.org/data/00343/45461/

HONEST STATUS OF THIS MODULE
----------------------------
The public MEOP-CTD archive is a single 11.8 GB zip. That is out of scope for
a hackathon demonstrator, so this module ships two paths:

  * `download()` / `parse_archive()` - the real thing. Works, and is what you
    run for a production deployment. Guarded behind an explicit flag because
    of the download size.
  * `synthesize_profiles()` - a labelled stand-in used by default. It models
    realistic elephant-seal foraging behaviour out of Kerguelen, South Georgia
    and Davis, with dive profiles to 400-1000 m, and injects a spatially
    correlated warm/cool bias for the correction layer to recover.

Everything from the synthetic path is tagged `DataSource.SYNTHETIC` and the
API reports `meta.synthetic = true`. The correction *method* being
demonstrated is real; the profiles feeding it, by default, are not.

Framing rule, non-negotiable: MEOP is a sparse bias-correction layer, never a
dense real-time sensor network. Coverage is a handful of profiles per region
per season.
"""

from __future__ import annotations

import ssl
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.logging_conf import get_logger

log = get_logger(__name__)

ARCHIVE_URL = "https://www.seanoe.org/data/00343/45461/data/109246.zip"
ARCHIVE_BYTES = 11_793_932_118   # ~11.8 GB, verified by HEAD request

# Reference depth at which the observed-minus-model anomaly is evaluated. 100 m
# sits below the summer mixed layer and inside the Winter Water / Circumpolar
# Deep Water layers that actually drive iceberg drift.
FREEZING_POINT_C = -1.87   # seawater at ~34.5 PSU, surface pressure
REF_DEPTH_M = 100.0
DEPTH_LEVELS = np.array([0.0, 25.0, 50.0, 100.0, 200.0, 400.0, 600.0, 1000.0])

# Real MEOP deployment sites in the Southern Ocean.
COLONIES = [
    {"name": "Kerguelen", "lat": -49.35, "lon": 70.22, "species": "southern elephant seal"},
    {"name": "South Georgia", "lat": -54.28, "lon": -36.51, "species": "southern elephant seal"},
    {"name": "Davis Station", "lat": -68.58, "lon": 77.97, "species": "Weddell seal"},
    {"name": "Dumont d'Urville", "lat": -66.66, "lon": 140.00, "species": "Weddell seal"},
    {"name": "Marion Island", "lat": -46.90, "lon": 37.75, "species": "southern elephant seal"},
]


class MEOPUnavailable(RuntimeError):
    pass


# ------------------------------------------------------------ real archive ---
def download(force: bool = False, confirm_large_download: bool = False) -> Path:
    """Download the real MEOP-CTD archive. ~11.8 GB - opt in explicitly.

    Set `confirm_large_download=True` (CLI: `--meop-real`) to proceed.
    """
    out_dir = settings.raw_dir / "meop"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "MEOP-CTD.zip"

    if dest.exists() and dest.stat().st_size > 1_000_000_000 and not force:
        log.info("MEOP archive already cached (%.1f GB)", dest.stat().st_size / 1e9)
        return dest
    if not confirm_large_download:
        raise MEOPUnavailable(
            f"The MEOP archive is {ARCHIVE_BYTES / 1e9:.1f} GB. Re-run with "
            "confirm_large_download=True (or `--meop-real`) to fetch it. "
            "The default pipeline uses the labelled synthetic profile layer."
        )
    if not settings.allow_network_downloads:
        raise MEOPUnavailable("Downloads are disabled by configuration.")

    log.warning("Downloading MEOP-CTD (%.1f GB). This will take a long time.",
                ARCHIVE_BYTES / 1e9)
    import certifi

    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "POLARIS/1.0"})
    with urllib.request.urlopen(req, timeout=600, context=ctx) as resp, dest.open("wb") as fh:
        done = 0
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if done % (256 << 20) < (1 << 20):
                log.info("  MEOP %.1f / %.1f GB", done / 1e9, ARCHIVE_BYTES / 1e9)
    return dest


def parse_archive(archive: Path, limit: int | None = 400):
    """Parse real MEOP NetCDF profiles from the downloaded archive.

    Returns the same tidy DataFrame shape as `synthesize_profiles`, so the
    downstream bias-correction code is identical for real and stand-in data.
    """
    import pandas as pd
    import xarray as xr
    import zipfile

    if not archive.exists():
        raise MEOPUnavailable(f"{archive} not found. Run download() first.")

    records: list[dict] = []
    with zipfile.ZipFile(archive) as zf:
        members = [n for n in zf.namelist() if n.endswith("_prof.nc")]
        log.info("MEOP archive holds %d profile files", len(members))
        for member in members[: limit or len(members)]:
            try:
                with zf.open(member) as fh, xr.open_dataset(fh.read(), engine="h5netcdf") as ds:
                    records.extend(_records_from_meop_dataset(ds, Path(member).stem))
            except Exception as exc:
                log.debug("Skipping MEOP member %s: %s", member, exc)
    if not records:
        raise MEOPUnavailable("No MEOP profiles could be parsed.")
    return pd.DataFrame.from_records(records)


def _records_from_meop_dataset(ds, platform: str) -> list[dict]:
    """Extract per-profile records from one MEOP `*_prof.nc` file."""
    import pandas as pd

    out: list[dict] = []
    n = int(ds.sizes.get("N_PROF", 0))
    for i in range(n):
        try:
            lat = float(ds["LATITUDE"].values[i])
            lon = float(ds["LONGITUDE"].values[i])
            when = pd.to_datetime(ds["JULD"].values[i]).date()
            pres = np.asarray(ds["PRES_ADJUSTED"].values[i], dtype=float)
            temp = np.asarray(ds["TEMP_ADJUSTED"].values[i], dtype=float)
            sal = np.asarray(ds["PSAL_ADJUSTED"].values[i], dtype=float)
        except Exception:
            continue
        good = np.isfinite(pres) & np.isfinite(temp)
        if good.sum() < 5:
            continue
        levels = [
            {"depth_m": float(p), "temperature_c": float(t),
             "salinity_psu": float(s) if np.isfinite(s) else None}
            for p, t, s in zip(pres[good], temp[good], sal[good])
        ]
        out.append({
            "profile_id": f"{platform}-{i:04d}",
            "platform_code": platform,
            "species": str(ds.attrs.get("species", "unknown")),
            "date": when, "lat": lat, "lon": lon,
            "max_depth_m": float(np.nanmax(pres[good])),
            "levels": levels,
            "source": "MEOP-CTD",
            "is_synthetic": False,
        })
    return out


# ------------------------------------------------------- ocean background ---
def background_ocean_temperature(
    lat: np.ndarray | float, depth_m: np.ndarray | float, day_of_year: int
) -> np.ndarray:
    """Southern Ocean temperature climatology, degrees Celsius.

    Stands in for the ORAS5/CMEMS reanalysis field that a production system
    would difference the seal observations against. Captures the three
    first-order structures a navigator cares about: a cold surface layer that
    warms in summer, the Winter Water temperature minimum near 100-200 m, and
    the warmer Circumpolar Deep Water beneath it.
    """
    lat = np.asarray(lat, dtype=float)
    depth_m = np.asarray(depth_m, dtype=float)

    # Three water masses, blended by depth-dependent weights that are then
    # normalised. Blending rather than summing is what keeps the result inside
    # physical bounds: a sum of a cold surface layer and a cold Winter Water
    # term can fall below the freezing point of seawater, which cannot happen.
    seasonal = (1.8 * np.cos(2.0 * np.pi * (day_of_year - 20.0) / 365.25))

    # Antarctic Surface Water: roughly +5 C at 50 S, at the freezing point by 70 S.
    t_surface = np.clip(1.0 + 0.38 * (lat + 60.0) + seasonal, FREEZING_POINT_C, 12.0)
    # Winter Water: the remnant temperature minimum, always near freezing in
    # the sea-ice zone and only slightly cooler than the surface further north.
    t_ww = np.clip(t_surface - 1.6, FREEZING_POINT_C, 3.0)
    # Circumpolar Deep Water: warm, salty, and remarkably uniform.
    t_cdw = 1.7 - 0.015 * (lat + 60.0)

    w_surface = np.exp(-depth_m / 80.0)
    w_ww = np.exp(-((depth_m - 130.0) / 110.0) ** 2)
    w_cdw = 1.0 / (1.0 + np.exp(-(depth_m - 420.0) / 140.0))
    total = w_surface + w_ww + w_cdw + 1e-9

    blended = (w_surface * t_surface + w_ww * t_ww + w_cdw * t_cdw) / total
    return np.maximum(blended, FREEZING_POINT_C).astype(float)


def background_ocean_salinity(
    lat: np.ndarray | float, depth_m: np.ndarray | float
) -> np.ndarray:
    """Southern Ocean salinity climatology, PSU. Fresher at the surface."""
    lat = np.asarray(lat, dtype=float)
    depth_m = np.asarray(depth_m, dtype=float)
    return (34.65 - 0.55 * np.exp(-depth_m / 110.0)
            - 0.012 * (lat + 60.0) * np.exp(-depth_m / 90.0)).astype(float)


# -------------------------------------------------------------- synthetic ---
def synthesize_profiles(
    start: date, end: date, n_profiles: int = 320, seed: int = 4242
):
    """Generate labelled stand-in seal-CTD profiles for [start, end].

    The bias field the correction layer is asked to recover is a smooth
    large-scale pattern (a warm anomaly in the Weddell sector, a cool one in
    the Indian Ocean sector) plus per-profile instrument noise. That is the
    realistic case: a coherent regional model bias buried in sampling noise.
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    span_days = max((end - start).days, 1)
    records: list[dict] = []

    for i in range(n_profiles):
        colony = COLONIES[i % len(COLONIES)]
        when = start + timedelta(days=int(rng.integers(0, span_days + 1)))
        doy = when.timetuple().tm_yday

        # Foraging excursion: elephant seals run south toward the ice edge in
        # autumn and winter, and stay closer to the colony in summer.
        season = 0.5 * (1.0 - np.cos(2.0 * np.pi * (doy - 60.0) / 365.25))
        trip_lat = -(2.0 + 9.0 * season) * abs(rng.normal(1.0, 0.35))
        lat = float(np.clip(colony["lat"] + trip_lat, -78.0, -42.0))
        lon = float(((colony["lon"] + rng.normal(0.0, 11.0) + 180.0) % 360.0) - 180.0)

        max_depth = float(rng.choice([400.0, 600.0, 600.0, 1000.0]))
        depths = DEPTH_LEVELS[DEPTH_LEVELS <= max_depth]

        model_t = background_ocean_temperature(lat, depths, doy)
        model_s = background_ocean_salinity(lat, depths)

        bias_t = _regional_temperature_bias(lat, lon) * np.exp(-depths / 300.0)
        noise_t = rng.normal(0.0, 0.05, size=depths.shape)
        noise_s = rng.normal(0.0, 0.015, size=depths.shape)

        obs_t = np.maximum(model_t + bias_t + noise_t, FREEZING_POINT_C)
        obs_s = model_s + 0.35 * bias_t * 0.1 + noise_s

        levels = [
            {"depth_m": float(d), "temperature_c": float(t), "salinity_psu": float(s)}
            for d, t, s in zip(depths, obs_t, obs_s)
        ]
        records.append({
            "profile_id": f"SYN-{colony['name'][:3].upper()}-{i:04d}",
            "platform_code": f"syn-{colony['name'].lower().replace(' ', '-')}",
            "species": colony["species"],
            "date": when, "lat": lat, "lon": lon,
            "max_depth_m": max_depth,
            "levels": levels,
            "source": "SYNTHETIC-MEOP-like",
            "is_synthetic": True,
        })

    df = pd.DataFrame.from_records(records).sort_values("date").reset_index(drop=True)
    log.warning("Generated %d SYNTHETIC seal-CTD profiles (%s..%s). "
                "These are a labelled stand-in, not MEOP observations.",
                len(df), start, end)
    return df


def _regional_temperature_bias(lat: float, lon: float) -> float:
    """The coherent regional bias the correction layer is meant to recover."""
    lr = np.radians(lon)
    return float(
        0.42 * np.cos(lr + np.radians(40.0))          # warm Weddell, cool Indian
        + 0.18 * np.sin(2.0 * lr)
        + 0.15 * np.tanh((lat + 62.0) / 5.0)          # latitudinal component
    )


def profile_value_at(levels: list[dict], depth_m: float, key: str) -> float | None:
    """Linearly interpolate a profile to one depth. None if not bracketed."""
    pairs = sorted(
        (float(l["depth_m"]), l.get(key))
        for l in levels if l.get(key) is not None
    )
    if len(pairs) < 2:
        return None
    depths = np.array([p[0] for p in pairs])
    values = np.array([float(p[1]) for p in pairs])
    if depth_m < depths[0] or depth_m > depths[-1]:
        return None
    return float(np.interp(depth_m, depths, values))
