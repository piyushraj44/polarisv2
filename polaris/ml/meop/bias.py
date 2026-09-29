"""MEOP bias-correction layer: sparse in-situ observations into a grid field.

The method, which is real regardless of whether the profiles feeding it are
real or the labelled stand-in:

  1. co-locate each seal CTD profile with the background ocean field in space
     and time,
  2. difference observed against modelled temperature at a reference depth,
  3. interpolate that anomaly onto the master grid by inverse distance
     weighting inside a fixed decorrelation radius,
  4. leave every cell outside the radius at exactly zero correction, and
     publish a coverage mask so the client can grey out the unconstrained area.

Step 4 is the important one. Extrapolating a handful of seal dives across a
whole ocean basin would look impressive and be wrong. Beyond the decorrelation
radius the honest correction is zero, and the coverage mask says exactly where
that is.

FRAMING RULE, non-negotiable: this is a sparse bias-correction layer, never a
real-time sensor network. The API reports the profile count, the date range
and the covered area fraction next to every field it serves.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.data.sources import meop
from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger

log = get_logger(__name__)

# Spatial scale over which a single profile is taken to constrain the field.
# 300 km is the order of the Southern Ocean mesoscale eddy field; beyond that a
# point observation carries little information about the local water mass.
DECORRELATION_RADIUS_KM = 300.0
IDW_POWER = 2.0
FIELD_FILE = "meop_bias_field.npz"
SUMMARY_FILE = "meop_bias_summary.json"


def compute_anomalies(profiles, ref_depth_m: float = meop.REF_DEPTH_M):
    """Add observed/model/anomaly columns at the reference depth.

    Returns the DataFrame with `obs_temperature_c`, `model_temperature_c` and
    `temperature_anomaly_c` (plus the salinity equivalents) filled in. Rows
    whose profile does not reach the reference depth are dropped.
    """
    obs_t, mod_t, obs_s, mod_s = [], [], [], []

    for row in profiles.itertuples():
        levels = row.levels
        t = meop.profile_value_at(levels, ref_depth_m, "temperature_c")
        s = meop.profile_value_at(levels, ref_depth_m, "salinity_psu")
        doy = row.date.timetuple().tm_yday
        obs_t.append(t)
        obs_s.append(s)
        mod_t.append(float(meop.background_ocean_temperature(row.lat, ref_depth_m, doy)))
        mod_s.append(float(meop.background_ocean_salinity(row.lat, ref_depth_m)))

    out = profiles.copy()
    out["ref_depth_m"] = ref_depth_m
    out["obs_temperature_c"] = obs_t
    out["model_temperature_c"] = mod_t
    out["obs_salinity_psu"] = obs_s
    out["model_salinity_psu"] = mod_s
    out = out[out["obs_temperature_c"].notna()].copy()
    out["temperature_anomaly_c"] = out["obs_temperature_c"] - out["model_temperature_c"]
    out["salinity_anomaly_psu"] = np.where(
        out["obs_salinity_psu"].notna(),
        out["obs_salinity_psu"] - out["model_salinity_psu"], np.nan)

    log.info("MEOP anomalies at %.0f m: n=%d, mean %+.3f C, sd %.3f C",
             ref_depth_m, len(out), out["temperature_anomaly_c"].mean(),
             out["temperature_anomaly_c"].std())
    return out


def interpolate_to_grid(
    lats: np.ndarray, lons: np.ndarray, values: np.ndarray,
    radius_km: float = DECORRELATION_RADIUS_KM, power: float = IDW_POWER,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-distance-weighted field and its coverage mask.

    Only cells within `radius_km` of at least one observation are filled;
    everywhere else the correction is exactly zero and coverage is False.
    """
    grid = get_grid()
    glat, glon = grid.lat_lon
    field = np.zeros(grid.shape, dtype=np.float32)
    weight_sum = np.zeros(grid.shape, dtype=np.float32)

    reach_cells = int(np.ceil(radius_km * 1000.0 / grid.cell_size_m)) + 1

    for lat, lon, value in zip(lats, lons, values):
        if not np.isfinite(value):
            continue
        r, c = (int(v) for v in grid.lonlat_to_rowcol(lon, lat))
        r0, r1 = max(r - reach_cells, 0), min(r + reach_cells + 1, grid.ny)
        c0, c1 = max(c - reach_cells, 0), min(c + reach_cells + 1, grid.nx)

        d = haversine_km(lon, lat, glon[r0:r1, c0:c1], glat[r0:r1, c0:c1])
        inside = d <= radius_km
        if not inside.any():
            continue
        # +1 km floor stops a cell containing an observation from dominating
        # with an infinite weight.
        w = np.where(inside, 1.0 / np.maximum(d, 1.0) ** power, 0.0).astype(np.float32)
        field[r0:r1, c0:c1] += (w * float(value)).astype(np.float32)
        weight_sum[r0:r1, c0:c1] += w

    coverage = weight_sum > 0
    field[coverage] /= weight_sum[coverage]
    field[~coverage] = 0.0
    return field, coverage


def build_bias_field(
    start: date | None = None, end: date | None = None,
    n_profiles: int = 320, persist: bool = True,
) -> dict:
    """Full pipeline: profiles -> anomalies -> gridded correction + coverage."""
    start = start or settings.train_start
    end = end or settings.test_end

    archive = settings.raw_dir / "meop" / "MEOP-CTD.zip"
    if archive.exists() and archive.stat().st_size > 1_000_000_000:
        log.info("Using the real MEOP archive at %s", archive)
        profiles = meop.parse_archive(archive)
        profiles = profiles[(profiles["date"] >= start) & (profiles["date"] <= end)]
        is_synthetic = False
    else:
        profiles = meop.synthesize_profiles(start, end, n_profiles=n_profiles)
        is_synthetic = True

    anomalies = compute_anomalies(profiles)
    field, coverage = interpolate_to_grid(
        anomalies["lat"].to_numpy(float),
        anomalies["lon"].to_numpy(float),
        anomalies["temperature_anomaly_c"].to_numpy(float),
    )

    grid = get_grid()
    ocean = grid.lat <= -39.0
    summary = {
        "n_profiles": int(len(anomalies)),
        "date_range": [str(anomalies["date"].min()), str(anomalies["date"].max())],
        "ref_depth_m": meop.REF_DEPTH_M,
        "decorrelation_radius_km": DECORRELATION_RADIUS_KM,
        "mean_anomaly_c": float(anomalies["temperature_anomaly_c"].mean()),
        "std_anomaly_c": float(anomalies["temperature_anomaly_c"].std()),
        "coverage_fraction": float((coverage & ocean).sum() / max(ocean.sum(), 1)),
        "data_source": "synthetic" if is_synthetic else "observed",
        "caveat": ("Sparse bias-correction layer, not a dense real-time sensor "
                   "network. Cells outside the decorrelation radius carry a "
                   "correction of exactly zero."),
    }
    log.info("MEOP bias field: %d profiles, %.1f%% of the ocean domain covered, "
             "source=%s", summary["n_profiles"],
             100.0 * summary["coverage_fraction"], summary["data_source"])

    if persist:
        settings.processed_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(settings.processed_dir / FIELD_FILE,
                            field=field, coverage=coverage)
        (settings.processed_dir / SUMMARY_FILE).write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        anomalies.drop(columns=["levels"]).to_parquet(
            settings.processed_dir / "meop_anomalies.parquet", index=False)

    return {"field": field, "coverage": coverage,
            "summary": summary, "anomalies": anomalies}


def load_or_build_bias_field() -> np.ndarray:
    """Cached correction field, building it on first use."""
    path = settings.processed_dir / FIELD_FILE
    if path.exists():
        with np.load(path) as data:
            return data["field"].astype(np.float32)
    return build_bias_field()["field"].astype(np.float32)


def load_summary() -> dict | None:
    path = settings.processed_dir / SUMMARY_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def corrected_current_speed_factor(bias_field: np.ndarray) -> np.ndarray:
    """Translate a temperature anomaly into a current-speed adjustment.

    A warm anomaly at the reference depth implies more Circumpolar Deep Water
    than the background field carries, which is associated with a stronger
    local geostrophic flow. The proportionality used here is deliberately
    modest, +/-8% per degree, capped at +/-20%. It is a first-order coupling,
    not a dynamical calculation, and the API labels the corrected current as
    an adjusted estimate.
    """
    return np.clip(1.0 + 0.08 * bias_field, 0.8, 1.2).astype(np.float32)
