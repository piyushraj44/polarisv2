"""Feature engineering for the iceberg-drift residual model.

Turns raw BYU/NIC iceberg tracks into a supervised tabular dataset:

    one row = one iceberg on one day
    target  = (u_residual, v_residual) in m/s
            = observed velocity minus the physics-predicted velocity

The observed velocity is a centred finite difference of consecutive daily
positions, converted to m/s on the local tangent plane. Every environmental
feature is sampled from the real gridded store at the berg's own cell on its
own day: ERA5 wind and pressure, NSIDC sea-ice concentration, and the local
concentration gradient.

Why residuals rather than the velocity itself. The physics term already
explains most of the drift, and it extrapolates safely to conditions the model
never saw. Learning only the part physics gets wrong keeps the model small
enough not to overfit a few thousand rows, and keeps the prediction anchored
to a force balance rather than to a pattern match. This is the IDRIFTNET
structure the problem statement cites, with gradient boosting in place of the
spectral network because the sample count here is thousands, not millions.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from polaris.data.preprocess import MasterStore
from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.ml.drift.grounding import GroundingHMM
from polaris.ml.drift.physics import (
    BergGeometry, ocean_current, physics_velocity,
)

log = get_logger(__name__)

SECONDS_PER_DAY = 86400.0

FEATURE_COLUMNS = [
    "u10", "v10", "wind_speed", "wind_dir_sin", "wind_dir_cos",
    "msl_hpa", "t2m_c",
    "u_current", "v_current", "current_speed",
    "sic", "sic_grad_mag", "sic_grad_x", "sic_grad_y",
    "u_physics", "v_physics", "physics_speed", "p_free",
    "u_prev1", "v_prev1", "u_prev3", "v_prev3",
    "recent_speed", "frac_static_14d", "has_history",
    "lat", "lon_sin", "lon_cos",
    "doy_sin", "doy_cos",
    "length_km", "width_km", "draft_m", "alpha",
]
TARGET_COLUMNS = ["u_residual", "v_residual"]

# A tabular berg does not exceed ~1.5 m/s; anything faster is a tracking error
# that survived the per-track jump filter.
MAX_SPEED_MS = 1.5

# Below 1 km/day a berg is not meaningfully drifting.
STATIC_SPEED_MS = 1000.0 / SECONDS_PER_DAY
HISTORY_WINDOW = 14


def history_features(hist_u: list[float], hist_v: list[float]) -> dict[str, float]:
    """Mobility features derived from the berg's own recent velocity history.

    These exist because roughly half of the BYU/NIC catalogue at any time is
    *grounded*, not drifting. D15A has sat in Prydz Bay for years; C32 and
    UK324 are pinned near Commonwealth Bay; each moves under 11 km in three
    years while D27 and D28 travel over 4000 km. A grounded berg is still a
    real navigation hazard - the grounding of B09B is what closed
    Commonwealth Bay and trapped the Akademik Shokalskiy - so these rows must
    stay in the dataset. What they must not do is teach the model that
    icebergs in general do not move.

    Encoding recent mobility explicitly lets the model separate the two
    regimes: near-zero recent speed and a high static fraction say "pinned,
    cancel the physics drift", while an active history says "free-floating,
    trust the force balance". Every one of these is computable at forecast
    time from the track history alone, so nothing here leaks the future.
    """
    speeds = [float(np.hypot(u, v)) for u, v in zip(hist_u, hist_v)]
    recent = speeds[-HISTORY_WINDOW:]
    return {
        "u_prev1": hist_u[-1] if hist_u else 0.0,
        "v_prev1": hist_v[-1] if hist_v else 0.0,
        "u_prev3": float(np.mean(hist_u[-3:])) if hist_u else 0.0,
        "v_prev3": float(np.mean(hist_v[-3:])) if hist_v else 0.0,
        "recent_speed": float(np.mean(recent)) if recent else 0.0,
        "frac_static_14d": (float(np.mean([s < STATIC_SPEED_MS for s in recent]))
                            if recent else 0.5),
        "has_history": 1.0 if len(speeds) >= 3 else 0.0,
    }


def observed_velocity(
    lon0: float, lat0: float, lon1: float, lat1: float, days: float
) -> tuple[float, float]:
    """Eastward/northward velocity in m/s between two daily fixes."""
    seconds = max(days, 1e-6) * SECONDS_PER_DAY
    mean_lat = np.radians(0.5 * (lat0 + lat1))
    dlon = ((lon1 - lon0 + 180.0) % 360.0) - 180.0
    dx_m = dlon * 111_320.0 * np.cos(mean_lat)
    dy_m = (lat1 - lat0) * 110_574.0
    return float(dx_m / seconds), float(dy_m / seconds)


def _sic_gradient(patch: np.ndarray, row: int, col: int) -> tuple[float, float]:
    """Central difference of concentration per 100 km, in grid axes.

    `patch` is the small neighbourhood returned by `MasterStore.window`, and
    (row, col) are the indices of the centre cell *within that patch*.
    """
    ny, nx = patch.shape
    r0, r1 = max(row - 2, 0), min(row + 2, ny - 1)
    c0, c1 = max(col - 2, 0), min(col + 2, nx - 1)
    cell_km = get_grid().cell_size_m / 1000.0
    dy = (patch[r1, col] - patch[r0, col]) / max((r1 - r0) * cell_km, 1e-6) * 100.0
    dx = (patch[row, c1] - patch[row, c0]) / max((c1 - c0) * cell_km, 1e-6) * 100.0
    # Row index increases southward, so flip to get a northward gradient.
    return float(dx), float(-dy)


def sample_environment(store, t: int, row: int, col: int) -> dict[str, float]:
    """Decode only the cells we need: wind, pressure, temperature, ice."""
    sic_patch, pr, pc = store.window("sic", t, row, col, halo=2)
    gx, gy = _sic_gradient(sic_patch, pr, pc)
    return {
        "u10": store.point("u10", t, row, col),
        "v10": store.point("v10", t, row, col),
        "msl": store.point("msl", t, row, col),
        "t2m": store.point("t2m", t, row, col),
        "sic": float(sic_patch[pr, pc]),
        "sic_grad_x": gx, "sic_grad_y": gy,
    }


def build_drift_dataset(tracks, store: MasterStore, min_rows_per_berg: int = 40,
                        hmm: GroundingHMM | None = None):
    """Join iceberg tracks to the gridded store and compute physics residuals.

    `tracks` is the tidy DataFrame from `data.sources.icebergs.load_tracks`.
    Returns a pandas DataFrame with FEATURE_COLUMNS + TARGET_COLUMNS plus
    bookkeeping columns (iceberg_id, date, lat, lon, observed velocities).
    """
    import pandas as pd

    grid = get_grid()
    rows: list[dict] = []
    skipped_no_grid_day = 0
    skipped_fast = 0

    for berg_id, grp in tracks.groupby("iceberg_id", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        geometry = BergGeometry.from_size(
            float(grp["length_km"].iloc[0]), float(grp["width_km"].iloc[0]))

        # Velocity history, kept per berg so it never leaks across icebergs.
        hist_u: list[float] = []
        hist_v: list[float] = []

        for i in range(len(grp) - 1):
            d0: date = grp.at[i, "date"]
            d1: date = grp.at[i + 1, "date"]
            gap = (d1 - d0).days
            if gap < 1 or gap > 3:
                hist_u.clear()
                hist_v.clear()
                continue

            lat0, lon0 = float(grp.at[i, "lat"]), float(grp.at[i, "lon"])
            lat1, lon1 = float(grp.at[i + 1, "lat"]), float(grp.at[i + 1, "lon"])
            u_obs, v_obs = observed_velocity(lon0, lat0, lon1, lat1, gap)
            if np.hypot(u_obs, v_obs) > MAX_SPEED_MS:
                skipped_fast += 1
                continue

            t = store.index_of(d0)
            if t is None:
                skipped_no_grid_day += 1
                continue

            r, c = grid.lonlat_to_rowcol(lon0, lat0)
            r, c = int(r), int(c)

            env = sample_environment(store, t, r, c)
            u10, v10 = env["u10"], env["v10"]
            msl, t2m, sic = env["msl"], env["t2m"], env["sic"]
            gx, gy = env["sic_grad_x"], env["sic_grad_y"]

            # Keel-averaged ORAS5 current when the cache exists, else the
            # analytic fallback. Passing the draft matters: the water-drag
            # term integrates over the keel, not the surface.
            u_cur, v_cur = ocean_current(
                lat0, lon0, when=d0, draft_m=geometry.draft_m)
            u_cur, v_cur = float(np.ravel(u_cur)[0]), float(np.ravel(v_cur)[0])
            u_phys, v_phys = physics_velocity(u10, v10, u_cur, v_cur, geometry)
            u_phys, v_phys = float(u_phys), float(v_phys)

            # Gate the force balance by the probability the berg is actually
            # free to move. `hist_u`/`hist_v` hold only this berg's earlier
            # observed velocities and are cleared across gaps, so the gate is
            # causal and cannot see the step it is about to predict.
            p_free = 1.0
            if hmm is not None:
                speeds = [float(np.hypot(a, b)) for a, b in zip(hist_u, hist_v)]
                p_free = hmm.p_free_now(speeds)
                u_phys *= p_free
                v_phys *= p_free

            wind_speed = float(np.hypot(u10, v10))
            doy = d0.timetuple().tm_yday
            lon_r = np.radians(lon0)

            rows.append({
                "iceberg_id": berg_id, "date": d0,
                "lat": lat0, "lon": lon0,
                "u_obs": u_obs, "v_obs": v_obs,
                "u_physics": u_phys, "v_physics": v_phys,
                "physics_speed": float(np.hypot(u_phys, v_phys)),
                "p_free": p_free,
                "u_residual": u_obs - u_phys, "v_residual": v_obs - v_phys,
                "u10": u10, "v10": v10, "wind_speed": wind_speed,
                "wind_dir_sin": float(v10 / wind_speed) if wind_speed > 0.1 else 0.0,
                "wind_dir_cos": float(u10 / wind_speed) if wind_speed > 0.1 else 0.0,
                "msl_hpa": msl / 100.0, "t2m_c": t2m - 273.15,
                "u_current": float(u_cur), "v_current": float(v_cur),
                "current_speed": float(np.hypot(u_cur, v_cur)),
                "sic": sic, "sic_grad_x": gx, "sic_grad_y": gy,
                "sic_grad_mag": float(np.hypot(gx, gy)),
                **history_features(hist_u, hist_v),
                "lon_sin": float(np.sin(lon_r)), "lon_cos": float(np.cos(lon_r)),
                "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
                "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
                "length_km": geometry.length_km, "width_km": geometry.width_km,
                "draft_m": geometry.draft_m, "alpha": geometry.alpha,
                "gap_days": gap,
            })
            hist_u.append(u_obs)
            hist_v.append(v_obs)

    if not rows:
        raise RuntimeError("No drift samples could be built. Check the date overlap.")

    df = pd.DataFrame.from_records(rows)
    counts = df.groupby("iceberg_id")["date"].count()
    keep = counts[counts >= min_rows_per_berg].index
    df = df[df["iceberg_id"].isin(keep)].reset_index(drop=True)

    log.info("Drift dataset: %d rows, %d icebergs (%s..%s). "
             "Skipped %d without a grid day, %d implausibly fast.",
             len(df), df["iceberg_id"].nunique(), df["date"].min(), df["date"].max(),
             skipped_no_grid_day, skipped_fast)
    return df


def chronological_split(df, train_end: date, val_end: date):
    """Split by date. Same discipline as the sea-ice model: never randomised."""
    train = df[df["date"] <= train_end]
    val = df[(df["date"] > train_end) & (df["date"] <= val_end)]
    test = df[df["date"] > val_end]
    log.info("Drift split: train=%d val=%d test=%d rows", len(train), len(val), len(test))
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def great_circle_error_km(
    pred_lon: np.ndarray, pred_lat: np.ndarray,
    true_lon: np.ndarray, true_lat: np.ndarray,
) -> np.ndarray:
    return haversine_km(pred_lon, pred_lat, true_lon, true_lat)
