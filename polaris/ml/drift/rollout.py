"""Multi-day trajectory integration and displacement-error metrics.

Residual RMSE on a single day is not what a navigator cares about. What
matters is where the berg actually ends up after a week, so the model is
scored on trajectory error:

    ADE   average displacement error - mean great-circle distance between the
          predicted and observed position, over every lead day
    FDE   final displacement error - the same distance at the last lead day

Both in kilometres, both computed geodesically.

Three forecasts are always produced and compared:

    persistence   hold the last observed velocity constant
    physics       the drag force balance alone, no learning
    hybrid        physics plus the learned residual

Rollout is honest about what it can see. At every step the environment is
sampled from the gridded store at the berg's *current predicted* position, and
the velocity-history features are filled from the model's own prior steps, not
from observations it would not have at forecast time.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from polaris.data.preprocess import MasterStore
from polaris.grid import displace_lonlat, get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.ml.drift.features import (
    FEATURE_COLUMNS, HISTORY_WINDOW, history_features, sample_environment,
)
from polaris.ml.drift.grounding import GroundingHMM
from polaris.ml.drift.physics import BergGeometry, ocean_current, physics_velocity

log = get_logger(__name__)

SECONDS_PER_DAY = 86400.0

# A berg that travelled less than this over the forecast horizon is treated as
# grounded for reporting purposes. Used only to stratify metrics, never as a
# model input.
MOBILE_THRESHOLD_KM = 5.0


def _feature_row(
    store: MasterStore, t: int, lat: float, lon: float, when: date,
    geometry: BergGeometry, hist_u: list[float], hist_v: list[float],
    hmm=None,
) -> tuple[np.ndarray, float, float]:
    """Build one feature vector at a position/time. Returns (x, u_phys, v_phys)."""
    grid = get_grid()
    r, c = grid.lonlat_to_rowcol(lon, lat)
    r, c = int(r), int(c)

    env = sample_environment(store, t, r, c)
    u10, v10 = env["u10"], env["v10"]
    msl, t2m, sic = env["msl"], env["t2m"], env["sic"]
    gx, gy = env["sic_grad_x"], env["sic_grad_y"]

    # Same current source the training features used, evaluated at this
    # berg's keel depth and this step's calendar month.
    u_cur, v_cur = ocean_current(lat, lon, when=when, draft_m=geometry.draft_m)
    u_cur, v_cur = float(np.ravel(u_cur)[0]), float(np.ravel(v_cur)[0])
    u_phys, v_phys = physics_velocity(u10, v10, u_cur, v_cur, geometry)

    # Same grounding gate the training features used. During a rollout the
    # history is the model's own prior steps, which is what an operator would
    # have too: a berg predicted not to move keeps its physics suppressed.
    p_free = 1.0
    if hmm is not None:
        speeds = [float(np.hypot(a, b)) for a, b in zip(hist_u, hist_v)]
        p_free = hmm.p_free_now(speeds)
        u_phys = u_phys * p_free
        v_phys = v_phys * p_free
    u_phys, v_phys = float(u_phys), float(v_phys)

    wind_speed = float(np.hypot(u10, v10))
    doy = when.timetuple().tm_yday
    lon_r = np.radians(lon)

    values = {
        "u10": u10, "v10": v10, "wind_speed": wind_speed,
        "wind_dir_sin": v10 / wind_speed if wind_speed > 0.1 else 0.0,
        "wind_dir_cos": u10 / wind_speed if wind_speed > 0.1 else 0.0,
        "msl_hpa": msl / 100.0, "t2m_c": t2m - 273.15,
        "u_current": float(u_cur), "v_current": float(v_cur),
        "current_speed": float(np.hypot(u_cur, v_cur)),
        "sic": sic, "sic_grad_mag": float(np.hypot(gx, gy)),
        "sic_grad_x": gx, "sic_grad_y": gy,
        "u_physics": u_phys, "v_physics": v_phys,
        "physics_speed": float(np.hypot(u_phys, v_phys)),
        "p_free": p_free,
        **history_features(hist_u, hist_v),
        "lat": lat, "lon_sin": float(np.sin(lon_r)), "lon_cos": float(np.cos(lon_r)),
        "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
        "length_km": geometry.length_km, "width_km": geometry.width_km,
        "draft_m": geometry.draft_m, "alpha": geometry.alpha,
    }
    return (np.array([[values[k] for k in FEATURE_COLUMNS]], dtype=np.float64),
            u_phys, v_phys)


def rollout(
    store: MasterStore,
    bundle,                       # DriftModelBundle or None for physics-only
    start_lat: float,
    start_lon: float,
    start_date: date,
    geometry: BergGeometry,
    horizon_days: int = 7,
    seed_hist_u: list[float] | None = None,
    seed_hist_v: list[float] | None = None,
    hmm=None,
) -> list[dict]:
    """Integrate the berg forward. Returns one dict per lead day.

    `bundle=None` gives the physics-only trajectory.
    """
    lat, lon = float(start_lat), float(start_lon)
    hist_u = list(seed_hist_u or [])
    hist_v = list(seed_hist_v or [])
    out: list[dict] = []

    for lead in range(1, horizon_days + 1):
        when = start_date + timedelta(days=lead - 1)
        t = store.index_of(when)
        if t is None:
            t = store.nearest_index(when)

        x, u_phys, v_phys = _feature_row(store, t, lat, lon, when, geometry,
                                         hist_u, hist_v, hmm=hmm)
        if bundle is None:
            u, v = u_phys, v_phys
            u_res = v_res = 0.0
        else:
            u_res, v_res = bundle.predict_residual(x)
            u_res, v_res = float(u_res[0]), float(v_res[0])
            u, v = u_phys + u_res, v_phys + v_res

        lon, lat = displace_lonlat(lon, lat, u, v, SECONDS_PER_DAY)
        hist_u.append(u)
        hist_v.append(v)
        out.append({
            "lead_day": lead, "date": start_date + timedelta(days=lead),
            "lat": lat, "lon": lon,
            "u_ms": u, "v_ms": v,
            "u_physics": u_phys, "v_physics": v_phys,
            "u_residual": u_res, "v_residual": v_res,
            "p_free": float(x[0][FEATURE_COLUMNS.index("p_free")]),
        })
    return out


def persistence_rollout(
    start_lat: float, start_lon: float, start_date: date,
    u_last: float, v_last: float, horizon_days: int = 7,
) -> list[dict]:
    """Hold the last observed velocity constant. The baseline to beat."""
    lat, lon = float(start_lat), float(start_lon)
    out: list[dict] = []
    for lead in range(1, horizon_days + 1):
        lon, lat = displace_lonlat(lon, lat, u_last, v_last, SECONDS_PER_DAY)
        out.append({"lead_day": lead, "date": start_date + timedelta(days=lead),
                    "lat": lat, "lon": lon, "u_ms": u_last, "v_ms": v_last})
    return out


def displacement_errors(predicted: list[dict], truth: list[dict]) -> dict:
    """ADE and FDE in km, plus the per-lead-day error series."""
    n = min(len(predicted), len(truth))
    if n == 0:
        return {"ade_km": float("nan"), "fde_km": float("nan"), "per_lead": []}
    errors = [
        float(haversine_km(predicted[i]["lon"], predicted[i]["lat"],
                           truth[i]["lon"], truth[i]["lat"]))
        for i in range(n)
    ]
    return {
        "ade_km": float(np.mean(errors)),
        "fde_km": float(errors[-1]),
        "n_leads": n,
        "per_lead": [{"lead_day": i + 1, "error_km": e} for i, e in enumerate(errors)],
    }


def build_truth_windows(
    tracks, horizon_days: int, min_start: date | None = None,
) -> list[dict]:
    """Every launchable forecast window in the observed tracks.

    A window is usable only when the berg has a fix on every one of the
    `horizon_days` days after the start, so predicted and observed positions
    can be compared day by day with no interpolation.
    """
    windows: list[dict] = []
    has_flag = "is_interpolated" in tracks.columns
    for berg_id, grp in tracks.groupby("iceberg_id", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        by_date = {row.date: (row.lat, row.lon) for row in grp.itertuples()}
        real = ({row.date for row in grp.itertuples() if not row.is_interpolated}
                if has_flag else set(by_date))
        geometry = BergGeometry.from_size(
            float(grp["length_km"].iloc[0]), float(grp["width_km"].iloc[0]))

        for row in grp.itertuples():
            start = row.date
            if min_start is not None and start < min_start:
                continue
            # Anchor the window on genuine observations: the launch position
            # and the final verified position must both be real fixes, so ADE
            # and especially FDE are never scored against interpolated truth.
            if start not in real:
                continue
            if (start + timedelta(days=horizon_days)) not in real:
                continue
            wanted = [start + timedelta(days=k) for k in range(1, horizon_days + 1)]
            if any(d not in by_date for d in wanted):
                continue
            # Seed the full history window the mobility features need, so a
            # rollout never sees a feature it could not compute operationally.
            prev = [start - timedelta(days=k)
                    for k in range(HISTORY_WINDOW, 0, -1)]
            if any(d not in by_date for d in prev):
                continue

            hist_u, hist_v = [], []
            chain = prev + [start]
            for a, b in zip(chain[:-1], chain[1:]):
                la, lo = by_date[a]
                lb, lob = by_date[b]
                mean_lat = np.radians(0.5 * (la + lb))
                dlon = ((lob - lo + 180.0) % 360.0) - 180.0
                hist_u.append(dlon * 111_320.0 * np.cos(mean_lat) / SECONDS_PER_DAY)
                hist_v.append((lb - la) * 110_574.0 / SECONDS_PER_DAY)

            truth = [{"lead_day": k + 1, "date": d,
                      "lat": by_date[d][0], "lon": by_date[d][1]}
                     for k, d in enumerate(wanted)]
            # Post-hoc stratification label. Never a model input: it is used
            # only to report skill separately for bergs that actually moved,
            # because an average dominated by grounded bergs flatters every
            # method equally and hides whether the model learned anything.
            observed_travel_km = float(haversine_km(
                row.lon, row.lat, truth[-1]["lon"], truth[-1]["lat"]))

            windows.append({
                "iceberg_id": berg_id,
                "start_date": start,
                "start_lat": row.lat, "start_lon": row.lon,
                "geometry": geometry,
                "hist_u": hist_u, "hist_v": hist_v,
                "truth": truth,
                "observed_travel_km": observed_travel_km,
                "is_mobile": observed_travel_km >= MOBILE_THRESHOLD_KM,
            })
    return windows
