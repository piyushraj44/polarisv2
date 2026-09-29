"""Historical replay: would the system have warned before a real besetment?

The scenario is the Akademik Shokalskiy, beset in fast-forming pack ice near
Commonwealth Bay on 24 December 2013 during the Australasian Antarctic
Expedition, and freed on 7 January 2014. Xue Long, sent to assist, became
stuck in turn on 3 January 2014.

Why this case is the right test. The vessel was not crushed by ice it sailed
into; a blizzard drove the pack around it while it lay stopped, in a bay whose
ice regime had already been changed by the grounding of iceberg B09B. That is
precisely the closure signature `advisory.entrapment_warning` looks for, and
B09B is in our iceberg registry with real tracked positions.

HONESTY ABOUT THE TRACK. We do not have AIS for this voyage. The waypoints
below are reconstructed from published expedition reports and news coverage,
positions interpolated between documented fixes, and every frame is flagged
`track_is_reconstructed`. The SEA-ICE DATA IS REAL: NSIDC-0051 for
December 2013 and January 2014, downloaded separately from the training
window. The forecast model was trained on 2021-2023 and has never seen 2013,
so this is a genuine out-of-sample test rather than a demonstration on data
the model already fitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.grid import get_grid
from polaris.logging_conf import get_logger

log = get_logger(__name__)

REPLAY_STORE_DIR = "processed_replay"

# Documented waypoints. Sources are in `citation` below.
SHOKALSKIY_WAYPOINTS: list[dict] = [
    {"date": date(2013, 12, 8), "lat": -46.60, "lon": 168.33,
     "note": "Departed Bluff, New Zealand."},
    {"date": date(2013, 12, 14), "lat": -57.50, "lon": 158.00,
     "note": "Southern Ocean transit."},
    {"date": date(2013, 12, 19), "lat": -64.20, "lon": 148.50,
     "note": "Approaching the East Antarctic coast."},
    {"date": date(2013, 12, 21), "lat": -66.40, "lon": 145.60,
     "note": "Working near Commonwealth Bay, east of the grounded berg B09B."},
    {"date": date(2013, 12, 23), "lat": -66.78, "lon": 144.60,
     "note": "Shore parties operating; vessel largely stationary."},
    {"date": date(2013, 12, 24), "lat": -66.87, "lon": 144.33,
     "note": "BESET. A blizzard drove pack ice around the vessel."},
    {"date": date(2014, 1, 2), "lat": -66.87, "lon": 144.33,
     "note": "Passengers evacuated by helicopter to Xue Long / Aurora Australis."},
    {"date": date(2014, 1, 7), "lat": -66.70, "lon": 144.90,
     "note": "Broke free as the pack relaxed; proceeded north."},
]

INCIDENT_DATE = date(2013, 12, 24)
SCENARIO_ID = "shokalskiy-2013"

CITATION = (
    "Track reconstructed from published Australasian Antarctic Expedition "
    "reports and contemporaneous news coverage of the 24 December 2013 "
    "besetment near Commonwealth Bay; positions between documented fixes are "
    "interpolated and are NOT AIS. Sea-ice fields are real NSIDC-0051 daily "
    "concentration for the period. The forecast model was trained on 2021-2023 "
    "and has never seen this period."
)


@dataclass
class ReplayFrameResult:
    when: date
    lat: float
    lon: float
    sic_at_vessel: float | None
    local_mean_sic: float | None
    advisories: list
    would_have_warned: bool
    note: str | None = None


def interpolate_track(waypoints: list[dict] | None = None) -> list[dict]:
    """Daily positions between the documented waypoints."""
    waypoints = waypoints or SHOKALSKIY_WAYPOINTS
    out: list[dict] = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        span = (b["date"] - a["date"]).days
        for k in range(span):
            f = k / max(span, 1)
            out.append({
                "date": a["date"] + timedelta(days=k),
                "lat": a["lat"] + f * (b["lat"] - a["lat"]),
                "lon": a["lon"] + f * (b["lon"] - a["lon"]),
                "note": a["note"] if k == 0 else None,
                "is_documented_fix": k == 0,
            })
    last = waypoints[-1]
    out.append({"date": last["date"], "lat": last["lat"], "lon": last["lon"],
                "note": last["note"], "is_documented_fix": True})
    return out


def replay_store_path() -> Path:
    return settings.data_dir / REPLAY_STORE_DIR


def build_replay_store(force: bool = False):
    """Build a gridded store for the replay period from the 2013-14 raw data.

    Reads straight from the replay raw directories. An earlier version renamed
    `raw/nsidc` and `raw/era5` in place to point the preprocessor at the replay
    data and renamed them back afterwards; a crash between the two left the
    main cache under the wrong name. Passing the directories explicitly is both
    safer and clearer.
    """
    from polaris.data import preprocess

    out_dir = replay_store_path()
    if (out_dir / preprocess.MANIFEST).exists() and not force:
        return preprocess.MasterStore(out_dir)

    nsidc_dir = settings.raw_dir / "nsidc_replay"
    era5_dir = settings.raw_dir / "era5_replay"
    if not nsidc_dir.exists() or not any(nsidc_dir.glob("*.nc")):
        raise FileNotFoundError(
            "Replay data not downloaded. Run "
            "`python -m scripts.download_data --replay` first."
        )

    preprocess.build_master(
        start=date(2013, 11, 25), end=date(2014, 1, 20),
        out_dir=out_dir, nsidc_dir=nsidc_dir, era5_dir=era5_dir)
    return preprocess.MasterStore(out_dir)


def run_replay(service, horizon_days: int = 7, closure_radius_cells: int = 2) -> dict:
    """Replay the voyage day by day, asking what the system would have said.

    For each day the vessel is inside the grid, the trained model is
    initialised on that day's real observed history and the entrapment check
    is run against each forecast lead day. The first day that produces a
    warning-or-worse advisory is the answer to "how much notice would this
    have given?".
    """
    from polaris.services.advisory import entrapment_warning

    store = build_replay_store()
    grid = get_grid()
    track = interpolate_track()

    frames: list[ReplayFrameResult] = []
    first_warning: date | None = None

    for point in track:
        when = point["date"]
        index = store.index_of(when)
        if index is None:
            frames.append(ReplayFrameResult(
                when, point["lat"], point["lon"], None, None, [], False,
                note=point.get("note")))
            continue

        observed = store.sic(index)
        row, col = (int(v) for v in grid.lonlat_to_rowcol(point["lon"], point["lat"]))
        sic_here = float(observed[row, col])

        r0, r1 = max(row - closure_radius_cells, 0), min(row + closure_radius_cells + 1, grid.ny)
        c0, c1 = max(col - closure_radius_cells, 0), min(col + closure_radius_cells + 1, grid.nx)
        local_mean = float(observed[r0:r1, c0:c1].mean())

        advisories = []
        try:
            forecast = _forecast_on(service, store, when, horizon_days)
        except Exception as exc:
            log.debug("No forecast for %s: %s", when, exc)
            forecast = None

        if forecast is not None:
            for lead in range(1, forecast.shape[0] + 1):
                warning = entrapment_warning(observed, forecast[lead - 1],
                                             point["lat"], point["lon"],
                                             radius_cells=closure_radius_cells)
                if warning is None:
                    continue
                payload = warning.as_dict()
                payload["evidence"]["lead_day"] = lead
                payload["evidence"]["valid_date"] = (when + timedelta(days=lead)).isoformat()
                advisories.append(payload)

        warned = any(a["severity"] in ("warning", "critical") for a in advisories)
        if warned and first_warning is None:
            first_warning = when

        frames.append(ReplayFrameResult(
            when, point["lat"], point["lon"], round(sic_here, 4),
            round(local_mean, 4), advisories, warned, note=point.get("note")))

    days_of_warning = ((INCIDENT_DATE - first_warning).days
                       if first_warning is not None else None)
    return {
        "scenario_id": SCENARIO_ID,
        "title": "Akademik Shokalskiy besetment, Commonwealth Bay, December 2013",
        "vessel_name": "Akademik Shokalskiy",
        "incident_date": INCIDENT_DATE,
        "incident_lat": -66.87, "incident_lon": 144.33,
        "frames": frames,
        "first_warning_date": first_warning,
        "days_of_warning": days_of_warning,
        "citation": CITATION,
        "track_is_reconstructed": True,
        "sea_ice_is_real": True,
        "store_source": store.sic_source.value,
    }


def _forecast_on(service, store, when: date, horizon_days: int,
                 return_members: bool = False) -> np.ndarray | None:
    """Run the trained ensemble on the replay store for one initialisation day.

    With `return_members` the per-seed stack is returned instead of the mean,
    which the probabilistic besetment model needs: counting how many members
    trip the criterion is what makes its output an ensemble statement.
    """
    import torch

    service._load_seaice()
    if not service._seaice_models:
        return None

    index = store.index_of(when)
    history = settings.history_len
    start = index - history + 1
    if start < 0:
        return None
    if any((store.dates[i + 1] - store.dates[i]).days != 1 for i in range(start, index)):
        return None

    ny, nx = store.valid_mask.shape
    window = store.patch(start, index + 1, 0, ny, 0, nx)
    x = torch.from_numpy(service._normaliser.apply(window)).unsqueeze(0)
    with torch.no_grad():
        members = np.stack([m.predict(x).squeeze(0).numpy()
                            for m in service._seaice_models])
    if return_members:
        members[:, :, store.land_mask] = 0.0
        return np.clip(members[:, :horizon_days], 0.0, 1.0)
    mean = members.mean(axis=0)
    mean[:, store.land_mask] = 0.0
    return np.clip(mean[:horizon_days], 0.0, 1.0)
