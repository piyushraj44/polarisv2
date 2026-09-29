"""Near-real-time ingest: forecast from the latest day the archive can reach.

The trained model needs seven days of sea-ice and surface forcing ending on
the day it forecasts from. The demonstration store stops on 2023-12-31. This
builds a second, rolling store from the near-real-time streams of the same
data, so the console can forecast from the most recent day they cover:

  sea ice   NSIDC-0081 v2, "Near-Real-Time DMSP SSMIS Daily Polar Gridded Sea
            Ice Concentrations": the same 25 km polar stereographic grid and
            NASA Team algorithm as NSIDC-0051, which the model was trained
            on, published about two days behind real time. No regridding.
  forcing   ERA5 from the Copernicus Climate Data Store. Its most recent days
            are ERA5T, the preliminary release, about five days behind real
            time. That, not the sea ice, sets how recent the forecast can be.

The forecast is issued from the last day BOTH cover, so it is honestly "from
five days ago", with its leads reaching past today; the store records that
day and the console says it. Nothing about the model changes.

The rolling store is written to `data/processed_live` and served by setting
PROCESSED_SUBDIR=processed_live. It is built by the same `build_master` as
the main store, and then given the main store's auxiliary files - above all
its climatology (2021-2022, the training years), so the conventional
baseline stays the one the fuel study measured against, not an average of
the last six weeks.

Run:   python -m scripts.ingest_nrt              # fetch, then build
       python -m scripts.ingest_nrt --no-fetch   # rebuild from what is cached
Needs: EARTHDATA_USERNAME / EARTHDATA_PASSWORD and CDS_API_KEY in `.env`.
"""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from polaris.config import settings
from polaris.logging_conf import get_logger

log = get_logger(__name__)

NRT_SHORT_NAMES = ["NSIDC-0081"]
LIVE_SUBDIR = "processed_live"
MANIFEST_NAME = "nrt.json"
ERA5T_LAG_DAYS = 5
DEFAULT_DAYS = 45
# Written by other pipelines into the processed store and read from wherever
# the store is served. The climatology is overwritten on purpose.
AUX_FILES = ("sic_climatology.npy", "oras5_currents.npz", "oras5_seaice.npz",
             "meop_bias_field.npz", "meop_bias_summary.json", "meop_anomalies.parquet")


def raw_dirs() -> tuple[Path, Path]:
    return settings.raw_dir / "nsidc_nrt", settings.raw_dir / "era5_nrt"


def live_dir() -> Path:
    return settings.data_dir / LIVE_SUBDIR


def window(as_of: date, days: int = DEFAULT_DAYS) -> tuple[date, date, date]:
    """(first day, last sea-ice day to ask for, last forcing day to ask for)."""
    last_sic = as_of - timedelta(days=1)
    last_era5 = as_of - timedelta(days=ERA5T_LAG_DAYS)
    return as_of - timedelta(days=days), last_sic, last_era5


def fetch(as_of: date, days: int = DEFAULT_DAYS) -> dict:
    """Download NSIDC-0081 and ERA5/ERA5T for the rolling window."""
    from polaris.data.sources import nsidc

    start, last_sic, last_era5 = window(as_of, days)
    nsidc_dir, era5_dir = raw_dirs()
    files = nsidc.download(start, last_sic, out_dir=nsidc_dir,
                           short_names=NRT_SHORT_NAMES)
    era5_files = fetch_era5(start, last_era5, era5_dir)
    return {"nsidc_files": len(files), "era5_files": len(era5_files)}


def fetch_era5(start: date, end: date, out_dir: Path) -> list[Path]:
    """ERA5 for exactly the days in [start, end], one request per month.

    The main download asks for days 1-31 of each month and skips years
    already on disk, which is right for a finished archive and wrong for a
    rolling one: the current month is still being written. So every month
    here is asked for day by day, and replaced.
    """
    from polaris.data.sources import era5

    out_dir.mkdir(parents=True, exist_ok=True)
    client = era5._client()
    out = []
    month = date(start.year, start.month, 1)
    while month <= end:
        nxt = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
        first, last = max(start, month), min(end, nxt - timedelta(days=1))
        target = out_dir / f"era5_sh_{month.year}{month.month:02d}.nc"
        request = {
            "product_type": ["reanalysis"],
            "variable": list(era5.VARIABLES.keys()),
            "year": [str(month.year)], "month": [f"{month.month:02d}"],
            "day": [f"{d:02d}" for d in range(first.day, last.day + 1)],
            "time": [era5.SNAPSHOT_HOUR], "area": era5.AREA, "grid": era5.GRID_RES,
            "data_format": "netcdf", "download_format": "unarchived",
        }
        tmp = target.with_suffix(".part")
        client.retrieve(era5.DATASET, request, str(tmp))
        tmp.replace(target)
        out.append(target)
        month = nxt
    return out


def build(start: date, end: date, nsidc_dir: Path, era5_dir: Path,
          out_dir: Path | None = None, main_dir: Path | None = None,
          sources: dict | None = None, from_archive: bool = False) -> dict:
    """Build the rolling store, give it the main store's auxiliaries, record it."""
    from polaris.data import preprocess

    out_dir = out_dir or live_dir()
    main_dir = main_dir or (settings.data_dir / "processed")
    _, report = preprocess.build_master(
        start, end, out_dir=out_dir, nsidc_dir=nsidc_dir, era5_dir=era5_dir,
        climatology_from=main_dir / "sic_climatology.npy")
    copied = []
    for name in AUX_FILES:
        src = main_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    store = preprocess.MasterStore(out_dir)
    first, last = store.date_range()
    info = {
        "mode": "near-real-time",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": [first.isoformat(), last.isoformat()],
        "forecast_from": last.isoformat(),
        "sea_ice": ("NSIDC-0051 v2 archive files, standing in for NSIDC-0081"
                    if from_archive else
                    "NSIDC-0081 v2 (NRT DMSP SSMIS), 25 km, the NSIDC-0051 grid"),
        "forcing": ("ERA5 archive, standing in for ERA5T" if from_archive else
                    "ERA5 / ERA5T (preliminary) via CDS, 12:00 UTC snapshots"),
        "sic_source": store.sic_source.value if hasattr(store.sic_source, "value")
        else str(store.sic_source),
        "auxiliary_from_main_store": copied,
        "climatology": "copied from the main store (2021-2022, the training years)",
        **(sources or {}),
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(info, indent=1), encoding="utf-8")
    log.info("Near-real-time store %s..%s written to %s", first, last, out_dir)
    return info


def read_manifest(store_dir: Path | None = None) -> dict | None:
    path = (store_dir or settings.processed_dir) / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
