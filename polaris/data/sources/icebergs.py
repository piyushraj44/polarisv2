"""Antarctic iceberg tracks from the BYU/NIC Antarctic Iceberg Tracking Database.

Source: Brigham Young University Center for Remote Sensing, consolidated
database v8.0, https://www.scp.byu.edu/data/iceberg/database1.html
Reference: Budge & Long (2018), IEEE JSTARS, doi:10.1109/JSTARS.2017.2784186

File format, one CSV per named iceberg:

    date, <sensor>_1, <sensor>_2, <sensor>_3, ..., size_1, size_2

`date` is YYYYDDD (year and day-of-year). Each sensor contributes a triple of
latitude, longitude and a validity flag; a flag of 0 means that sensor did not
see the berg that day, and the lat/lon are filled with 0. Sensors present vary
by iceberg and era: nic, ascat, qscat, seawinds, oscat, ers, nscat, sass.
`size_1`/`size_2` are length and width in nautical miles.

We prefer the NIC analyst-verified position when present, then fall back
through the scatterometers in descending order of reliability.
"""

from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.grid import haversine_km
from polaris.logging_conf import get_logger

log = get_logger(__name__)

DATABASE_URL = "https://www.scp.byu.edu/data/iceberg/consolidated_database_v8.0.zip"
ARCHIVE_NAME = "consolidated_database_v8.0.zip"

# Descending order of positional trust.
SENSOR_PRIORITY = ["nic", "ascat", "seawinds", "qscat", "oscat", "ers", "nscat", "sass"]

NM_TO_KM = 1.852
# A tabular berg physically cannot travel this far in a day; anything larger is
# a mis-association between two different bergs in the tracking database.
MAX_DAILY_DISPLACEMENT_KM = 120.0


class IcebergDataUnavailable(RuntimeError):
    pass


def download(force: bool = False) -> Path:
    """Fetch and cache the consolidated database archive (~4 MB)."""
    out_dir = settings.raw_dir / "icebergs"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / ARCHIVE_NAME

    if dest.exists() and dest.stat().st_size > 100_000 and not force:
        log.info("Iceberg database already cached (%s)", dest.name)
        return dest
    if not settings.allow_network_downloads:
        raise IcebergDataUnavailable("Downloads disabled and no cached archive present.")

    log.info("Downloading BYU/NIC iceberg database ...")
    req = urllib.request.Request(DATABASE_URL, headers={"User-Agent": "POLARIS/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            payload = resp.read()
    except Exception as exc:
        raise IcebergDataUnavailable(f"Could not download the iceberg database: {exc}") from exc
    dest.write_bytes(payload)
    log.info("Saved %s (%.1f MB)", dest.name, len(payload) / 1e6)
    return dest


def _yyyyddd_to_date(token: str) -> date | None:
    token = token.strip()
    if len(token) != 7 or not token.isdigit():
        return None
    year, doy = int(token[:4]), int(token[4:])
    if not (1978 <= year <= 2100) or not (1 <= doy <= 366):
        return None
    try:
        return date(year, 1, 1) + timedelta(days=doy - 1)
    except ValueError:
        return None


def _parse_one(name: str, text: str) -> list[dict]:
    """Parse one iceberg CSV into a list of daily fix dicts."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or "date" not in reader.fieldnames:
        return []
    sensors = [s for s in SENSOR_PRIORITY if f"{s}_1" in reader.fieldnames]

    rows: list[dict] = []
    length_km = width_km = 0.0
    for raw in reader:
        d = _yyyyddd_to_date(raw.get("date", ""))
        if d is None:
            continue

        # Remember the first reported size; later rows often zero it out.
        if length_km == 0.0:
            try:
                l_nm, w_nm = float(raw.get("size_1") or 0), float(raw.get("size_2") or 0)
                if l_nm > 0 and w_nm > 0:
                    length_km, width_km = l_nm * NM_TO_KM, w_nm * NM_TO_KM
            except ValueError:
                pass

        for sensor in sensors:
            try:
                flag = float(raw.get(f"{sensor}_3") or 0)
                lat = float(raw.get(f"{sensor}_1") or 0)
                lon = float(raw.get(f"{sensor}_2") or 0)
            except ValueError:
                continue
            if flag < 1 or (lat == 0.0 and lon == 0.0):
                continue
            if not (-90.0 <= lat <= -35.0) or not (-180.0 <= lon <= 180.0):
                continue
            rows.append({"iceberg_id": name.upper(), "date": d,
                         "lat": lat, "lon": lon, "sensor": sensor})
            break   # highest-priority sensor wins for this day

    for r in rows:
        r["length_km"] = length_km or 20.0
        r["width_km"] = width_km or 10.0
    return rows


def resample_daily(df, max_gap_days: int = 3):
    """Fill short gaps in each track by linear interpolation.

    The scatterometer-derived fixes are near-daily but not complete: a mobile
    berg like D27 has roughly 540 fixes over three years, so a strict
    "21 consecutive observed days" window requirement rejects almost every
    free-drifting iceberg and leaves only the grounded ones, whose positions
    are carried forward and therefore never have gaps. Evaluating on that
    subset would measure nothing except whether a model can predict that a
    stationary object stays put.

    Gaps of up to `max_gap_days` are therefore linearly interpolated. Over
    three days a fast berg moves under 100 km along a smooth, current-dominated
    path, so the interpolation error is small compared with the forecast errors
    being measured. Longer gaps are left as gaps.

    Interpolated rows are flagged `is_interpolated=True` so evaluation can
    insist that the start and the final verified position are real
    observations.
    """
    import pandas as pd

    out = []
    for berg_id, grp in df.groupby("iceberg_id", sort=False):
        grp = grp.sort_values("date").drop_duplicates("date").set_index("date")
        full = pd.date_range(grp.index.min(), grp.index.max(), freq="D").date
        reindexed = grp.reindex(full)
        reindexed["is_interpolated"] = reindexed["lat"].isna()

        # Only bridge runs no longer than max_gap_days.
        gap_id = reindexed["lat"].notna().cumsum()
        run_len = reindexed.groupby(gap_id)["lat"].transform(
            lambda s: s.isna().sum())
        too_long = reindexed["lat"].isna() & (run_len > max_gap_days)

        reindexed["lat"] = reindexed["lat"].interpolate(limit=max_gap_days,
                                                        limit_area="inside")
        reindexed["lon"] = _interpolate_longitude(reindexed["lon"], max_gap_days)
        for col in ("iceberg_id", "length_km", "width_km"):
            reindexed[col] = reindexed[col].ffill().bfill()
        reindexed["sensor"] = reindexed["sensor"].fillna("interpolated")

        reindexed = reindexed[~too_long]
        reindexed = reindexed[reindexed["lat"].notna() & reindexed["lon"].notna()]
        reindexed.index.name = "date"
        out.append(reindexed.reset_index())

    result = pd.concat(out, ignore_index=True)
    n_interp = int(result["is_interpolated"].sum())
    log.info("Resampled to daily: %d rows (%d interpolated, %.1f%%)",
             len(result), n_interp, 100.0 * n_interp / max(len(result), 1))
    return result


def _interpolate_longitude(series, limit: int):
    """Interpolate longitude without tearing at the antimeridian."""
    import pandas as pd

    values = np.array(series.to_numpy(dtype=float), copy=True)
    observed = np.flatnonzero(~np.isnan(values))
    # Unwrap across observed points, interpolate, then re-wrap.
    if observed.size >= 2:
        base = values[observed]
        base_unwrapped = np.degrees(np.unwrap(np.radians(base)))
        values[observed] = base_unwrapped
    filled = pd.Series(values, index=series.index).interpolate(
        limit=limit, limit_area="inside")
    return ((filled + 180.0) % 360.0) - 180.0


def load_tracks(
    archive: Path | None = None,
    start: date | None = None,
    end: date | None = None,
    min_fixes: int = 60,
    names: list[str] | None = None,
    interpolate_gaps: int = 3,
):
    """Load and clean every iceberg track overlapping [start, end].

    Returns a tidy pandas DataFrame with one row per iceberg-day:
    `iceberg_id, date, lat, lon, sensor, length_km, width_km`.

    Cleaning applied, in order:
      1. keep the highest-priority sensor fix per iceberg-day,
      2. drop physically impossible day-to-day jumps (> 120 km/day),
      3. drop icebergs left with fewer than `min_fixes` days in the window.
    """
    import pandas as pd

    archive = archive or download()
    with zipfile.ZipFile(archive) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if names:
            wanted = {n.lower() for n in names}
            members = [m for m in members if Path(m).stem.lower() in wanted]
        records: list[dict] = []
        for member in members:
            try:
                text = zf.read(member).decode("utf-8", "replace")
            except Exception:
                continue
            records.extend(_parse_one(Path(member).stem, text))

    if not records:
        raise IcebergDataUnavailable("No iceberg fixes parsed from the archive.")

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(["iceberg_id", "date"]).drop_duplicates(["iceberg_id", "date"])

    if start is not None:
        df = df[df["date"] >= start]
    if end is not None:
        df = df[df["date"] <= end]
    if df.empty:
        raise IcebergDataUnavailable(f"No iceberg fixes inside {start}..{end}.")

    df = _drop_impossible_jumps(df)
    df["is_interpolated"] = False
    if interpolate_gaps > 0:
        df = resample_daily(df, max_gap_days=interpolate_gaps)
        if start is not None:
            df = df[df["date"] >= start]
        if end is not None:
            df = df[df["date"] <= end]

    counts = df.groupby("iceberg_id")["date"].count()
    keep = counts[counts >= min_fixes].index
    df = df[df["iceberg_id"].isin(keep)].reset_index(drop=True)
    if df.empty:
        raise IcebergDataUnavailable(
            f"No iceberg has >= {min_fixes} fixes inside {start}..{end}."
        )

    log.info("Loaded %d fixes across %d icebergs (%s..%s)",
             len(df), df["iceberg_id"].nunique(), df["date"].min(), df["date"].max())
    return df


def _drop_impossible_jumps(df):
    """Remove fixes implying a speed no tabular iceberg can achieve."""
    import pandas as pd

    kept: list[pd.DataFrame] = []
    for berg, grp in df.groupby("iceberg_id", sort=False):
        grp = grp.sort_values("date").reset_index(drop=True)
        good = np.ones(len(grp), dtype=bool)
        last = 0
        for i in range(1, len(grp)):
            gap_days = max((grp.at[i, "date"] - grp.at[last, "date"]).days, 1)
            dist = float(haversine_km(grp.at[last, "lon"], grp.at[last, "lat"],
                                      grp.at[i, "lon"], grp.at[i, "lat"]))
            if dist / gap_days > MAX_DAILY_DISPLACEMENT_KM:
                good[i] = False
            else:
                last = i
        kept.append(grp[good])
    out = pd.concat(kept, ignore_index=True)
    dropped = len(df) - len(out)
    if dropped:
        log.info("Dropped %d iceberg fixes as physically impossible jumps", dropped)
    return out
