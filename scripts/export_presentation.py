"""Export a static data snapshot for the presentation site.

    python -m scripts.export_presentation

Writes `frontend/data/presentation.json`, containing every number the
presentation displays, pulled from the real trained artifacts, the real NSIDC
record and the real iceberg database. Nothing in the output is hand-written.

Why a static snapshot rather than live API calls for everything. The
presentation has to load instantly on a conference wifi connection and has to
survive the API being down during a pitch. So the narrative sections read from
this file, while the genuinely interactive parts (route planning, point
queries) call the live API and degrade gracefully when it is absent.

Provenance is preserved: each block carries a `source` field so the site can
label observed data, model output and counterfactual separately, which is a
hard requirement of the brief.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from polaris.config import settings
from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

OUT_DIR = Path(__file__).resolve().parent.parent / "frontend" / "data"
OUT_FILE = OUT_DIR / "presentation.json"

# Commonwealth Bay, where the Shokalskiy was beset.
INCIDENT_LAT, INCIDENT_LON = -66.87, 144.33
INCIDENT_DATE = date(2013, 12, 24)

def stations() -> list[dict]:
    """The stations named on the site's maps: the gazetteer's own list, so the
    presentation and the console always name the same fourteen places."""
    from polaris.data.gazetteer import STATIONS as GAZETTEER

    return [{"name": p.name, "country": p.country, "lat": p.lat, "lon": p.lon}
            for p in GAZETTEER]


def _f(value, digits: int = 4):
    """JSON-safe float rounding that turns NaN/inf into None."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return round(v, digits)


# ----------------------------------------------------------------- artifacts ---
def load_artifact_metrics() -> dict:
    from polaris.ml import registry

    out: dict = {}
    for kind in ("seaice_convlstm", "drift_hybrid"):
        meta = registry.load_metadata(kind)
        if meta is None:
            log.warning("No artifact for %s", kind)
            continue
        out[kind] = {
            "version": meta.version,
            "trained_at": meta.trained_at,
            "train_rows": meta.train_rows,
            "data_source": meta.data_source,
            "hyperparameters": meta.hyperparameters,
            "metrics": meta.metrics,
            "notes": meta.notes,
        }
    return out


def load_seaice_evaluation() -> dict:
    """Per-lead-day skill table, straight from the evaluation JSON."""
    from polaris.ml import registry

    resolved = registry.resolve("seaice_convlstm")
    if resolved is None:
        return {}
    directory, _ = resolved
    path = directory / "test_evaluation.json"
    if not path.exists():
        log.warning("No test_evaluation.json; run polaris.ml.seaice.evaluate")
        return {}
    results = json.loads(path.read_text(encoding="utf-8"))
    return {
        "n_test_windows": results["n_test_windows"],
        "n_ensemble_members": results["n_ensemble_members"],
        "test_period": results["test_period"],
        "overall": {k: {m: _f(v, 6) for m, v in row.items()}
                    for k, row in results["overall"].items()},
        "per_lead": {k: [{m: _f(v, 6) for m, v in row.items()} for row in rows]
                     for k, rows in results["per_lead"].items()},
        "skill_by_lead": results["skill_by_lead"],
        "skill_vs": results["skill_vs"],
        "ensemble_spread_by_lead": results["mean_ensemble_spread_by_lead"],
    }


# ------------------------------------------------------------------- rasters ---
def encode_field(field: np.ndarray, valid: np.ndarray, stride: int,
                 digits: int = 3) -> list:
    """Downsample a grid to a compact nested list, null outside the mask."""
    sub = field[::stride, ::stride]
    sub_valid = valid[::stride, ::stride]
    return [
        [round(float(v), digits) if m else None for v, m in zip(rv, rm)]
        for rv, rm in zip(sub, sub_valid)
    ]


def hemisphere_snapshots(store, stride: int = 4) -> dict:
    """Observed sea-ice fields at the seasonal extremes, for the globe overlay."""
    picks = {
        "february_minimum": date(2023, 2, 21),
        "june": date(2023, 6, 15),
        "september_maximum": date(2023, 9, 10),
        "december": date(2023, 12, 20),
    }
    out = {"stride": stride, "fields": {}}
    for label, when in picks.items():
        index = store.nearest_index(when)
        out["fields"][label] = {
            "date": store.dates[index].isoformat(),
            "extent_km2": _f(store.extent_km2(index), 1),
            "values": encode_field(store.sic(index), store.valid_mask, stride, 2),
        }
    grid = get_grid()
    lat, lon = grid.lat_lon
    out["ny"] = len(range(0, grid.ny, stride))
    out["nx"] = len(range(0, grid.nx, stride))
    out["grid"] = {
        "crs": "EPSG:3412", "cell_size_m": grid.cell_size_m,
        "x_min": grid.x_min, "y_max": grid.y_max,
        "full_ny": grid.ny, "full_nx": grid.nx,
    }
    out["land_mask"] = encode_field(
        store.land_mask.astype(np.float32),
        np.ones_like(store.land_mask, dtype=bool), stride, 0)
    return out


def daily_extent_series(store) -> list:
    """The full observed extent record: the seasonal cycle, real."""
    rows = []
    for i, when in enumerate(store.dates):
        rows.append({
            "date": when.isoformat(),
            "extent_km2": round(store.extent_km2(i), 0),
        })
    return rows


# ------------------------------------------------------------------ forecast ---
def forecast_demo(service, store) -> dict:
    """One real forecast with its verification, for the 'why AI' timeline."""
    init_index = len(store) - settings.horizon_len - 1
    init_date = store.dates[init_index]
    result = service.forecast(init_date)

    from polaris.ml.seaice.baselines import evaluate_forecast

    truth = np.stack([store.sic(init_index + k)
                      for k in range(1, result.horizon + 1)])
    stride = 4
    leads = []
    for lead in range(1, result.horizon + 1):
        field = result.at_lead(lead)
        spread = result.uncertainty_at_lead(lead)
        leads.append({
            "lead_day": lead,
            "date": result.lead_date(lead).isoformat(),
            "extent_km2": round(
                float(((field > 0.15) & store.valid_mask).sum()) * 625, 0),
            "mean_sic": _f(field[store.valid_mask].mean()),
            "mean_uncertainty": _f(spread[store.valid_mask].mean(), 5),
            "max_uncertainty": _f(spread[store.valid_mask].max(), 5),
            "predicted": encode_field(field, store.valid_mask, stride, 2),
            "observed": encode_field(truth[lead - 1], store.valid_mask, stride, 2),
            "uncertainty": encode_field(spread, store.valid_mask, stride, 3),
        })

    return {
        "init_date": result.init_date.isoformat(),
        "horizon_days": result.horizon,
        "n_members": result.n_members,
        "model_version": result.model_version,
        "data_source": result.data_source.value,
        "stride": stride,
        "observed_at_init": encode_field(store.sic(init_index),
                                         store.valid_mask, stride, 2),
        "leads": leads,
        "verification": {
            name: {k: _f(v, 6) for k, v in evaluate_forecast(
                field, truth, store.valid_mask).items()}
            for name, field in (
                [("model", result.sic)] + list(result.baselines.items()))
        },
    }


# ------------------------------------------------------------------ icebergs ---
def iceberg_tracks(max_tracks: int = 28) -> dict:
    """Real observed tracks, split into movers and grounded bergs."""
    import pandas as pd

    path = settings.export_dir / "iceberg_observed_tracks.csv"
    if not path.exists():
        log.warning("No iceberg_observed_tracks.csv; run scripts.export_csv")
        return {}
    df = pd.read_csv(path, parse_dates=["date"])

    summary = []
    for berg_id, grp in df.groupby("iceberg_id"):
        grp = grp.sort_values("date")
        travel = float(haversine_km(grp.lon.iloc[0], grp.lat.iloc[0],
                                    grp.lon.iloc[-1], grp.lat.iloc[-1]))
        path_km = float(np.sum(haversine_km(
            grp.lon.values[:-1], grp.lat.values[:-1],
            grp.lon.values[1:], grp.lat.values[1:]))) if len(grp) > 1 else 0.0
        summary.append({
            "iceberg_id": berg_id,
            "n_fixes": len(grp),
            "net_travel_km": round(travel, 1),
            "path_length_km": round(path_km, 1),
            "length_km": _f(grp.length_km.iloc[0], 1),
            "width_km": _f(grp.width_km.iloc[0], 1),
            "draft_m": _f(grp.draft_m.iloc[0], 1),
            "is_grounded": bool(travel < 25.0),
        })
    summary.sort(key=lambda r: r["net_travel_km"], reverse=True)

    # Keep the biggest movers plus the notable grounded bergs, including B09B,
    # which is the berg that closed Commonwealth Bay.
    movers = [r["iceberg_id"] for r in summary if not r["is_grounded"]][:max_tracks - 6]
    notable_grounded = ["B09B", "C15", "UK324", "D15A", "C32", "D23"]
    keep = list(dict.fromkeys(movers + notable_grounded))

    tracks = {}
    for berg_id in keep:
        grp = df[df.iceberg_id == berg_id].sort_values("date")
        if grp.empty:
            continue
        step = max(1, len(grp) // 220)
        sampled = grp.iloc[::step]
        tracks[berg_id] = {
            "dates": [d.date().isoformat() for d in sampled.date],
            "lat": [round(float(v), 3) for v in sampled.lat],
            "lon": [round(float(v), 3) for v in sampled.lon],
        }

    return {
        "n_icebergs_total": int(df.iceberg_id.nunique()),
        "n_fixes_total": int(len(df)),
        "date_range": [df.date.min().date().isoformat(),
                       df.date.max().date().isoformat()],
        "summary": summary,
        "tracks": tracks,
    }


def drift_demo(service) -> dict:
    """A real hybrid-vs-physics forecast for one genuinely drifting berg."""
    from sqlalchemy import select

    from polaris.db.base import session_scope
    from polaris.db.models import Iceberg

    with session_scope() as db:
        ids = db.scalars(
            select(Iceberg.iceberg_id).where(Iceberg.is_active.is_(True))).all()

    best = None
    for berg_id in ids:
        try:
            track = service.predict_iceberg_track(berg_id, horizon_days=7)
        except (KeyError, ValueError):
            continue
        moved = float(haversine_km(
            track["anchor"]["lon"], track["anchor"]["lat"],
            track["predictions"][-1]["lon"], track["predictions"][-1]["lat"]))
        if best is None or moved > best[0]:
            best = (moved, track)
    if best is None:
        return {}

    moved, track = best
    return {
        "iceberg_id": track["iceberg_id"],
        "geometry": track["geometry"],
        "anchor": track["anchor"],
        "method": track["method"],
        "model_version": track["model_version"],
        "predicted_travel_km": round(moved, 1),
        "predictions": track["predictions"],
    }


# ---------------------------------------------------------------- Shokalskiy ---
def shokalskiy_case(service) -> dict:
    """The full replay: real ice, reconstructed track, model warnings."""
    from polaris.data.preprocess import MasterStore
    from polaris.services import replay as replay_service

    result = replay_service.run_replay(service)
    replay_store = MasterStore(settings.data_dir / "processed_replay")
    grid = get_grid()

    # Crop a window around Commonwealth Bay for the animated regional map.
    row0, col0 = (int(v) for v in grid.lonlat_to_rowcol(INCIDENT_LON, INCIDENT_LAT))
    half = 34
    r0, r1 = max(row0 - half, 0), min(row0 + half, grid.ny)
    c0, c1 = max(col0 - half, 0), min(col0 + half, grid.nx)

    lat, lon = grid.lat_lon
    region = {
        "row0": r0, "row1": r1, "col0": c0, "col1": c1,
        "ny": r1 - r0, "nx": c1 - c0,
        "lat": [[round(float(v), 4) for v in row] for row in lat[r0:r1, c0:c1]],
        "lon": [[round(float(v), 4) for v in row] for row in lon[r0:r1, c0:c1]],
        "land": [[int(v) for v in row] for row in replay_store.land_mask[r0:r1, c0:c1]],
    }

    frames = []
    warned_dates = []
    for frame in result["frames"]:
        index = replay_store.index_of(frame.when)
        entry = {
            "date": frame.when.isoformat(),
            "lat": _f(frame.lat, 4), "lon": _f(frame.lon, 4),
            "sic_at_vessel": _f(frame.sic_at_vessel, 3),
            "local_mean_sic": _f(frame.local_mean_sic, 3),
            "would_have_warned": bool(frame.would_have_warned),
            "note": frame.note,
            "advisories": [
                {"code": a["code"], "severity": a["severity"], "title": a["title"],
                 "message": a["message"], "evidence": a["evidence"]}
                for a in frame.advisories
            ],
        }
        if index is not None:
            entry["sic_field"] = [
                [round(float(v), 2) for v in row]
                for row in replay_store.sic(index)[r0:r1, c0:c1]
            ]
            # Surface wind, thinned, for the vector overlay.
            u = replay_store.forcing("u10", index)[r0:r1, c0:c1]
            v = replay_store.forcing("v10", index)[r0:r1, c0:c1]
            entry["wind"] = {
                "step": 6,
                "u": [[round(float(x), 1) for x in row] for row in u[::6, ::6]],
                "v": [[round(float(x), 1) for x in row] for row in v[::6, ::6]],
            }
        if frame.would_have_warned:
            warned_dates.append(frame.when.isoformat())
        frames.append(entry)

    # B09B: the grounded berg that turned Commonwealth Bay into fast ice. We
    # track it in the main window; report what our own registry says about it.
    b09b = None
    tracks_path = settings.export_dir / "iceberg_observed_tracks.csv"
    if tracks_path.exists():
        import pandas as pd

        df = pd.read_csv(tracks_path, parse_dates=["date"])
        grp = df[df.iceberg_id == "B09B"].sort_values("date")
        if not grp.empty:
            travel = float(haversine_km(grp.lon.iloc[0], grp.lat.iloc[0],
                                        grp.lon.iloc[-1], grp.lat.iloc[-1]))
            b09b = {
                "iceberg_id": "B09B",
                "n_fixes": len(grp),
                "length_km": _f(grp.length_km.iloc[0], 1),
                "width_km": _f(grp.width_km.iloc[0], 1),
                "draft_m": _f(grp.draft_m.iloc[0], 1),
                "mean_lat": _f(grp.lat.mean(), 3),
                "mean_lon": _f(grp.lon.mean(), 3),
                "net_travel_km_over_window": round(travel, 1),
                "observation_window": [grp.date.min().date().isoformat(),
                                       grp.date.max().date().isoformat()],
                "classified_grounded": bool(travel < 25.0),
            }

    return {
        "scenario_id": result["scenario_id"],
        "title": result["title"],
        "vessel_name": result["vessel_name"],
        "incident_date": result["incident_date"].isoformat(),
        "incident_lat": result["incident_lat"],
        "incident_lon": result["incident_lon"],
        "first_warning_date": (result["first_warning_date"].isoformat()
                               if result["first_warning_date"] else None),
        "days_of_warning": result["days_of_warning"],
        "warned_dates": warned_dates,
        "citation": result["citation"],
        "sea_ice_source": result["store_source"],
        "track_is_reconstructed": True,
        "region": region,
        "frames": frames,
        "b09b": b09b,
    }



# --------------------------------------------------- posterior & calibration ---
def posterior_demo(service, iceberg_id: str | None = None) -> dict:
    """Bayesian position posterior for one berg: the uncertainty the UI draws.

    The deterministic track gives a single `uncertainty_km`. This gives the
    actual distribution, as a 50% and 90% credible radius per lead day, which
    is what an operator needs in order to decide how wide to give a berg.
    """
    from polaris.ml import registry

    target = iceberg_id
    if target is None:
        resolved = registry.resolve("drift_hybrid")
        target = "D28"
    try:
        post = service.iceberg_posterior(target)
    except Exception as exc:  # pragma: no cover - export must not die on this
        log.warning("Posterior demo unavailable for %s: %s", target, exc)
        return {}

    # The circles the product draws: the conformal correction widens a
    # moving berg's 90% circle (routing.conflicts.radii_with_conformal). The
    # filter's own radius is kept beside it.
    from datetime import date as _date

    from polaris.routing.conflicts import (
        _conformal_for, monotone_r90, radii_with_conformal, regime_p_free,
    )

    anchor = (post.get("anchor") or {}).get("date")
    p_free = regime_p_free(service, target, _date.fromisoformat(anchor[:10])) if anchor else None
    rows = monotone_r90(radii_with_conformal(post.get("posterior", []), p_free,
                                             _conformal_for(service)))
    return {
        "iceberg_id": post.get("iceberg_id", target),
        "p_free": None if p_free is None else round(p_free, 3),
        "radii": ("r90 widened by the conformal factor for a moving berg and kept "
                  "from shrinking between days, as the console draws it"),
        "start_date": post.get("start_date"),
        "n_particles": post.get("n_particles"),
        "assimilated": post.get("assimilated"),
        "method": post.get("method", "sequential Monte Carlo"),
        "series": [
            {"lead_day": r["lead_day"], "date": r["date"],
             "lat": _f(r["mean_lat"], 4), "lon": _f(r["mean_lon"], 4),
             "r50_km": _f(r["r50_km"], 2), "r90_km": _f(r["r90_km"], 2),
             "r90_raw_km": _f(r.get("r90_raw_km"), 2),
             "n_effective": _f(r.get("n_effective"), 1),
             "assimilated_observation": bool(r.get("assimilated_observation")),
             }
            for r in rows
        ],
    }


def conformal_calibration() -> dict:
    """Do the credible radii mean what they say? Measured, both regimes.

    `empirical` is the share of held-out truths that actually fell inside the
    nominal radius. A well-calibrated 90% radius contains 90% of them. The
    raw filter is over-confident on mobile bergs and badly over-covered on
    grounded ones, which is why the conformal step is stratified by regime.
    """
    by_mob = _read_csv_rows("posterior_calibration_by_mobility.csv")
    coverage = _read_csv_rows("posterior_conformal_coverage.csv")
    sharpness = _read_csv_rows("posterior_sharpness_by_lead.csv")

    def num(row, *keys):
        out = {}
        for k in keys:
            v = row.get(k)
            if v in (None, ""):
                out[k] = None
            else:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
        return out

    return {
        "by_mobility": [
            {**num(r, "nominal", "empirical", "mean_radius_km"),
             "subset": r.get("subset"),
             "n": int(float(r["n"])) if r.get("n") else None}
            for r in by_mob
        ],
        "conformal_coverage": [
            {**num(r, "nominal", "empirical_raw", "empirical_conformal", "factor"),
             "regime": r.get("regime"),
             "n_verify": int(float(r["n_verify"])) if r.get("n_verify") else None}
            for r in coverage
        ],
        "sharpness_by_lead": [
            {**num(r, *[k for k in r.keys() if k != "regime"]),
             "regime": r.get("regime")}
            for r in sharpness
        ],
        "note": ("Empirical coverage is measured on held-out windows. The raw "
                 "particle filter is over-confident for mobile bergs and "
                 "over-covered for grounded ones, so the conformal step is "
                 "fitted per regime rather than pooled."),
    }


def besetment_demo(service) -> dict:
    """Besetment-condition probability through the Shokalskiy window.

    Three sites on the same days: the incident position, a pack location well
    to the west, and an open-ocean control. The control is the point of the
    exercise. A risk index that lights up everywhere is not a risk index, so
    the flat open-ocean trace is what makes the climbing incident trace mean
    something.
    """
    rows = _read_csv_rows("besetment_shokalskiy_replay.csv")
    if not rows:
        return {}

    sites: dict[str, list] = {}
    for r in rows:
        site = r.get("site", "unknown")
        sites.setdefault(site, []).append({
            "init_date": r.get("init_date"),
            "valid_date": r.get("valid_date"),
            "days_to_incident": int(float(r["days_to_incident"]))
            if r.get("days_to_incident") not in (None, "") else None,
            "probability": _f(r.get("probability")),
            "ci90": [_f(r.get("ci90_lo")), _f(r.get("ci90_hi"))],
            "members_tripped": int(float(r["members_tripped"]))
            if r.get("members_tripped") not in (None, "") else None,
            "sic_at_vessel": _f(r.get("sic_at_vessel")),
            "local_mean_sic": _f(r.get("local_mean_sic")),
            "open_fraction": _f(r.get("open_fraction")),
            "compaction_ratio": _f(r.get("compaction_ratio")),
            "compacting": str(r.get("compacting", "")).lower() == "true",
        })
    for v in sites.values():
        v.sort(key=lambda x: (x["days_to_incident"] is None,
                              -(x["days_to_incident"] or 0)))

    def mean_p(site):
        vals = [x["probability"] for x in sites.get(site, [])
                if x["probability"] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "sites": sites,
        "incident_site_mean": mean_p("incident"),
        "control_site_mean": mean_p("open-ocean"),
        "quantity": "P(besetment conditions)",
        "not_a_claim_about": "the probability that a vessel is beset",
        "note": ("Probability that the ice state satisfies the entrapment "
                 "criterion under forecast uncertainty. Only one labelled "
                 "besetment event exists, so no ship-outcome frequency can be "
                 "estimated. The open-ocean control shows the index is "
                 "discriminating rather than uniformly alarmed."),
    }


def _read_csv_rows(name: str) -> list[dict]:
    """Read one exports/*.csv into dicts. Missing file is not fatal."""
    import csv as _csv

    path = Path(__file__).resolve().parent.parent / "exports" / name
    if not path.exists():
        log.warning("Export %s not found; skipping.", name)
        return []
    with path.open(encoding="utf-8") as fh:
        return list(_csv.DictReader(fh))


# ---------------------------------------------------------------- provenance ---
def provenance_block(store) -> list[dict]:
    """Which input layers are real and which are labelled stand-ins.

    The frontend badges this rather than asserting "all data is real" in
    prose. One source of truth, so the page cannot drift out of step with
    what the pipeline actually loaded.
    """
    from polaris.ml.drift.physics import current_source
    from polaris.ml.meop import bias as _bias

    meop = _bias.load_summary() or {}
    try:
        currents = str(current_source())
    except Exception:
        currents = "unknown"

    return [
        {"layer": "Sea-ice concentration", "source": "NSIDC-0051 v2, 25 km daily",
         "status": "real" if store.sic_source.value == "observed" else "synthetic",
         "detail": f"{len(store)} days, {store.dates[0]} to {store.dates[-1]}"},
        {"layer": "Atmospheric forcing", "source": "ERA5 reanalysis",
         "status": "real" if store.forcing_source.value == "observed" else "synthetic",
         "detail": "10 m wind, 2 m temperature, mean sea-level pressure"},
        {"layer": "Ocean currents", "source": currents,
         "status": "real" if "oras" in currents.lower() else "parametric",
         "detail": "Drives the iceberg drift physics term"},
        {"layer": "Iceberg tracks", "source": "BYU/NIC Antarctic Iceberg Tracking Database",
         "status": "real", "detail": "Analyst-verified positions preferred"},
        {"layer": "Under-ice ocean profiles", "source": "MEOP seal-borne CTD",
         "status": "real" if meop.get("data_source") == "observed" else "stand-in",
         "detail": meop.get("caveat", "Sparse bias-correction layer")},
    ]

# ------------------------------------------------------------------- routing ---
def route_examples(service, store) -> dict:
    """Real planned routes at two seasonal extremes, for the digital-twin view."""
    from polaris.routing.alternatives import compare, plan_routes
    from polaris.routing.scoring import risk_band
    from polaris.routing.vessels import DEMO_VESSELS, VesselProfile

    voyages = [
        {"key": "prydz_summer", "label": "Gateway 60 S to Bharati approach",
         "origin": (76.0, -60.0), "destination": (76.3, -68.9),
         "when": date(2023, 12, 20)},
        {"key": "prydz_winter", "label": "Gateway 58 S to Prydz Bay, winter pack",
         "origin": (76.0, -58.0), "destination": (76.3, -67.5),
         "when": date(2023, 9, 15)},
        {"key": "weddell_haul", "label": "Weddell Sea to Prydz Bay long haul",
         "origin": (-20.0, -62.0), "destination": (80.0, -64.0),
         "when": date(2023, 9, 15)},
    ]

    out: dict = {}
    for voyage in voyages:
        index = store.index_of(voyage["when"])
        if index is None:
            continue
        sic = store.sic(index)
        try:
            bergs = service.iceberg_positions_on(store.dates[index])
        except Exception:
            bergs = []
        berg_xy = [(b["lon"], b["lat"]) for b in bergs]

        per_vessel = {}
        for spec in DEMO_VESSELS:
            vessel = VesselProfile(
                ship_id=spec["ship_id"], name=spec["name"],
                ice_class=spec["ice_class"], length_m=spec["length_m"],
                draft_m=spec["draft_m"],
                service_speed_kn=spec["service_speed_kn"],
                base_fuel_tph=spec["base_fuel_tph"], flag=spec.get("flag"))
            try:
                options = plan_routes(sic, store.land_mask, store.valid_mask,
                                      vessel, voyage["origin"],
                                      voyage["destination"],
                                      berg_positions=berg_xy)
            except Exception as exc:
                per_vessel[spec["ship_id"]] = {
                    "name": vessel.name, "ice_class": vessel.ice_class.value,
                    "routable": False, "reason": str(exc)[:180],
                }
                continue
            per_vessel[spec["ship_id"]] = {
                "name": vessel.name, "ice_class": vessel.ice_class.value,
                "max_sic": vessel.max_sic, "routable": True,
                "comparison": compare(options),
                "options": [{
                    "profile": o.profile,
                    "waypoints": o.waypoints,
                    "distance_km": _f(o.score.distance_km, 1),
                    "duration_hours": _f(o.score.duration_hours, 1),
                    "fuel_tonnes": _f(o.score.fuel_tonnes, 2),
                    "risk_score": _f(o.score.risk_score, 1),
                    "risk_band": risk_band(o.score.risk_score),
                    "max_sic": _f(o.score.max_sic, 3),
                    "mean_sic": _f(o.score.mean_sic, 3),
                    "heavy_ice_km": _f(o.score.heavy_ice_km, 1),
                    "closest_iceberg_km": _f(o.score.closest_iceberg_km, 1),
                    "mean_speed_kn": _f(o.score.mean_speed_kn, 2),
                    "risk_breakdown": {k: _f(v, 1)
                                       for k, v in o.score.risk_breakdown.items()},
                } for o in options],
            }
        out[voyage["key"]] = {
            "label": voyage["label"],
            "date": store.dates[index].isoformat(),
            "origin": voyage["origin"], "destination": voyage["destination"],
            "n_icebergs": len(berg_xy),
            "icebergs": [{"id": b["iceberg_id"], "lat": _f(b["lat"], 3),
                          "lon": _f(b["lon"], 3),
                          "uncertainty_km": _f(b["uncertainty_km"], 1)}
                         for b in bergs],
            "vessels": per_vessel,
        }
    return out


def fuel_study_block() -> dict:
    """The fuel study's headline numbers, read from what `scripts.fuel_study`
    wrote to exports/, so the site quotes the study rather than restating it.

    Savings are against the CONVENTIONAL passage: planned on the 2021-2023
    day-of-year climatology, then sailed through the ice that actually
    occurred. Legs where that passage crossed ice above the hull's limit are
    excluded from the savings, because their true cost is escort or delay,
    not fuel, and are counted separately as the safety result.
    """
    import csv

    exports = Path(__file__).resolve().parent.parent / "exports"
    legs_path = exports / "fuel_study_legs.csv"
    sev_path = exports / "fuel_study_by_severity.csv"
    if not legs_path.exists() or not sev_path.exists():
        return {}
    with legs_path.open(encoding="utf-8") as fh:
        legs = list(csv.DictReader(fh))
    with sev_path.open(encoding="utf-8") as fh:
        by_severity = [{k: (v if k == "severity" else float(v)) for k, v in row.items()}
                       for row in csv.DictReader(fh)]
    from polaris.routing.vessels import ICE_CLASS_LIMITS

    routable = [r for r in legs if r["routable"] == "True"]
    limits = {k.value: float(v) for k, v in ICE_CLASS_LIMITS.items()}
    polaris_over = sum(1 for r in routable
                       if float(r["polaris_max_sic"] or 0) > limits.get(r["ice_class"], 1) + 1e-9)
    return {
        "baseline": "climatology-planned passage sailed through the observed ice",
        "n_cases": len(legs),
        "n_routable": len(routable),
        "n_refused": len(legs) - len(routable),
        "conventional_over_class_limit": sum(
            1 for r in routable if r["beset_cells_on_clim_track"] not in ("", "0")),
        "polaris_over_class_limit": polaris_over,
        "by_severity": by_severity,
        "source": "exports/fuel_study_by_severity.csv, exports/fuel_study_legs.csv "
                  "(python -m scripts.fuel_study)",
    }


def ice_risk_block() -> dict:
    """How the chance of ice above the hull's limit was fitted and scored.

    Read from the table the API serves (`polaris.ml.seaice.exceedance`), so
    the page quotes the artifact rather than a copy of it.
    """
    from polaris.ml import registry
    from polaris.ml.seaice.exceedance import FILE_NAME

    resolved = registry.resolve("seaice_convlstm")
    if resolved is None or not (resolved[0] / FILE_NAME).exists():
        return {}
    d = json.loads((resolved[0] / FILE_NAME).read_text(encoding="utf-8"))
    test = d["test"]
    by = test["by_limit"]
    first = d.get("first_fit") or {}
    skills = [row["skill_vs_yes_no"] for v in by.values() for row in v["leads"]]
    near = [row["near_limit"]["skill_vs_yes_no"] for v in by.values() for row in v["leads"]]
    return {
        "table": d["chosen"],
        "fit_period": d["fit"]["period"],
        "includes_training_years": d["fit"].get("includes_training_years"),
        "test_period": test["period"],
        "test_windows": test["windows"],
        "calibrated": test["criteria"]["calibrated"],
        "worst_gap": test["criteria"]["worst_reliability_gap"],
        "gap_by_limit": {k: v["worst_reliability_gap"] for k, v in by.items()},
        "skill_vs_yes_no_range": [min(skills), max(skills)],
        "near_limit_skill_range": [min(near), max(near)],
        "worst_gap_by_month": {m: max(x["worst_reliability_gap"] for x in v.values())
                               for m, v in test["by_month"].items()},
        "in_sample_worst_gap": (d["fit"].get("in_sample_check") or {})
        .get("criteria", {}).get("worst_reliability_gap"),
        "first_fit": {
            "fit_period": first.get("fit_period"),
            "worst_gap": (first.get("test_criteria") or {}).get("worst_reliability_gap"),
            "calibrated": (first.get("test_criteria") or {}).get("calibrated"),
            "worst_gap_by_month": {m: max(v.values()) for m, v in
                                   (first.get("test_worst_gap_by_month") or {}).items()},
        },
        "reliability_065": by.get("0.65", {}).get("reliability", []),
        "source": f"{resolved[0].name}/{FILE_NAME} (python -m polaris.ml.seaice.exceedance)",
    }


def decision_backtest_block() -> dict:
    """The decision-layer backtest's summary, from scripts.backtest_decisions."""
    path = Path(__file__).resolve().parent.parent / "exports" / "decision_backtest.json"
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    return {"summary": d["summary"], "departures": d["departures"], "legs": d["legs"],
            "vessels": d["vessels"], "check_hours": d["check_hours"],
            "source": "exports/decision_backtest.json (python -m scripts.backtest_decisions)"}


def vessel_performance() -> list:
    from polaris.routing.vessels import DEMO_VESSELS, VesselProfile, performance_table

    rows = []
    for spec in DEMO_VESSELS:
        vessel = VesselProfile(
            ship_id=spec["ship_id"], name=spec["name"], ice_class=spec["ice_class"],
            length_m=spec["length_m"], draft_m=spec["draft_m"],
            service_speed_kn=spec["service_speed_kn"],
            base_fuel_tph=spec["base_fuel_tph"], flag=spec.get("flag"))
        rows.append({
            "ship_id": vessel.ship_id, "name": vessel.name,
            "flag": vessel.flag, "ice_class": vessel.ice_class.value,
            "max_sic": vessel.max_sic,
            "service_speed_kn": vessel.service_speed_kn,
            "length_m": vessel.length_m, "draft_m": vessel.draft_m,
            "notes": spec.get("notes"),
            "curve": performance_table(vessel),
        })
    return rows


# ---------------------------------------------------------------------- main ---
def build() -> dict:
    from polaris.data.preprocess import MasterStore
    from polaris.ml.drift.physics import wind_factor_table
    from polaris.ml.meop import bias
    from polaris.routing.ice_cost import WEIGHT_PROFILES
    from polaris.routing.scoring import RISK_WEIGHTS
    from polaris.routing.vessels import ICE_CLASS_LIMITS
    from polaris.services.inference import get_inference_service

    service = get_inference_service()
    store = MasterStore()

    log.info("Collecting artifact metrics ...")
    artifacts = load_artifact_metrics()
    seaice_eval = load_seaice_evaluation()

    log.info("Encoding hemisphere snapshots ...")
    snapshots = hemisphere_snapshots(store)

    log.info("Building the forecast demo ...")
    forecast = forecast_demo(service, store)

    log.info("Loading iceberg tracks ...")
    bergs = iceberg_tracks()

    log.info("Building the drift demo ...")
    drift = drift_demo(service)

    log.info("Running the Shokalskiy replay ...")
    shokalskiy = shokalskiy_case(service)

    log.info("Planning demo routes ...")
    routes = route_examples(service, store)

    log.info("Building the position posterior demo ...")
    posterior = posterior_demo(service)

    log.info("Reading conformal calibration ...")
    calibration = conformal_calibration()

    log.info("Reading the besetment replay ...")
    besetment = besetment_demo(service)

    log.info("Reading drift feature importance ...")
    from polaris.ml import registry

    importance = []
    resolved = registry.resolve("drift_hybrid")
    if resolved:
        path = resolved[0] / "feature_importance.json"
        if path.exists():
            importance = json.loads(path.read_text(encoding="utf-8"))[:14]

    payload = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "store": {
            "n_days": len(store),
            "start": store.dates[0].isoformat(),
            "end": store.dates[-1].isoformat(),
            "sic_source": store.sic_source.value,
            "forcing_source": store.forcing_source.value,
            "valid_cells": int(store.valid_mask.sum()),
            "land_cells": int(store.land_mask.sum()),
            "total_cells": int(store.valid_mask.size),
            "splits": {
                "train": [settings.train_start.isoformat(), settings.train_end.isoformat()],
                "val": [settings.val_start.isoformat(), settings.val_end.isoformat()],
                "test": [settings.test_start.isoformat(), settings.test_end.isoformat()],
            },
        },
        "artifacts": artifacts,
        "seaice_evaluation": seaice_eval,
        "hemisphere": snapshots,
        "extent_series": daily_extent_series(store),
        "forecast_demo": forecast,
        "icebergs": bergs,
        "drift_demo": drift,
        "drift_feature_importance": importance,
        "shokalskiy": shokalskiy,
        "posterior_demo": posterior,
        "calibration": calibration,
        "besetment": besetment,
        "routes": routes,
        "fuel_study": fuel_study_block(),
        "ice_risk": ice_risk_block(),
        "decision_backtest": decision_backtest_block(),
        "vessels": vessel_performance(),
        "config": {
            "ice_class_limits": {k.value: v for k, v in ICE_CLASS_LIMITS.items()},
            "routing_profiles": WEIGHT_PROFILES,
            "risk_weights": RISK_WEIGHTS,
            "wind_factor_table": wind_factor_table(),
            "horizon_days": settings.horizon_len,
            "history_days": settings.history_len,
        },
        "meop": bias.load_summary() or {},
        "provenance": provenance_block(store),
        "stations": stations(),
    }
    return payload


# Blocks that can be rebuilt on their own, without re-running the models.
REFRESHABLE = ("routes", "vessels", "stations", "fuel_study", "ice_risk",
               "decision_backtest", "calibration", "posterior_demo")


def refresh(blocks: list[str]) -> dict:
    """Rebuild only `blocks` in the existing snapshot.

    For when the fleet or the gazetteer changes: the demo routes, the vessel
    table and the station list follow the code, while the model metrics,
    forecasts and replays are left exactly as they were exported.
    """
    unknown = sorted(set(blocks) - set(REFRESHABLE))
    if unknown:
        raise SystemExit(f"Cannot refresh {unknown}; refreshable: {list(REFRESHABLE)}")
    payload = json.loads(OUT_FILE.read_text(encoding="utf-8"))
    if "routes" in blocks:
        from polaris.data.preprocess import MasterStore
        from polaris.services.inference import get_inference_service

        log.info("Planning demo routes ...")
        payload["routes"] = route_examples(get_inference_service(), MasterStore())
    if "vessels" in blocks:
        payload["vessels"] = vessel_performance()
    if "stations" in blocks:
        payload["stations"] = stations()
    if "fuel_study" in blocks:
        payload["fuel_study"] = fuel_study_block()
    if "ice_risk" in blocks:
        payload["ice_risk"] = ice_risk_block()
    if "decision_backtest" in blocks:
        payload["decision_backtest"] = decision_backtest_block()
    if "calibration" in blocks:
        payload["calibration"] = conformal_calibration()
    if "posterior_demo" in blocks:
        from polaris.services.inference import get_inference_service
        payload["posterior_demo"] = posterior_demo(get_inference_service())
    return payload


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="",
                        help="comma-separated blocks to rebuild in the existing "
                             f"snapshot, from {', '.join(REFRESHABLE)}")
    args = parser.parse_args(argv)
    setup_logging(settings.log_level)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    only = [b.strip() for b in args.only.split(",") if b.strip()]
    payload = refresh(only) if only else build()
    OUT_FILE.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_mb = OUT_FILE.stat().st_size / 1e6
    log.info("Wrote %s (%.2f MB)", OUT_FILE, size_mb)
    if size_mb > 12:
        log.warning("Snapshot is large (%.1f MB); consider a coarser stride.", size_mb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
