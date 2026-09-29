"""The chance, per leg, that the ice is above the hull's limit when it gets there.

The router plans on the forecast concentration and refuses a leg above the
hull's limit. A leg forecast at 63% for a 65% hull is legal, and the ice
there can still turn out above 65%. This module puts a number on that for
every leg, from the table `polaris.ml.seaice.exceedance` counted on
2021-01..2023-06 forecasts and scored on the test half-year, Jul-Dec 2023.

It reads each leg through `timeaware.arrival_readings`, so the forecast
value, lead day and cell are exactly those the hull-limit check and the
Polar Code use. The table's class is found by `exceedance.class_of`, the
function the fit itself used. Lead 0 is the observed field: a leg read there
is above the limit or it is not. Past the horizon there is no chance to
report.

The table is used only for the sea-ice model version it was fitted for; a
retrained model has no calibration until the fit is run again, and the
result then says so rather than borrowing another model's.
"""

from __future__ import annotations

import json
import threading
from datetime import date
from pathlib import Path

import numpy as np

from polaris.logging_conf import get_logger
from polaris.ml.seaice import exceedance as ex

log = get_logger(__name__)

# Advisory thresholds on the calibrated chance. 0.5 is "more likely than
# not"; 0.2, one in five, is where a navigator would want to be told.
ADVISE_CAUTION = 0.20
ADVISE_WARNING = 0.50

_LOCK = threading.Lock()
_LOADED: dict[str, dict | None] = {}


def _artifact_path(version: str) -> Path:
    from polaris.config import settings
    return settings.artifact_dir / "seaice_convlstm" / version / ex.FILE_NAME


def load(version: str | None) -> dict | None:
    """The fitted table for a sea-ice model version, or None if there is none."""
    if not version:
        return None
    with _LOCK:
        if version in _LOADED:
            return _LOADED[version]
    path = _artifact_path(version)
    table = None
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("sea_ice_model") == version and data.get("chosen") in ex.CANDIDATES:
                table = _prepare(data)
            else:
                log.warning("Ignoring %s: fitted for %s (%s), not %s", path,
                            data.get("sea_ice_model"), data.get("chosen"), version)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("Ignoring unreadable exceedance table %s: %s", path, exc)
    with _LOCK:
        _LOADED[version] = table
    return table


def _prepare(data: dict) -> dict:
    tables = {round(float(k), 2): np.asarray(v, dtype=np.float64)
              for k, v in data["tables"].items()}
    edges = {int(k): tuple(v) for k, v in
             data["classes"]["spread_edges_by_lead"].items()}
    return {**data, "_tables": tables, "_edges": edges}


def chance(calib: dict, limit: float, lead_day: int, f, issued: date,
           spread=None) -> np.ndarray | None:
    """P(observed > limit) for forecast value(s) `f` at `lead_day` (1..7).

    `issued` is the forecast's issue date (its month picks the table);
    `spread` is needed only by a table that uses it. None for a limit, lead
    or input the table lacks.
    """
    table = calib["_tables"].get(round(float(limit), 2))
    if table is None or not 1 <= int(lead_day) <= table.shape[0]:
        return None
    chosen = calib["chosen"]
    if chosen == "month_spread" and spread is None:
        return None
    fb = ex.f_bin(f)
    cls = ex.class_of(chosen, issued.month, spread if chosen == "month_spread" else None,
                      calib["_edges"].get(int(lead_day)), shape=np.shape(fb))
    return table[int(lead_day) - 1][cls, fb]


def route_risk(readings: list[dict], limit: float, calib: dict | None,
               issued: date | None) -> dict:
    """The calibrated chance of ice above `limit` along a route.

    `readings` are `timeaware.arrival_readings` (with `spread` when the table
    needs it) for a forecast issued on `issued`. Reports the worst leg and
    the expected km above the limit: the sum of each leg's chance times its
    length, which needs no assumption about how the legs depend on one
    another.
    """
    base = {"limit": float(limit), "calibrated": False}
    if calib is None or issued is None or round(float(limit), 2) not in calib["_tables"]:
        return {**base, "available": False,
                "reason": "No calibration for this sea-ice model and hull limit."}
    legs, unassessed = [], 0.0
    for r in readings:
        k, sic = r.get("lead_day"), r.get("sic")
        km = float(r.get("distance_km") or 0.0)
        if k is None or sic is None:
            unassessed += km
            continue
        if k == 0:
            p, how = (1.0 if sic > limit + 1e-6 else 0.0), "observed"
        else:
            p = chance(calib, limit, k, np.float32(sic), issued, r.get("spread"))
            if p is None:
                unassessed += km
                continue
            p, how = float(p), "forecast"
        legs.append({"p": p, "km": km, "how": how, "lead_day": int(k),
                     "at_hours": float(r["at_hours"]), "lat": float(r["lat"]),
                     "lon": float(r["lon"]), "sic": float(sic)})
    key = f"{float(limit):.2f}"
    test = calib["test"]["by_limit"].get(key, {})
    out = {**base, "available": True,
           "calibrated": bool(calib["test"]["criteria"]["calibrated"]),
           "method": calib["method"], "table": calib["chosen"],
           "fitted_on": calib["fit"]["period"], "scored_on": calib["test"]["period"],
           "test_skill_vs_yes_no": [row["skill_vs_yes_no"] for row in test.get("leads", [])],
           "test_worst_reliability_gap": test.get("worst_reliability_gap"),
           "expected_km_above": round(sum(g["p"] * g["km"] for g in legs), 1),
           "assessed_km": round(sum(g["km"] for g in legs), 1),
           "unassessed_km": round(unassessed, 1)}
    if not legs:
        return {**out, "worst": None}
    w = max(legs, key=lambda g: (g["p"], -g["at_hours"]))
    out["worst"] = {"p": round(w["p"], 3), "at_hours": round(w["at_hours"], 2),
                    "lead_day": w["lead_day"], "lat": round(w["lat"], 4),
                    "lon": round(w["lon"], 4), "sic": round(w["sic"], 3), "how": w["how"]}
    return out
