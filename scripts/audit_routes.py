"""Hammer the live route engine with a vessel x leg x date matrix and check
every route it returns against invariants that must hold for ANY route.

This is not a demo-scenario search (that is `find_demo_scenarios`). It asks,
for every option the API presents, whether the claim the console will make
about it is actually true:

  * it starts where it was asked to and ends where it was asked to,
  * it is continuous - no teleports, no segment longer than one diagonal cell,
  * its reported distance, time and fuel are the sums of its own segments,
  * each segment's distance is the geodesic distance between its endpoints,
  * each segment's speed is what the vessel model says for that ice,
  * it never touches land,
  * unless it is labelled ADVISORY, it never enters ice above the hull's
    rated limit - the hard constraint the whole console rests on,
  * every number in it is finite,
  * the speed-weighted profile is not slower than the others, which is the
    one ordering the objective actually guarantees,
  * the same request returns the same route,
  * a hull rated for heavier ice is never refused a passage a lighter hull
    was given.

Needs the API:  python -m scripts.serve
Then:           python -m scripts.audit_routes [--quick]

Writes exports/route_audit.json and prints a summary. Exit status is the
number of distinct invariants violated, so it can gate a commit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from itertools import product
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "exports" / "route_audit.json"
API = "http://127.0.0.1:8000/api/v1"

LEGS = [
    ("PORT-CPT", "STN-BHA"), ("PORT-CPT", "STN-MAI"), ("PORT-HBA", "STN-DAV"),
    ("PORT-HBA", "STN-CAS"), ("PORT-USH", "STN-ROT"), ("PORT-USH", "STN-ESP"),
    ("PORT-LYT", "STN-MCM"), ("STN-MCM", "STN-JBG"),
]
QUICK_LEGS = LEGS[:4]
DATES = ["2023-01-15", "2023-03-15", "2023-09-15", "2023-12-15"]
QUICK_DATES = ["2023-01-15", "2023-09-15"]

MAX_STEP_KM = 40.0          # a diagonal 25 km cell is ~35.4 km, ~36.3 at the pole
ENDPOINT_KM = 40.0          # the path starts and ends on the requested cell
REL_TOL = 0.005


def _post(path: str, body: dict, timeout: float = 600.0) -> tuple[int, dict]:
    req = urllib.request.Request(API + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}


def _get(path: str) -> dict:
    with urllib.request.urlopen(API + path, timeout=120) as r:
        return json.load(r)


def haversine_km(lon1, lat1, lon2, lat2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def _finite(obj) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_finite(v) for v in obj)
    return True


def speed_factor(sic: float, max_sic: float, resilience: float) -> float:
    ratio = min(max(sic / max(max_sic, 1e-6), 0.0), 1.0)
    return min(max(1.0 - 0.75 * ratio ** resilience, 0.25), 1.0)


RESILIENCE = {"PC3": 1.25, "PC5": 1.45, "PC7": 1.65, "1A_SUPER": 1.80,
              "1A": 2.00, "NONE": 2.50}


def check_option(opt: dict, vessel: dict, origin: dict, dest: dict,
                 land_at) -> list[str]:
    """Every invariant one route option violates."""
    bad: list[str] = []
    segs = opt.get("segments") or []
    advisory = opt["profile"] == "ADVISORY"

    if not _finite(opt):
        bad.append("non_finite_value")
    if len(segs) < 1:
        return bad + ["no_segments"]

    first, last = segs[0], segs[-1]
    if haversine_km(origin["lon"], origin["lat"],
                    first["from_lon"], first["from_lat"]) > ENDPOINT_KM:
        bad.append("does_not_start_at_origin")
    if haversine_km(dest["lon"], dest["lat"],
                    last["to_lon"], last["to_lat"]) > ENDPOINT_KM:
        bad.append("does_not_end_at_destination")

    max_sic = float(vessel["max_sic"])
    svc = float(vessel["service_speed_kn"])
    res = RESILIENCE.get(vessel["ice_class"], 1.5)
    tot_d = tot_h = tot_f = 0.0
    for i, s in enumerate(segs):
        if i and (s["from_lat"], s["from_lon"]) != (segs[i - 1]["to_lat"],
                                                    segs[i - 1]["to_lon"]):
            bad.append("discontinuous_track")
        d = haversine_km(s["from_lon"], s["from_lat"], s["to_lon"], s["to_lat"])
        if d > MAX_STEP_KM:
            bad.append("teleport_step")
        if abs(d - s["distance_km"]) > max(0.05, 0.002 * d):
            bad.append("segment_distance_not_geodesic")
        if not advisory and s["sic"] > max_sic + 1e-6:
            bad.append("enters_ice_above_hull_limit")
        if s["distance_km"] > 0:
            expect = svc * speed_factor(min(s["sic"], max_sic), max_sic, res)
            if abs(s["speed_kn"] - expect) > 0.02 * expect + 0.01:
                bad.append("segment_speed_not_vessel_model")
        for la, lo in ((s["from_lat"], s["from_lon"]), (s["to_lat"], s["to_lon"])):
            if land_at(lo, la):
                bad.append("touches_land")
        tot_d += s["distance_km"]
        tot_h += s["hours"]
        tot_f += s["fuel_tonnes"]

    if abs(tot_d - opt["distance_km"]) > REL_TOL * opt["distance_km"] + 0.1:
        bad.append("distance_not_sum_of_segments")
    if abs(tot_h - opt["duration_hours"]) > REL_TOL * opt["duration_hours"] + 0.05:
        bad.append("duration_not_sum_of_segments")
    if abs(tot_f - opt["fuel_tonnes"]) > REL_TOL * opt["fuel_tonnes"] + 0.01:
        bad.append("fuel_not_sum_of_segments")
    if not (0.0 <= opt["risk_score"] <= 100.0):
        bad.append("risk_out_of_range")
    if opt["mean_speed_kn"] > svc * 1.001:
        bad.append("faster_than_service_speed")
    return sorted(set(bad))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    from polaris.grid import get_grid
    from polaris.services.inference import get_inference_service
    store = get_inference_service().store
    grid = get_grid()

    def land_at(lon, lat) -> bool:
        r, c = (int(v) for v in grid.lonlat_to_rowcol(lon, lat))
        return bool(store.land_mask[r, c])

    places = {p["place_id"]: p["approach"]
              for p in _get("/places?routable_only=true")["places"]}
    vessels = {v["ship_id"]: v for v in _get("/ships")}
    legs = QUICK_LEGS if args.quick else LEGS
    dates = QUICK_DATES if args.quick else DATES

    rows, violations = [], defaultdict(list)
    outcome: dict[tuple, dict[str, str]] = defaultdict(dict)
    t0 = time.time()

    for (a, b), date, (sid, v) in product(legs, dates, vessels.items()):
        if a not in places or b not in places:
            continue
        o, d = places[a], places[b]
        body = {"origin": {"lat": o["lat"], "lon": o["lon"]},
                "destination": {"lat": d["lat"], "lon": d["lon"]},
                "ship_id": sid, "departure_date": date, "lead_day": 1,
                "include_segments": True, "include_baseline": False}
        code, res = _post("/routes/optimize", body)
        key = (a, b, date)
        rec = {"leg": f"{a}->{b}", "date": date, "ship": sid,
               "ice_class": v["ice_class"], "status": code}

        if code != 200:
            rec["error"] = (res.get("error") or res.get("detail") or res)
            outcome[key][sid] = "refused"
            if code >= 500:
                violations["server_error"].append(rec)
            rows.append(rec)
            continue

        advisory = bool(res.get("relaxation", {}).get("found"))
        outcome[key][sid] = "advisory" if advisory else "routed"
        rec["advisory"] = advisory
        rec["options"] = {}
        durations = {}
        for opt in res["options"]:
            bad = check_option(opt, v, o, d, land_at)
            rec["options"][opt["profile"]] = {
                "distance_km": opt["distance_km"],
                "hours": opt["duration_hours"], "fuel_t": opt["fuel_tonnes"],
                "risk": opt["risk_score"], "max_sic": opt["max_sic"],
                "violations": bad}
            durations[opt["profile"]] = opt["duration_hours"]
            for name in bad:
                violations[name].append({**rec, "profile": opt["profile"]})

        if "SPEED_FIRST" in durations and len(durations) > 1:
            fastest_other = min(h for p, h in durations.items() if p != "SPEED_FIRST")
            if durations["SPEED_FIRST"] > fastest_other * 1.001 + 0.05:
                violations["speed_first_is_not_fastest"].append(
                    {**rec, "durations": durations})
        rows.append(rec)
        print(f"{rec['leg']:18s} {date} {v['ice_class']:8s} "
              f"{'ADVISORY' if advisory else 'ok':8s} "
              f"{sum(len(x['violations']) for x in rec['options'].values())} issues",
              flush=True)

    # Determinism: the same request, again.
    probe = next((r for r in rows if r.get("status") == 200), None)
    if probe:
        a, b = probe["leg"].split("->")
        o, d = places[a], places[b]
        body = {"origin": {"lat": o["lat"], "lon": o["lon"]},
                "destination": {"lat": d["lat"], "lon": d["lon"]},
                "ship_id": probe["ship"], "departure_date": probe["date"],
                "lead_day": 1, "include_segments": True, "include_baseline": False}
        runs = [_post("/routes/optimize", body)[1] for _ in range(3)]
        sig = [[(x["profile"], x["waypoints"], x["distance_km"], x["risk_score"])
                for x in r["options"]] for r in runs]
        if any(s != sig[0] for s in sig[1:]):
            violations["non_deterministic"].append({"leg": probe["leg"]})

    # Monotonicity in ice class.
    limit = {sid: float(v["max_sic"]) for sid, v in vessels.items()}
    for key, by_ship in outcome.items():
        for weak, strong in product(by_ship, by_ship):
            if limit[strong] > limit[weak] and by_ship[weak] == "routed" \
                    and by_ship[strong] != "routed":
                violations["heavier_hull_refused_where_lighter_routed"].append(
                    {"leg": key, "weak": weak, "strong": strong})

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "violations": violations},
                              indent=1, default=str))
    n_req = len(rows)
    print(f"\n{n_req} requests in {time.time() - t0:.0f}s; "
          f"{sum(1 for r in rows if r.get('advisory'))} advisory, "
          f"{sum(1 for r in rows if r['status'] != 200)} refused")
    if not violations:
        print("ALL INVARIANTS HELD")
    for name, items in sorted(violations.items()):
        print(f"  VIOLATED {name}: {len(items)}")
        for it in items[:3]:
            print(f"      e.g. {json.dumps(it, default=str)[:220]}")
    return len(violations)


if __name__ == "__main__":
    sys.exit(main())
