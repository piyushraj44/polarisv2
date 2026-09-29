"""Sail every voyage the system offers, end to end, and check the invariants.

For each leg (ordered pair of routable places), each vessel and each routing
objective, against the running API:

  1. plan the three corridors (/routes/optimize),
  2. start a monitored voyage on each (/voyages, daily forecast re-issue),
  3. sail it to the end, playing the navigator: approve or reject every
     proposal according to the chosen policy,
  4. check, at every step, the invariants the specification lists.

The navigator here is this script. The product never decides for the
navigator; the audit has to, or no voyage with a proposal could finish.

Invariants checked (a violation is recorded with its voyage):

  initial_route_unsafe      a non-advisory corridor fails a hard constraint at
                            the time the hull would sail it
  sailed_over_hull_limit    a route whose own segments exceed the hull's limit
                            was accepted for sailing (advisories must be
                            refused as NO SAFE ROUTE)
  sailed_on_invalid_route   the voyage kept sailing while its own monitor said
                            the route ahead broke a hard constraint
  proposal_not_from_here    a replacement does not start at the ship's position
  destination_changed       a replacement ends somewhere else
  history_rewritten         the sailed part of the route changed on approval
  objective_changed         a replacement or approval changed the objective
  replaced_route_unsafe     after approval, the active route fails a hard check
  clock_went_backwards      the voyage clock ever decreased
  runaway_decisions         more than MAX_DECISIONS decisions on one voyage
  bad_terminal_state        a voyage stopped somewhere other than ARRIVED,
                            NO_SAFE_ROUTE, or (reject policy) ROUTE_INVALID
  server_error              any 5xx
  non_deterministic         a re-run of the same voyage differed

Run:   python -m scripts.audit_voyages [--legs ports|stratified|all] [--limit N]
                                       [--policy approve|reject|both]
Needs: python -m scripts.serve

Progress is appended to exports/voyage_audit.jsonl so a long run can be
resumed with --resume; the summary goes to exports/voyage_audit.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

API = "http://127.0.0.1:8000/api/v1"
OUT = Path(__file__).resolve().parent.parent / "exports"
MAX_DECISIONS = 12
OBJECTIVES = ("SAFETY_FIRST", "BALANCED", "SPEED_FIRST")


def _req(method: str, path: str, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}
    except Exception as e:                                  # connection trouble
        return -1, {"error": str(e)}


def _hav(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def sail(voyage: dict, policy: str, bad: list, tag: dict) -> dict:
    """Run one voyage to its end. Returns the final snapshot."""
    vid = voyage["voyage_id"]
    objective = voyage["objective"]
    last_clock = voyage["clock_hours"]
    decisions = 0
    v = voyage
    while True:
        if v["clock_hours"] < last_clock - 1e-6:
            bad.append({**tag, "invariant": "clock_went_backwards"})
        if not v["route_valid"] and v["state"] in ("NORMAL", "WATCH",
                                                    "REPLAN_RECOMMENDED"):
            bad.append({**tag, "invariant": "sailed_on_invalid_route",
                        "state": v["state"]})
        last_clock = v["clock_hours"]
        if v["state"] in ("ARRIVED", "NO_SAFE_ROUTE"):
            return v
        p = v.get("pending_proposal")
        if v["state"] == "ROUTE_INVALID" and policy == "reject":
            return v
        if p:
            decisions += 1
            if decisions > MAX_DECISIONS:
                bad.append({**tag, "invariant": "runaway_decisions"})
                return v
            _check_proposal(v, p, bad, tag, objective)
            approve = policy == "approve" or v["state"] == "ROUTE_INVALID"
            if policy == "reject" and v["state"] != "ROUTE_INVALID":
                approve = False
            code, nv = _req("POST", f"/voyages/{vid}/decision",
                            {"proposal_id": p["proposal_id"], "approve": approve})
            if code != 200:
                bad.append({**tag, "invariant": "server_error" if code >= 500 or code < 0
                            else "decision_refused", "code": code})
                return v
            if approve:
                _check_after_approval(v, nv, bad, tag, objective)
            v = nv
            continue
        code, nv = _req("POST", f"/voyages/{vid}/advance", {"to_hours": 100000})
        if code != 200:
            bad.append({**tag, "invariant": "server_error", "code": code})
            return v
        if nv["clock_hours"] == v["clock_hours"] and nv["state"] == v["state"] \
                and not nv.get("pending_proposal"):
            return nv                                # halted, nothing to decide
        v = nv


def _check_proposal(v, p, bad, tag, objective):
    route = p["route"]["segments"]
    t_from = p["created_at_hours"]
    here = (v["position"]["lat"], v["position"]["lon"])
    start = next((s for s in route if abs(s["t0"] - t_from) < 1e-6), None)
    if start is None or _hav(start["from_lat"], start["from_lon"], *here) > 0.5:
        bad.append({**tag, "invariant": "proposal_not_from_here"})
    active = v["active_route"]["segments"]
    if _hav(route[-1]["to_lat"], route[-1]["to_lon"],
            active[-1]["to_lat"], active[-1]["to_lon"]) > 0.01:
        bad.append({**tag, "invariant": "destination_changed"})
    if p["objective"] != objective:
        bad.append({**tag, "invariant": "objective_changed"})
    hist_old = [s for s in active if s["t1"] <= t_from + 1e-6]
    hist_new = [s for s in route if s["t1"] <= t_from + 1e-6]
    if [(round(s["from_lat"], 5), round(s["from_lon"], 5), round(s["t0"], 4))
            for s in hist_old[:-1]] != \
       [(round(s["from_lat"], 5), round(s["from_lon"], 5), round(s["t0"], 4))
            for s in hist_new[:len(hist_old) - 1]]:
        bad.append({**tag, "invariant": "history_rewritten"})


def _check_after_approval(before, after, bad, tag, objective):
    if after["objective"] != objective:
        bad.append({**tag, "invariant": "objective_changed"})
    if after["active_route"]["version"] != before["active_route"]["version"] + 1:
        bad.append({**tag, "invariant": "approval_did_not_activate"})
    a = after.get("assessment") or {}
    if any(f["level"] == "invalid" for f in a.get("findings", [])):
        bad.append({**tag, "invariant": "replaced_route_unsafe"})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legs", choices=["ports", "stratified", "all"], default="all")
    ap.add_argument("--sample", type=int, default=50,
                    help="stratified: how many non-resupply legs to add")
    ap.add_argument("--limit", type=int, default=0, help="stop after N legs")
    ap.add_argument("--policy", choices=["approve", "reject", "both"], default="approve")
    ap.add_argument("--date", default="2023-12-15")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--determinism", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--api", default=API, help="API base URL")
    ap.add_argument("--name", default="voyage_audit",
                    help="output name under exports/ (.jsonl and .json)")
    args = ap.parse_args(argv)
    globals()["API"] = args.api.rstrip("/")

    places = _req("GET", "/places?routable_only=true")[1]["places"]
    ships = _req("GET", "/ships")[1]
    ship_limit = {sh["ship_id"]: float(sh["max_sic"]) for sh in ships}
    approach = {p["place_id"]: p["approach"] for p in places}
    kind = {p["place_id"]: p["kind"] for p in places}

    every = list(permutations(sorted(approach), 2))
    resupply = [(a, b) for a, b in every if kind[a] == "port" and kind[b] == "station"]
    if args.legs == "ports":
        legs = resupply
    elif args.legs == "stratified":
        # Every gateway port to every station (the resupply run), plus a
        # seeded sample of everything else: return legs, station to station
        # and the subantarctic islands. Every vessel and objective on each.
        rest = [leg for leg in every if leg not in set(resupply)]
        legs = resupply + random.Random(args.seed).sample(rest, min(args.sample, len(rest)))
    else:
        legs = every
    if args.limit:
        random.Random(args.seed).shuffle(legs)
        legs = legs[:args.limit]

    OUT.mkdir(exist_ok=True)
    log_path = OUT / f"{args.name}.jsonl"
    done = set()
    if args.resume and log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["leg"], r["ship"], r.get("objective"), r["policy"]))
    elif log_path.exists():
        log_path.unlink()

    policies = ["approve", "reject"] if args.policy == "both" else [args.policy]
    bad: list[dict] = []
    counts = Counter()
    t0 = time.time()
    sample_for_determinism = []

    for li, (a, b) in enumerate(legs):
        o, d = approach[a], approach[b]
        if abs(o["lat"] - d["lat"]) < 1e-9 and abs(o["lon"] - d["lon"]) < 1e-9:
            continue
        for ship in ships:
            sid = ship["ship_id"]
            code, plan = _req("POST", "/routes/optimize", {
                "origin": {"lat": o["lat"], "lon": o["lon"]},
                "destination": {"lat": d["lat"], "lon": d["lon"]},
                "ship_id": sid, "departure_date": args.date, "lead_day": 1,
                "include_segments": True, "include_baseline": False})
            counts["plans"] += 1
            if code != 200:
                counts[f"plan_{code}"] += 1
                if code >= 500 or code < 0:
                    bad.append({"leg": f"{a}->{b}", "ship": sid,
                                "invariant": "server_error", "code": code})
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"leg": f"{a}->{b}", "ship": sid,
                                         "objective": None, "policy": "-",
                                         "plan_status": code}) + "\n")
                continue
            advisory = bool(plan.get("relaxation", {}).get("found"))
            for opt in plan["options"]:
                objective = opt["profile"] if opt["profile"] in OBJECTIVES else "SAFETY_FIRST"
                for policy in policies:
                    key = (f"{a}->{b}", sid, opt["profile"], policy)
                    if key in done:
                        continue
                    tag = {"leg": key[0], "ship": sid, "profile": opt["profile"],
                           "policy": policy}
                    code, v = _req("POST", "/voyages", {
                        "origin": {"lat": o["lat"], "lon": o["lon"]},
                        "destination": {"lat": d["lat"], "lon": d["lon"]},
                        "ship_id": sid, "departure_date": args.date,
                        "objective": objective, "segments": opt["segments"],
                        "forecast_policy": "daily_reissue"})
                    counts["voyages"] += 1
                    breaks_hull = (max((sg.get("sic") or 0.0) for sg in opt["segments"])
                                   > ship_limit.get(sid, 1.0) + 1e-6)
                    if (code == 422 and (v.get("detail") or v).get("error") == "ROUTE_NOT_SAILABLE"
                            and advisory and breaks_hull):
                        # Correct: an advisory route over the hull's limit
                        # is for reading, never for sailing.
                        counts["advisory_refused"] += 1
                        with log_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({**tag, "objective": opt["profile"],
                                                 "advisory": True,
                                                 "final": "NO_SAFE_ROUTE_REFUSED"}) + "\n")
                        continue
                    if code == 201 and breaks_hull:
                        bad.append({**tag, "invariant": "sailed_over_hull_limit"})
                    if code != 201:
                        counts[f"voyage_create_{code}"] += 1
                        bad.append({**tag, "invariant": "server_error" if code >= 500
                                    or code < 0 else "voyage_refused", "code": code,
                                    "error": v.get("error")})
                        continue
                    initial_invalid = not v["route_valid"]
                    if initial_invalid and not advisory:
                        counts["initial_invalid_non_advisory"] += 1
                        bad.append({**tag, "invariant": "initial_route_unsafe",
                                    "violations": [f for f in (v.get("assessment") or {})
                                                   .get("findings", [])
                                                   if f["level"] == "invalid"][:2]})
                    final = sail(v, policy, bad, tag)
                    state = final["state"]
                    counts[f"final_{state}"] += 1
                    counts["proposals"] += final["counters"]["proposals"]
                    counts["approved"] += final["counters"]["approved"]
                    counts["rejected"] += final["counters"]["rejected"]
                    counts["reissues"] += sum(1 for e in final["events"]
                                              if e["type"] == "FORECAST_REISSUED")
                    if final["counters"]["proposals"]:
                        counts["voyages_with_proposals"] += 1
                    ok_terminal = {"ARRIVED", "NO_SAFE_ROUTE"} | (
                        {"ROUTE_INVALID"} if policy == "reject" else set())
                    if state not in ok_terminal:
                        bad.append({**tag, "invariant": "bad_terminal_state",
                                    "state": state})
                    rec = {**tag, "objective": opt["profile"], "advisory": advisory,
                           "initial_valid": not initial_invalid, "final": state,
                           "proposals": final["counters"]["proposals"],
                           "approved": final["counters"]["approved"],
                           "rejected": final["counters"]["rejected"],
                           "events": [e["type"] for e in final["events"]],
                           "totals": final["active_route"]["totals"]}
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if len(sample_for_determinism) < args.determinism and \
                            random.Random(li * 31 + hash(sid) % 97).random() < 0.2:
                        sample_for_determinism.append(
                            (o, d, sid, objective, opt["segments"], policy, rec))
        el = time.time() - t0
        print(f"[{li + 1}/{len(legs)}] {a}->{b}  {el / 60:.1f} min  "
              f"voyages={counts['voyages']} proposals={counts['proposals']} "
              f"violations={len(bad)}", flush=True)

    # Determinism: sail a sample again and compare.
    for o, d, sid, objective, segs, policy, rec in sample_for_determinism:
        code, v = _req("POST", "/voyages", {
            "origin": {"lat": o["lat"], "lon": o["lon"]},
            "destination": {"lat": d["lat"], "lon": d["lon"]},
            "ship_id": sid, "departure_date": args.date, "objective": objective,
            "segments": segs, "forecast_policy": "daily_reissue"})
        if code != 201:
            continue
        again = sail(v, policy, [], {})
        if [e["type"] for e in again["events"]] != rec["events"] \
                or again["active_route"]["totals"] != rec["totals"]:
            bad.append({"leg": rec["leg"], "ship": sid, "profile": rec["profile"],
                        "invariant": "non_deterministic"})
        counts["determinism_reruns"] += 1

    by_invariant = defaultdict(list)
    for b in bad:
        by_invariant[b["invariant"]].append(b)
    summary = {"legs": len(legs), "counts": dict(counts),
               "violations": {k: len(v) for k, v in by_invariant.items()},
               "examples": {k: v[:5] for k, v in by_invariant.items()},
               "minutes": round((time.time() - t0) / 60, 1),
               "date": args.date, "policy": args.policy}
    (OUT / f"{args.name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:4000])
    return len(by_invariant)


if __name__ == "__main__":
    sys.exit(main())
