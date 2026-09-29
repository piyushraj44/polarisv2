"""Backtest the decision layer: were the voyage monitor's alerts right?

Every competitor scores its models. This scores the decisions: for real
station legs departing every two weeks through the test half-year (Jul-Dec
2023, which no model trained on), it plans the passage exactly as the console
does, replays the voyage monitor at its 6-hour checks with the forecast
re-issued daily from the archive, and compares every alert with what the
archive says actually happened on that route.

The route is held fixed (the navigator continues at every alert), so each
alert can be scored against the passage it was about. Only alerts at the
level that stops the clock and proposes a replan are scored; watch-level
findings are counted, not scored.

What happened (the truth, from observations only):
  ICE      the OBSERVED concentration on the day the hull reaches a leg is
           above its limit (NSIDC, the same cell and day convention as the
           monitor).
  BERG     a tracked berg's OBSERVED position (BYU/NIC fixes, interpolated
           between fixes no more than 3 days apart) comes within its own
           half-length plus the standoff of the ship at the same time.
  ESCAPE   on the OBSERVED field for the day, the leg has no navigable way
           back to the open sea, outside the final approach.

Scoring, per passage and hazard (an ICE hazard per passage; a BERG hazard
per berg; an ESCAPE hazard per passage):
  detected    an alert of that kind (for that berg) was raised on the
              passage before the hazard happened; warning lead time = hazard
              time - first such alert. For ICE and ESCAPE the match is by
              passage, not by place: the alert said the route ahead broke the
              limit (or lost its way back) before the observed ice did.
  missed      the hazard happened with no alert before it
  false alarm an alert was raised and the hazard did not happen

A false alarm here is not necessarily a wrong alert: the berg alert fires on
a safety zone that includes the forecast's 90% uncertainty, which exists
precisely so that the zone is entered more often than the berg is met.

Also scored: the calibrated chance of ice above the limit. Each planned
route states its expected km in ice above the hull's limit; the observed km
above the limit on the same legs is summed against it.

Run:   python -m scripts.backtest_decisions [--every 14] [--limit N]
Writes exports/decision_backtest.json and exports/decision_backtest_passages.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "exports"
LEGS = [("PORT-LYT", "STN-MCM"), ("PORT-LYT", "STN-DDU"), ("PORT-HBA", "STN-DDU"),
        ("PORT-HBA", "STN-CAS"), ("PORT-HBA", "STN-DAV"), ("PORT-CPT", "STN-NEU"),
        ("PORT-CPT", "STN-MAI"), ("PORT-CPT", "STN-BHA"), ("PORT-USH", "STN-ESP"),
        ("PORT-USH", "STN-ROT")]
VESSELS = ("POLARIS-DEMO-1", "POLARIS-DEMO-3")      # PC5 resupply, 1A expedition
FIRST, LAST = date(2023, 7, 1), date(2023, 12, 31)
CHECK_HOURS = 6.0
FIX_GAP_DAYS = 3


def _vessel(ship_id):
    from polaris.routing.vessels import DEMO_VESSELS, VesselProfile

    v = next(x for x in DEMO_VESSELS if x["ship_id"] == ship_id)
    return VesselProfile(ship_id=v["ship_id"], name=v["name"], ice_class=v["ice_class"],
                         length_m=v["length_m"], draft_m=v["draft_m"],
                         service_speed_kn=v["service_speed_kn"],
                         base_fuel_tph=v["base_fuel_tph"])


def _observed_fixes(berg_ids, start: date, end: date) -> dict[str, list]:
    from sqlalchemy import select

    from polaris.db.base import session_scope
    from polaris.db.models import Iceberg, IcebergFix

    out: dict[str, list] = {}
    with session_scope() as db:
        bergs = {b.id: b for b in db.scalars(select(Iceberg).where(
            Iceberg.iceberg_id.in_(list(berg_ids)))).all()}
        fixes = db.scalars(select(IcebergFix).where(
            IcebergFix.iceberg_pk.in_(list(bergs)), IcebergFix.is_prediction.is_(False),
            IcebergFix.observed_at >= start - timedelta(days=FIX_GAP_DAYS),
            IcebergFix.observed_at <= end + timedelta(days=FIX_GAP_DAYS))
            .order_by(IcebergFix.iceberg_pk, IcebergFix.observed_at)).all()
        for f in fixes:
            b = bergs[f.iceberg_pk]
            out.setdefault(b.iceberg_id, []).append((f.observed_at, f.lat, f.lon))
    return out


def _berg_truth(route_pts, departure, bergs_now, fixes, standoff) -> dict[str, float]:
    """Berg id -> hours since departure the observed berg first met the ship."""
    from polaris.grid import haversine_km

    lats, lons, hours = route_pts
    out = {}
    for b in bergs_now:
        obs = fixes.get(b["iceberg_id"])
        if not obs or len(obs) < 2:
            continue
        reach = max(float(b.get("length_km") or 0.0), 0.0) / 2.0 + standoff
        t_obs = np.array([(d - departure).days * 24.0 for d, _, _ in obs])
        la = np.array([x for _, x, _ in obs])
        lo = np.array([x for _, _, x in obs])
        lo_u = np.degrees(np.unwrap(np.radians(lo)))
        for i, t in enumerate(hours):
            j = int(np.searchsorted(t_obs, t))
            if j == 0 or j >= len(t_obs):
                continue
            if t_obs[j] - t_obs[j - 1] > FIX_GAP_DAYS * 24.0:
                continue
            f = (t - t_obs[j - 1]) / (t_obs[j] - t_obs[j - 1])
            blat = la[j - 1] + f * (la[j] - la[j - 1])
            blon = ((lo_u[j - 1] + f * (lo_u[j] - lo_u[j - 1]) + 180.0) % 360.0) - 180.0
            if float(haversine_km(blon, blat, lons[i], lats[i])) < reach:
                out[b["iceberg_id"]] = float(t)
                break
    return out


def _observed_fields(store, departure: date, days: int) -> dict[int, np.ndarray]:
    out = {}
    for k in range(days + 1):
        d = departure + timedelta(days=k)
        i = store.index_of(d)
        if i is None:
            break
        out[k] = store.sic(i)
    return out


def replay(client, service, origin, dest, ship_id, departure: date) -> dict:
    from polaris.api.routers.routes import _berg_positions  # noqa: F401 (import check)
    from polaris.config import settings
    from polaris.routing import escape as esc
    from polaris.routing.stress import sample_route
    from polaris.routing.timeaware import HOURS_PER_LEAD
    from polaris.voyage import monitor as mon
    from polaris.voyage import timeline as tl
    from polaris.voyage.forecast import issued_forecast

    row = {"origin": origin["place_id"], "destination": dest["place_id"],
           "ship_id": ship_id, "departure": departure.isoformat()}
    r = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": origin["approach"]["lon"], "lat": origin["approach"]["lat"]},
        "destination": {"lon": dest["approach"]["lon"], "lat": dest["approach"]["lat"]},
        "ship_id": ship_id, "departure_date": departure.isoformat(), "lead_day": 1,
        "include_icebergs": True, "include_segments": True,
        "use_iceberg_posterior": True})
    body = r.json()
    if r.status_code != 200:
        return {**row, "status": "refused", "reason": (body.get("detail") or {}).get("error")}
    opt = next((o for o in body["options"] if o["profile"] == "BALANCED"), body["options"][0])
    if opt["profile"] == "ADVISORY":
        return {**row, "status": "refused", "reason": "NO_LEGAL_CORRIDOR"}
    vessel = _vessel(ship_id)
    track = tl.from_scored_segments(opt["segments"], t_start=0.0)
    end = tl.end_time(track)
    last_day = int(end // HOURS_PER_LEAD) + 1
    issues = {}

    def fc_for(day):
        if day not in issues:
            when = departure + timedelta(days=day)
            issues[day] = (issued_forecast(service, departure, issue_date=when)
                           if when <= service.store.dates[-1] else issues.get(day - 1))
        return issues[day]

    # ---- the monitor at every 6-hour check, forecast re-issued each day
    alerts: dict[tuple, dict] = {}
    watch = 0
    t = 0.0
    while t < end:
        fc = fc_for(int(t // HOURS_PER_LEAD))
        a = mon.assess(track, t, fc, vessel)
        for f in a.findings:
            if mon.RANK[f.level] >= mon.RANK["replan"]:
                alerts.setdefault((f.kind, f.ref), {"raised": t, "at_hours": f.at_hours,
                                                   "level": f.level})
            elif f.level == "watch":
                watch += 1
        t += CHECK_HOURS

    # ---- what the archive says happened on this route
    store = service.store
    obs = _observed_fields(store, departure, last_day)
    limit = float(vessel.max_sic)
    ice_event, km_above = None, 0.0
    readings = []
    for s in track:
        k = int(s.t1 // HOURS_PER_LEAD)
        if k not in obs:
            continue
        from polaris.grid import get_grid
        rr, cc = (int(v) for v in get_grid().lonlat_to_rowcol(s.to_lon, s.to_lat))
        sic = float(np.nan_to_num(obs[k][rr, cc], nan=1.0))
        readings.append({"at_hours": s.t1, "lead_day": k, "lat": s.to_lat, "lon": s.to_lon,
                         "distance_km": s.distance_km, "sic": sic})
        if sic > limit + 1e-6:
            km_above += s.distance_km
            if ice_event is None:
                ice_event = s.t1
    dest_ll = tl.destination(track)
    e = esc.route_escape(readings, obs, store.land_mask, store.valid_mask, vessel,
                         (dest_ll[1], dest_ll[0]))
    escape_event = e["first_cut_off"]["at_hours"] if e["cut_off"] else None

    fc0 = fc_for(0)
    pts = sample_route([s.as_dict() for s in track])
    fixes = _observed_fixes({b["iceberg_id"] for b in fc0.bergs_now}, departure,
                            departure + timedelta(days=last_day))
    berg_events = _berg_truth(pts, departure, fc0.bergs_now, fixes,
                              float(settings.iceberg_safety_buffer_km))

    # ---- match alerts to hazards
    scored = []

    def score(kind, key_ok, event_time, hazard):
        hits = [v for k, v in alerts.items() if key_ok(k)]
        first = min((v["raised"] for v in hits), default=None)
        if event_time is None:
            if hits:
                scored.append({"hazard": hazard, "outcome": "false_alarm", "kind": kind})
            return
        if first is not None and first <= event_time:
            scored.append({"hazard": hazard, "outcome": "detected", "kind": kind,
                           "lead_hours": round(event_time - first, 2)})
        else:
            scored.append({"hazard": hazard, "outcome": "missed", "kind": kind,
                           "late": first is not None})

    score("ICE", lambda k: k[0] == "ICE", ice_event, "ice above hull limit")
    score("ESCAPE", lambda k: k[0] == "ESCAPE", escape_event, "escape corridor lost")
    bergs_alerted = {k[1] for k in alerts if k[0] in ("ICEBERG", "STRESS")}
    for bid in sorted(bergs_alerted | set(berg_events)):
        score("BERG", lambda k, b=bid: k[0] in ("ICEBERG", "STRESS") and k[1] == b,
              berg_events.get(bid), f"berg {bid}")
    return {**row, "status": "sailed", "hours": round(end, 1),
            "events": {"ice": ice_event, "escape": escape_event, "bergs": berg_events},
            "alerts": [{"kind": k[0], "ref": k[1], **v} for k, v in alerts.items()],
            "watch_findings": watch, "scored": scored,
            "ice_expected_km_above": (opt.get("ice_risk") or {}).get("expected_km_above"),
            "ice_observed_km_above": round(km_above, 1),
            "ice_risk_worst_p": ((opt.get("ice_risk") or {}).get("worst") or {}).get("p")}


def summarise(rows: list[dict]) -> dict:
    sailed = [r for r in rows if r["status"] == "sailed"]
    out = {"passages": len(rows), "sailed": len(sailed),
           "refused": len(rows) - len(sailed), "by_kind": {}}
    for kind in ("ICE", "BERG", "ESCAPE"):
        s = [x for r in sailed for x in r["scored"] if x["kind"] == kind]
        det = [x for x in s if x["outcome"] == "detected"]
        leads = sorted(x["lead_hours"] for x in det)
        out["by_kind"][kind] = {
            "hazards": sum(1 for x in s if x["outcome"] in ("detected", "missed")),
            "detected": len(det),
            "missed": sum(1 for x in s if x["outcome"] == "missed"),
            "missed_but_alerted_late": sum(1 for x in s if x["outcome"] == "missed" and x.get("late")),
            "false_alarms": sum(1 for x in s if x["outcome"] == "false_alarm"),
            "median_lead_hours": (float(np.median(leads)) if leads else None),
            "min_lead_hours": (leads[0] if leads else None),
        }
    exp = [r["ice_expected_km_above"] for r in sailed if r["ice_expected_km_above"] is not None]
    obs = [r["ice_observed_km_above"] for r in sailed if r["ice_expected_km_above"] is not None]
    out["ice_risk"] = {"passages": len(exp), "expected_km_above": round(float(sum(exp)), 1),
                       "observed_km_above": round(float(sum(obs)), 1)}
    out["alerts_total"] = sum(len(r["alerts"]) for r in sailed)
    out["watch_findings_total"] = sum(r["watch_findings"] for r in sailed)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--every", type=int, default=14, help="days between departures")
    ap.add_argument("--limit", type=int, default=0, help="stop after N passages")
    ap.add_argument("--first", default=FIRST.isoformat(), help="first departure")
    ap.add_argument("--legs", default="", help="only these legs, e.g. PORT-LYT:STN-DDU")
    ap.add_argument("--out", default="decision_backtest", help="output file stem")
    args = ap.parse_args(argv)
    legs = ([tuple(x.split(":")) for x in args.legs.split(",")] if args.legs else LEGS)

    from fastapi.testclient import TestClient

    from polaris.api.app import create_app
    from polaris.data.gazetteer import places
    from polaris.logging_conf import setup_logging
    from polaris.services.inference import get_inference_service

    setup_logging()
    service = get_inference_service()
    idx = {p["place_id"]: p for p in places(sea_access_only=True)}
    days = []
    d = date.fromisoformat(args.first)
    while d <= LAST - timedelta(days=9):
        days.append(d)
        d += timedelta(days=args.every)
    rows, started = [], time.time()
    OUT.mkdir(exist_ok=True)
    with TestClient(create_app()) as client:
        for day in days:
            for o, t in legs:
                for ship in VESSELS:
                    rows.append(replay(client, service, idx[o], idx[t], ship, day))
                    r = rows[-1]
                    with open(OUT / f"{args.out}.jsonl", "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(r, default=str) + "\n")
                    print(f"{len(rows):4d} {day} {o}->{t} {ship} {r['status']} "
                          f"alerts={len(r.get('alerts', []))} "
                          f"scored={[x['outcome'] for x in r.get('scored', [])]} "
                          f"({time.time() - started:.0f}s)", flush=True)
                    if args.limit and len(rows) >= args.limit:
                        break
                if args.limit and len(rows) >= args.limit:
                    break
            if args.limit and len(rows) >= args.limit:
                break
    result = {"method": __doc__.split("Run:")[0].strip(),
              "departures": [x.isoformat() for x in days], "legs": legs,
              "vessels": list(VESSELS), "check_hours": CHECK_HOURS,
              "summary": summarise(rows), "passages": rows}
    (OUT / f"{args.out}.json").write_text(json.dumps(result, indent=1, default=str),
                                               encoding="utf-8")
    with open(OUT / f"{args.out}_passages.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["departure", "origin", "destination", "ship_id", "status", "hours",
                    "alerts", "scored", "ice_expected_km_above", "ice_observed_km_above"])
        for r in rows:
            w.writerow([r["departure"], r["origin"], r["destination"], r["ship_id"],
                        r["status"], r.get("hours"), len(r.get("alerts", [])),
                        ";".join(f"{x['kind']}:{x['outcome']}" for x in r.get("scored", [])),
                        r.get("ice_expected_km_above"), r.get("ice_observed_km_above")])
    print(json.dumps(result["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
