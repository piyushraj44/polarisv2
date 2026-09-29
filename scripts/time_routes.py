"""Time every port-to-station passage the console offers, as the console asks.

For every gateway port and station, every demonstration vessel and each
demonstration date, POST /routes/optimize with the console's own request
(lead day 1, icebergs and the iceberg posterior on, segments included) and
record how long the server took. The first request of a day pays for the
forecast and the berg fields, so the sweep is run twice and the second pass
is the one reported, as a navigator planning on a working day would see it.

Run:   python -m scripts.time_routes [--dates 2023-09-15,2023-12-15]
Needs: python -m scripts.serve
Writes exports/route_timing.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8000/api/v1"
OUT = Path(__file__).resolve().parent.parent / "exports" / "route_timing.json"


def _req(method, path, body=None, timeout=3600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, {}, time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dates", default="2023-09-15,2023-12-15")
    args = ap.parse_args(argv)
    places = _req("GET", "/places?routable_only=true")[1]["places"]
    ports = [p for p in places if p["kind"] == "port"]
    stations = [p for p in places if p["kind"] == "station"]
    ships = [s["ship_id"] for s in _req("GET", "/ships")[1] if s.get("is_demo")]
    dates = args.dates.split(",")
    rows = []
    for rnd in (1, 2):
        for day in dates:
            for o in ports:
                for d in stations:
                    for ship in ships:
                        status, body, secs = _req("POST", "/routes/optimize", {
                            "origin": {"lon": o["approach"]["lon"], "lat": o["approach"]["lat"]},
                            "destination": {"lon": d["approach"]["lon"], "lat": d["approach"]["lat"]},
                            "ship_id": ship, "departure_date": day, "lead_day": 1,
                            "include_icebergs": True, "include_segments": True,
                            "use_iceberg_posterior": True})
                        rows.append({"round": rnd, "date": day, "origin": o["place_id"],
                                     "destination": d["place_id"], "ship": ship,
                                     "status": status, "seconds": round(secs, 3),
                                     "server_ms": body.get("computation_ms")})
        done = [r for r in rows if r["round"] == rnd]
        print(f"round {rnd}: {len(done)} requests, max {max(r['seconds'] for r in done):.2f} s",
              flush=True)
    second = [r for r in rows if r["round"] == 2]
    ok = [r for r in second if r["status"] in (200, 409)]
    summary = {"requests": len(second), "answered": len(ok),
               "errors": sum(1 for r in second if r["status"] >= 500),
               "max_seconds": max(r["seconds"] for r in second),
               "median_seconds": sorted(r["seconds"] for r in second)[len(second) // 2],
               "dates": dates, "ports": len(ports), "stations": len(stations),
               "ships": len(ships)}
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
