"""The demonstration passage, and two counterfactuals, printed side by side.

Lyttelton to Dumont d'Urville, departing 15 December 2023, PC5 resupply
vessel; then the same passage for the 1A Super research vessel, and for the
PC5 leaving three days later. The same request the console's What-if panel
sends, so the numbers are the console's.

A counterfactual that moves B09B's sighting earlier would change nothing:
B09B is grounded, so its forecast position does not depend on when it was
last seen. Changing the hull or the day does.

Run:   python -m scripts.demo_counterfactual
Needs: python -m scripts.serve
"""

from __future__ import annotations

import json
import urllib.request

API = "http://127.0.0.1:8000/api/v1"


def _post(path: str, body: dict) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def _get(path: str) -> dict:
    with urllib.request.urlopen(API + path, timeout=120) as r:
        return json.load(r)


def plan(ship: str, day: str, origin: dict, dest: dict) -> dict:
    body = _post("/routes/optimize", {
        "origin": origin, "destination": dest, "ship_id": ship, "departure_date": day,
        "lead_day": 1, "include_icebergs": True, "include_segments": False,
        "use_iceberg_posterior": True})
    return next(o for o in body["options"] if o["profile"] == "BALANCED")


def row(o: dict) -> dict:
    e, r, s, pc = o.get("escape") or {}, o.get("ice_risk") or {}, o.get("stress") or {}, \
        o.get("polar_code") or {}
    w = r.get("worst") or {}
    return {"hours": o["duration_hours"], "km": o["distance_km"], "fuel_t": o["fuel_tonnes"],
            "co2_t": o["co2_tonnes"], "rio": pc.get("rio_min"),
            "way_back_h": None if e.get("cut_off") else e.get("longest_hours"),
            "ice_above_limit_p": w.get("p") if w.get("how") == "forecast" else 0.0,
            "fragility": s.get("fragility")}


def main() -> int:
    places = {p["place_id"]: p["approach"] for p in _get("/places?routable_only=true")["places"]}
    o = {"lon": places["PORT-LYT"]["lon"], "lat": places["PORT-LYT"]["lat"]}
    d = {"lon": places["STN-DDU"]["lon"], "lat": places["STN-DDU"]["lat"]}
    base = row(plan("POLARIS-DEMO-1", "2023-12-15", o, d))
    cases = [("1A Super, same day", plan("POLARIS-DEMO-4", "2023-12-15", o, d)),
             ("PC5, three days later", plan("POLARIS-DEMO-1", "2023-12-18", o, d))]
    keys = list(base)
    print(f"{'':24s}" + "".join(f"{k:>18s}" for k in keys))
    print(f"{'PC5, 15 Dec 2023':24s}" + "".join(f"{str(base[k]):>18s}" for k in keys))
    for name, opt in cases:
        r = row(opt)
        print(f"{name:24s}" + "".join(f"{str(r[k]):>18s}" for k in keys))
        delta = {k: (round(r[k] - base[k], 3) if isinstance(r[k], (int, float))
                     and isinstance(base[k], (int, float)) else None) for k in keys}
        print(f"{'  change':24s}" + "".join(f"{str(delta[k]):>18s}" for k in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
