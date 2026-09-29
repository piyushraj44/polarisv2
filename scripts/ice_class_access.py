"""Which stations each fleet hull can reach, on each demonstration date.

For every gateway port and station in the gazetteer, and every vessel in the
demo fleet, asks the router for a corridor that stays inside the hull's ice
limit on the one-day forecast from that date. A station counts as reachable
for a hull if a corridor exists from at least one gateway port. The result is
the ice-class accessibility table on the landing page, written to
exports/ice_class_access.json so the numbers can be checked.

Run:   python -m scripts.ice_class_access [--days 2023-09-15,2023-12-15]
"""

from __future__ import annotations

import argparse
import json

from polaris.config import settings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # The two dates the landing-page table is published for; not the warm
    # list, which also holds the guided tour's day.
    ap.add_argument("--days", default="2023-09-15,2023-12-15")
    args = ap.parse_args(argv)

    from polaris.data import gazetteer
    from polaris.routing import astar
    from polaris.routing.alternatives import plan_routes
    from polaris.routing.vessels import DEMO_VESSELS, VesselProfile
    from polaris.services.day_cache import parse_days
    from polaris.services.inference import get_inference_service

    service = get_inference_service()
    store = service.store
    places = gazetteer.places(sea_access_only=True)
    ports = [p for p in places if p["kind"] == "port"]
    stations = [p for p in places if p["kind"] == "station"]

    out = {"definition": ("A station is reachable for a hull if the router finds "
                          "a corridor inside the hull's ice limit, on the one-day "
                          "forecast from that date, from at least one gateway port."),
           "ports": [p["name"] for p in ports],
           "stations": [p["name"] for p in stations], "dates": {}}
    for day in parse_days(args.days, store):
        sic = service.forecast(day).at_lead(1)
        per_vessel = {}
        for v in DEMO_VESSELS:
            profile = VesselProfile(
                ship_id=v["ship_id"], name=v["name"], ice_class=v["ice_class"],
                length_m=v["length_m"], draft_m=v["draft_m"],
                service_speed_kn=v["service_speed_kn"],
                base_fuel_tph=v["base_fuel_tph"], flag=v["flag"])
            reachable = []
            for st in stations:
                for pt in ports:
                    try:
                        plan_routes(sic, store.land_mask, store.valid_mask, profile,
                                    (pt["approach"]["lon"], pt["approach"]["lat"]),
                                    (st["approach"]["lon"], st["approach"]["lat"]),
                                    profiles=["BALANCED"])
                        reachable.append(st["name"])
                        break
                    except astar.NoRouteFound:
                        continue
            per_vessel[v["name"]] = {"ice_class": v["ice_class"].value,
                                     "reachable": reachable,
                                     "count": len(reachable)}
            print(day, v["name"].ljust(28), f"{len(reachable)}/{len(stations)}")
        out["dates"][day.isoformat()] = per_vessel

    path = settings.export_dir / "ice_class_access.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
